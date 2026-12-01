"""Reusable sessions owned by one worker; no Job or queue mutation.

Use each instance serially from its owning worker. prepare/close must not race
with infer. Importing edge_scheduler's contract package does not import ORT.
"""

from __future__ import annotations

import inspect
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnxruntime as ort

from ..core.contract_validation import validate_backend_output
from .model_registry import INPUT_SHAPE, MODEL_REGISTRY, OUTPUT_SHAPE, PROJECT_ROOT, repository_file
from ..core.models import Device
from .preprocess import preprocess_image
from .precision import CUDA_CUDNN_CONV_ALGO_SEARCH, CUDA_TF32_DEFAULT


def _ort_version_at_least(major: int, minor: int) -> bool:
    match = re.match(r"^(\d+)\.(\d+)", str(getattr(ort, "__version__", "0.0")))
    return bool(match and (int(match.group(1)), int(match.group(2))) >= (major, minor))


def _supports_inference_session_kwarg(name: str) -> bool:
    try:
        parameters = inspect.signature(ort.InferenceSession).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _create_session(model_path, options, providers):
    kwargs = {"sess_options": options, "providers": providers}
    if _supports_inference_session_kwarg("enable_fallback"):
        kwargs["enable_fallback"] = False
    session = ort.InferenceSession(str(model_path), **kwargs)
    session.disable_fallback()
    return session


class OnnxBackend:
    def __init__(
        self,
        device: Device,
        *,
        root: str | Path = PROJECT_ROOT,
        warmup_runs: int = 5,
        intra_op_num_threads: int = 2,
        device_id: int = 0,
        profile_dir: str | Path | None = None,
        preload_cuda: bool = True,
        use_tf32: bool = CUDA_TF32_DEFAULT,
        cudnn_conv_algo_search: str = CUDA_CUDNN_CONV_ALGO_SEARCH,
        batch_warmup_size: int = 1,
        preprocess_workers: int = 1,
        model_ids: tuple[str, ...] | None = None,
        gpu_mem_limit_mb: int | None = None,
        cuda_arena_extend_strategy: str | None = None,
    ) -> None:
        if not isinstance(device, Device):
            raise ValueError("device must be Device.CPU or Device.GPU")
        for name, value, minimum in (
            ("warmup_runs", warmup_runs, 1),
            ("intra_op_num_threads", intra_op_num_threads, 1),
            ("device_id", device_id, 0),
            ("batch_warmup_size", batch_warmup_size, 1),
            ("preprocess_workers", preprocess_workers, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if gpu_mem_limit_mb is not None and (
            type(gpu_mem_limit_mb) is not int or gpu_mem_limit_mb < 1
        ):
            raise ValueError("gpu_mem_limit_mb must be an integer >= 1")
        if cuda_arena_extend_strategy is not None and cuda_arena_extend_strategy not in {
            "kNextPowerOfTwo",
            "kSameAsRequested",
        }:
            raise ValueError(
                "cuda_arena_extend_strategy must be kNextPowerOfTwo or kSameAsRequested"
            )
        if type(use_tf32) is not bool:
            raise ValueError("use_tf32 must be bool")
        if cudnn_conv_algo_search not in {"EXHAUSTIVE", "HEURISTIC", "DEFAULT"}:
            raise ValueError("cudnn_conv_algo_search must be EXHAUSTIVE, HEURISTIC or DEFAULT")
        self._device = device
        self.root = Path(root).resolve()
        self.warmup_runs = warmup_runs
        self.intra_op_num_threads = intra_op_num_threads
        self.device_id = device_id
        self.profile_dir = Path(profile_dir).resolve() if profile_dir is not None else None
        self.preload_cuda = preload_cuda
        self.use_tf32 = use_tf32
        if device is Device.GPU and use_tf32 and not _ort_version_at_least(1, 18):
            raise ValueError("use_tf32 requires ONNX Runtime >= 1.18")
        self.cudnn_conv_algo_search = cudnn_conv_algo_search
        self.batch_warmup_size = batch_warmup_size
        self.preprocess_workers = preprocess_workers
        self.gpu_mem_limit_mb = gpu_mem_limit_mb
        self.cuda_arena_extend_strategy = cuda_arena_extend_strategy
        if device is Device.CPU and (batch_warmup_size != 1 or preprocess_workers != 1):
            raise ValueError(
                "batch warmup and parallel preprocessing are only supported for GPU backends"
            )
        if device is Device.CPU and (
            gpu_mem_limit_mb is not None or cuda_arena_extend_strategy is not None
        ):
            raise ValueError("CUDA memory options are only supported for GPU backends")
        if preprocess_workers > 1 and batch_warmup_size == 1:
            raise ValueError("parallel preprocessing requires batch_warmup_size > 1")
        self.model_ids = tuple(MODEL_REGISTRY) if model_ids is None else tuple(model_ids)
        if (
            not self.model_ids
            or len(set(self.model_ids)) != len(self.model_ids)
            or any(model not in MODEL_REGISTRY for model in self.model_ids)
        ):
            raise ValueError("model_ids must contain distinct supported model IDs")
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._input_names: dict[str, str] = {}
        self._output_names: dict[str, str] = {}
        self._batch_sessions: dict[str, ort.InferenceSession] = {}
        self._batch_input_names: dict[str, str] = {}
        self._batch_output_names: dict[str, str] = {}
        self._profile_paths: dict[str, str] = {}
        self._preprocess_executor: ThreadPoolExecutor | None = None
        self._ready = False

    @property
    def device(self) -> Device:
        return self._device

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def session_providers(self) -> dict[str, list[str]]:
        return {model: list(session.get_providers()) for model, session in self._sessions.items()}

    @property
    def batch_session_providers(self) -> dict[str, list[str]]:
        return {
            model: list(session.get_providers()) for model, session in self._batch_sessions.items()
        }

    @property
    def profile_paths(self) -> dict[str, str]:
        """Trace paths become available after close(); retained until prepare()."""
        return dict(self._profile_paths)

    @property
    def _provider(self) -> str:
        return "CUDAExecutionProvider" if self.device is Device.GPU else "CPUExecutionProvider"

    def _check_provider(self, session: ort.InferenceSession) -> None:
        actual = session.get_providers()
        if not actual or actual[0] != self._provider:
            raise RuntimeError(
                f"expected {self._provider} first, got {actual}; device fallback rejected"
            )

    @staticmethod
    def _check_metadata(metadata, expected: tuple[int, ...], label: str) -> None:
        shape = metadata.shape
        if metadata.type != "tensor(float)" or len(shape) != len(expected):
            raise ValueError(
                f"invalid {label}: expected float32 {expected}, got {metadata.type} {shape}"
            )
        for index, (actual, wanted) in enumerate(zip(shape, expected)):
            # Only the batch dimension is allowed to be dynamic for T03 models.
            if actual != wanted and not (
                index == 0 and (actual is None or isinstance(actual, str))
            ):
                raise ValueError(f"invalid {label} shape: expected {expected}, got {shape}")

    @staticmethod
    def _validate_output(output: np.ndarray) -> None:
        validate_backend_output(output)
        if output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError("inference output must be finite float32 scores")

    def prepare(self) -> None:
        """Load/warm selected models atomically; a second ready call is a no-op."""
        if self.ready:
            return
        self._profile_paths.clear()
        try:
            if self._provider not in ort.get_available_providers():
                raise RuntimeError(f"{self._provider} is unavailable in this ONNX Runtime build")
            paths = {
                model: repository_file(self.root, spec.filename)
                for model, spec in MODEL_REGISTRY.items()
                if model in self.model_ids
            }
            if self.device is Device.GPU and self.preload_cuda and hasattr(ort, "preload_dlls"):
                # ORT >= 1.21 can preload CUDA/cuDNN from NVIDIA site packages.
                # Older Jetson builds use the system CUDA loader instead.
                ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
            if self.profile_dir is not None:
                self.profile_dir.mkdir(parents=True, exist_ok=True)
            generation = uuid4().hex[:12]
            for model, path in paths.items():
                options = ort.SessionOptions()
                options.intra_op_num_threads = self.intra_op_num_threads
                options.inter_op_num_threads = 1
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                if self.profile_dir is not None:
                    options.enable_profiling = True
                    options.profile_file_prefix = str(
                        self.profile_dir / f"{self.device.value}_{model}_{generation}"
                    )
                if self.device is Device.CPU:
                    providers = [self._provider]
                else:
                    provider_options = {
                        "device_id": self.device_id,
                        "cudnn_conv_algo_search": self.cudnn_conv_algo_search,
                    }
                    if self.gpu_mem_limit_mb is not None:
                        provider_options["gpu_mem_limit"] = self.gpu_mem_limit_mb * 1_000_000
                    if self.cuda_arena_extend_strategy is not None:
                        provider_options["arena_extend_strategy"] = self.cuda_arena_extend_strategy
                    if _ort_version_at_least(1, 18):
                        provider_options["use_tf32"] = int(self.use_tf32)
                    providers = [
                        (self._provider, provider_options),
                        "CPUExecutionProvider",  # ORT may place small shape nodes on CPU.
                    ]
                session = _create_session(path, options, providers)
                self._sessions[model] = session
                self._check_provider(session)
                inputs, outputs = session.get_inputs(), session.get_outputs()
                if len(inputs) != 1 or len(outputs) != 1:
                    raise ValueError(f"{model} must have one input and one output")
                spec = MODEL_REGISTRY[model]
                self._check_metadata(inputs[0], spec.input_shape, f"{model} input")
                self._check_metadata(outputs[0], spec.output_shape, f"{model} output")
                self._input_names[model] = inputs[0].name
                self._output_names[model] = outputs[0].name
                tensor = np.zeros(INPUT_SHAPE, dtype=np.float32)
                for _ in range(self.warmup_runs):
                    output = session.run([outputs[0].name], {inputs[0].name: tensor})[0]
                    self._validate_output(output)
                self._check_provider(session)

                # Keep batch and singleton execution contexts separate. CUDA
                # convolution algorithm selection can be shape-sensitive; sharing
                # one session would repeatedly switch between N=1 and N=max.
                if self.device is Device.GPU and self.batch_warmup_size > 1:
                    batch_options = ort.SessionOptions()
                    batch_options.intra_op_num_threads = self.intra_op_num_threads
                    batch_options.inter_op_num_threads = 1
                    batch_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    batch_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    if self.profile_dir is not None:
                        batch_options.enable_profiling = True
                        batch_options.profile_file_prefix = str(
                            self.profile_dir
                            / f"{self.device.value}_{model}_batch{self.batch_warmup_size}_{generation}"
                        )
                    batch_session = _create_session(path, batch_options, providers)
                    self._batch_sessions[model] = batch_session
                    self._check_provider(batch_session)
                    batch_inputs, batch_outputs = (
                        batch_session.get_inputs(),
                        batch_session.get_outputs(),
                    )
                    if len(batch_inputs) != 1 or len(batch_outputs) != 1:
                        raise ValueError(
                            f"{model} batch session must have one input and one output"
                        )
                    self._check_metadata(batch_inputs[0], spec.input_shape, f"{model} batch input")
                    self._check_metadata(
                        batch_outputs[0], spec.output_shape, f"{model} batch output"
                    )
                    self._batch_input_names[model] = batch_inputs[0].name
                    self._batch_output_names[model] = batch_outputs[0].name
                    batch_tensor = np.zeros(
                        (self.batch_warmup_size, *INPUT_SHAPE[1:]), dtype=np.float32
                    )
                    for _ in range(self.warmup_runs):
                        batch_output = batch_session.run(
                            [batch_outputs[0].name], {batch_inputs[0].name: batch_tensor}
                        )[0]
                        expected = (self.batch_warmup_size, OUTPUT_SHAPE[1])
                        if (
                            not isinstance(batch_output, np.ndarray)
                            or batch_output.shape != expected
                            or batch_output.dtype != np.float32
                            or not np.isfinite(batch_output).all()
                        ):
                            raise ValueError(
                                f"invalid {model} dedicated batch warmup output: expected finite float32 {expected}"
                            )
                    self._check_provider(batch_session)
            if self.device is Device.GPU and self.preprocess_workers > 1:
                self._preprocess_executor = ThreadPoolExecutor(
                    max_workers=self.preprocess_workers, thread_name_prefix="gpu-preprocess"
                )
            self._ready = True
        except Exception as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                raise RuntimeError(
                    f"{self.device.value} prepare failed: {exc}; cleanup failed: {cleanup_error}"
                ) from exc
            raise RuntimeError(f"{self.device.value} prepare failed: {exc}") from exc

    def infer(self, model_id: str, input_ref: str) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("backend is not prepared; call prepare() before infer()")
        if not isinstance(model_id, str) or model_id not in self.model_ids:
            raise ValueError(f"unsupported model_id: {model_id!r}")
        image_path = repository_file(self.root, input_ref)
        tensor = preprocess_image(image_path)
        session = self._sessions[model_id]
        try:
            self._check_provider(session)
            output = session.run(
                [self._output_names[model_id]], {self._input_names[model_id]: tensor}
            )[0]
            self._check_provider(session)
            self._validate_output(output)
            return output
        except Exception as exc:
            raise RuntimeError(
                f"{self.device.value} inference failed for {model_id}: {exc}"
            ) from exc

    def infer_batch(
        self, model_id: str, input_refs: list[str] | tuple[str, ...]
    ) -> list[np.ndarray]:
        """Run one same-model batch and return one (1, 1000) output per input.

        The caller must use this method serially from the backend's owning
        worker, just like infer(). It does not change Controller scheduling.
        """
        if not self.ready:
            raise RuntimeError("backend is not prepared; call prepare() before infer_batch()")
        if not isinstance(model_id, str) or model_id not in self.model_ids:
            raise ValueError(f"unsupported model_id: {model_id!r}")
        if not isinstance(input_refs, (list, tuple)) or not input_refs:
            raise ValueError("input_refs must be a non-empty list or tuple")

        image_paths = [repository_file(self.root, reference) for reference in input_refs]
        if self._preprocess_executor is not None:
            tensors = list(self._preprocess_executor.map(preprocess_image, image_paths))
        else:
            tensors = [preprocess_image(image_path) for image_path in image_paths]
        batch = np.ascontiguousarray(np.concatenate(tensors, axis=0), dtype=np.float32)
        expected_input = (len(image_paths), *INPUT_SHAPE[1:])
        if batch.shape != expected_input:
            raise ValueError(
                f"invalid batch input shape: expected {expected_input}, got {batch.shape}"
            )

        use_dedicated = (
            model_id in self._batch_sessions and len(input_refs) == self.batch_warmup_size
        )
        session = self._batch_sessions[model_id] if use_dedicated else self._sessions[model_id]
        input_name = (
            self._batch_input_names[model_id] if use_dedicated else self._input_names[model_id]
        )
        output_name = (
            self._batch_output_names[model_id] if use_dedicated else self._output_names[model_id]
        )
        try:
            self._check_provider(session)
            output = session.run([output_name], {input_name: batch})[0]
            self._check_provider(session)
            expected_output = (len(image_paths), OUTPUT_SHAPE[1])
            if not isinstance(output, np.ndarray) or output.shape != expected_output:
                actual = getattr(output, "shape", None)
                raise ValueError(f"expected batch output shape {expected_output}, got {actual}")
            if output.dtype != np.float32 or not np.isfinite(output).all():
                raise ValueError("batch inference output must be finite float32 scores")
            results = [output[index : index + 1] for index in range(len(image_paths))]
            for result in results:
                self._validate_output(result)
            return results
        except Exception as exc:
            raise RuntimeError(
                f"{self.device.value} batch inference failed for {model_id}: {exc}"
            ) from exc

    def close(self) -> None:
        """End traces and release all session references, even if finalizing fails."""
        self._ready = False
        errors = []
        try:
            if self.profile_dir is not None:
                for model, session in self._sessions.items():
                    try:
                        self._profile_paths[model] = session.end_profiling()
                    except Exception as exc:
                        errors.append(f"{model}: {exc}")
                for model, session in self._batch_sessions.items():
                    try:
                        key = f"{model}_batch{self.batch_warmup_size}"
                        self._profile_paths[key] = session.end_profiling()
                    except Exception as exc:
                        errors.append(f"{model} batch: {exc}")
        finally:
            executor = self._preprocess_executor
            self._preprocess_executor = None
            if executor is not None:
                executor.shutdown(wait=True)
            self._sessions.clear()
            self._input_names.clear()
            self._output_names.clear()
            self._batch_sessions.clear()
            self._batch_input_names.clear()
            self._batch_output_names.clear()
        if errors:
            raise RuntimeError("could not finalize profiling: " + "; ".join(errors))
