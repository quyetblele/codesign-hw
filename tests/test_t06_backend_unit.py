import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edge_scheduler import Device, InferenceBackend
from edge_scheduler.inference.cpu_backend import CPUBackend
from edge_scheduler.inference.gpu_backend import GPUBackend
from edge_scheduler.inference.model_registry import MODEL_REGISTRY
from edge_scheduler.inference.verification import summarize_profile


class BackendUnitTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for spec in MODEL_REGISTRY.values():
            path = self.root / spec.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        Image.new("RGB", (256, 256), "red").save(self.root / "input.png")
        self.sessions = []
        self.factory = self.enter_patch("InferenceSession", side_effect=self.make_session)
        self.providers = self.enter_patch(
            "get_available_providers",
            return_value=[
                "CPUExecutionProvider",
                "CUDAExecutionProvider",
            ],
        )
        self.preload = self.enter_patch("preload_dlls", create=True)

    def enter_patch(self, name, **kwargs):
        patcher = patch(f"edge_scheduler.inference.onnx_backend.ort.{name}", **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    def make_session(self, path, **kwargs):
        model_is_mobile = "mobilenet" in path
        session = MagicMock()
        requested = kwargs["providers"][0]
        provider = requested if isinstance(requested, str) else requested[0]
        session.get_providers.return_value = [provider]
        session.get_inputs.return_value = [
            SimpleNamespace(
                name="input" if model_is_mobile else "data",
                shape=["N", 3, 224, 224],
                type="tensor(float)",
            )
        ]
        session.get_outputs.return_value = [
            SimpleNamespace(
                name="scores",
                shape=["N", 1000],
                type="tensor(float)",
            )
        ]
        session.run.return_value = [np.zeros((1, 1000), dtype=np.float32)]
        session.end_profiling.return_value = str(self.root / f"{len(self.sessions)}.json")
        self.sessions.append(session)
        return session

    def backend(self, cls=CPUBackend, **kwargs):
        backend = cls(root=self.root, warmup_runs=1, **kwargs)
        self.addCleanup(backend.close)
        return backend

    def test_protocol_and_fixed_devices(self):
        for cls, device in ((CPUBackend, Device.CPU), (GPUBackend, Device.GPU)):
            backend = self.backend(cls)
            self.assertIsInstance(backend, InferenceBackend)
            self.assertIs(backend.device, device)

    def test_prepare_once_and_reuse_sessions_with_correct_input_names(self):
        backend = self.backend()
        backend.prepare()
        backend.prepare()
        self.assertEqual(self.factory.call_count, 2)
        for _ in range(3):
            for model in MODEL_REGISTRY:
                self.assertEqual(backend.infer(model, "input.png").shape, (1, 1000))
        self.assertEqual(self.factory.call_count, 2)
        for session, input_name in zip(self.sessions, ("input", "data")):
            self.assertEqual(session.run.call_count, 4)  # One warmup plus three jobs.
            self.assertEqual(list(session.run.call_args.args[1]), [input_name])
            session.disable_fallback.assert_called_once()
        for call in self.factory.call_args_list:
            self.assertFalse(call.kwargs["enable_fallback"])
            self.assertEqual(call.kwargs["providers"], ["CPUExecutionProvider"])
        self.preload.assert_not_called()

    def test_batch_inference_splits_outputs_and_preserves_batch_shape(self):
        backend = self.backend()
        backend.prepare()
        session = self.sessions[0]
        session.run.return_value = [np.arange(3000, dtype=np.float32).reshape(3, 1000)]
        outputs = backend.infer_batch("mobilenetv2", ["input.png", "input.png", "input.png"])
        self.assertEqual([value.shape for value in outputs], [(1, 1000)] * 3)
        tensor = session.run.call_args.args[1]["input"]
        self.assertEqual(tensor.shape, (3, 3, 224, 224))
        np.testing.assert_array_equal(outputs[0], np.arange(1000, dtype=np.float32)[None])
        np.testing.assert_array_equal(outputs[2], np.arange(2000, 3000, dtype=np.float32)[None])

    def test_batch_inference_rejects_empty_or_bad_batch_output(self):
        backend = self.backend()
        backend.prepare()
        for refs in ([], (), None):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                backend.infer_batch("mobilenetv2", refs)
        self.sessions[0].run.return_value = [np.zeros((1, 1000), np.float32)]
        with self.assertRaisesRegex(RuntimeError, "expected batch output shape"):
            backend.infer_batch("mobilenetv2", ["input.png", "input.png"])

    def test_gpu_prepare_warms_configured_max_batch_shape(self):
        original_factory = self.factory.side_effect

        def dynamic_factory(path, **kwargs):
            session = original_factory(path, **kwargs)

            def dynamic_output(_names, feeds):
                batch_size = next(iter(feeds.values())).shape[0]
                return [np.zeros((batch_size, 1000), dtype=np.float32)]

            session.run.side_effect = dynamic_output
            return session

        self.factory.side_effect = dynamic_factory
        backend = self.backend(GPUBackend, batch_warmup_size=3)
        backend.prepare()
        self.assertEqual(len(self.sessions), 4)
        for session, expected_size in zip(self.sessions, (1, 3, 1, 3)):
            sizes = [
                next(iter(call.args[1].values())).shape[0] for call in session.run.call_args_list
            ]
            self.assertEqual(sizes, [expected_size])
        self.assertEqual(set(backend.session_providers), set(MODEL_REGISTRY))
        self.assertEqual(set(backend.batch_session_providers), set(MODEL_REGISTRY))
        backend.close()
        self.assertEqual(backend.batch_session_providers, {})

    def test_batch_inference_uses_dedicated_session_and_single_path_stays_separate(self):
        original_factory = self.factory.side_effect

        def dynamic_factory(path, **kwargs):
            session = original_factory(path, **kwargs)

            def dynamic_output(_names, feeds):
                batch_size = next(iter(feeds.values())).shape[0]
                return [np.zeros((batch_size, 1000), dtype=np.float32)]

            session.run.side_effect = dynamic_output
            return session

        self.factory.side_effect = dynamic_factory
        backend = self.backend(GPUBackend, batch_warmup_size=3)
        backend.prepare()
        single_session, batch_session = self.sessions[:2]
        single_calls = single_session.run.call_count
        batch_calls = batch_session.run.call_count
        outputs = backend.infer_batch("mobilenetv2", ["input.png", "input.png", "input.png"])
        self.assertEqual([value.shape for value in outputs], [(1, 1000)] * 3)
        self.assertEqual(single_session.run.call_count, single_calls)
        self.assertEqual(batch_session.run.call_count, batch_calls + 1)
        backend.infer("mobilenetv2", "input.png")
        self.assertEqual(single_session.run.call_count, single_calls + 1)
        self.assertEqual(batch_session.run.call_count, batch_calls + 1)
        backend.close()

    def test_cpu_backend_rejects_gpu_batch_shape_warmup(self):
        with self.assertRaisesRegex(ValueError, "only supported for GPU"):
            self.backend(CPUBackend, batch_warmup_size=2)

    def test_parallel_batch_preprocessing_executor_lifecycle(self):
        original_factory = self.factory.side_effect

        def dynamic_factory(path, **kwargs):
            session = original_factory(path, **kwargs)

            def dynamic_output(_names, feeds):
                batch_size = next(iter(feeds.values())).shape[0]
                return [np.zeros((batch_size, 1000), dtype=np.float32)]

            session.run.side_effect = dynamic_output
            return session

        self.factory.side_effect = dynamic_factory
        backend = self.backend(GPUBackend, batch_warmup_size=3, preprocess_workers=2)
        backend.prepare()
        self.assertIsNotNone(backend._preprocess_executor)
        outputs = backend.infer_batch("mobilenetv2", ["input.png", "input.png", "input.png"])
        self.assertEqual([value.shape for value in outputs], [(1, 1000)] * 3)
        backend.close()
        self.assertIsNone(backend._preprocess_executor)

    def test_cpu_backend_rejects_parallel_preprocessing(self):
        with self.assertRaisesRegex(ValueError, "only supported for GPU"):
            self.backend(CPUBackend, preprocess_workers=2)

    def test_lifecycle_and_reprepare_after_close(self):
        backend = self.backend()
        with self.assertRaisesRegex(RuntimeError, "not prepared"):
            backend.infer("mobilenetv2", "input.png")
        backend.prepare()
        backend.close()
        backend.close()
        self.assertFalse(backend.ready)
        self.assertEqual(backend.session_providers, {})
        with self.assertRaises(RuntimeError):
            backend.infer("mobilenetv2", "input.png")
        backend.prepare()
        self.assertEqual(self.factory.call_count, 4)

    def test_gpu_provider_absent(self):
        self.providers.return_value = ["CPUExecutionProvider"]
        backend = self.backend(GPUBackend)
        with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider.*unavailable"):
            backend.prepare()
        self.factory.assert_not_called()
        self.assertFalse(backend.ready)

    def test_gpu_session_fallback_is_rejected(self):
        def cpu_only(path, **kwargs):
            session = self.make_session(path, **kwargs)
            session.get_providers.return_value = ["CPUExecutionProvider"]
            return session

        self.factory.side_effect = cpu_only
        backend = self.backend(GPUBackend)
        with self.assertRaisesRegex(RuntimeError, "fallback rejected"):
            backend.prepare()
        self.assertFalse(backend.ready)
        self.assertEqual(backend.session_providers, {})

    def test_partial_prepare_failure_cleans_up_and_can_retry(self):
        def failing(path, **kwargs):
            if "resnet" in path:
                raise RuntimeError("broken second model")
            return self.make_session(path, **kwargs)

        self.factory.side_effect = failing
        backend = self.backend(profile_dir=self.root / "profiles")
        with self.assertRaisesRegex(RuntimeError, "broken second model"):
            backend.prepare()
        self.assertFalse(backend.ready)
        self.assertEqual(backend.session_providers, {})
        self.sessions[0].end_profiling.assert_called_once()
        self.factory.side_effect = self.make_session
        backend.prepare()
        self.assertTrue(backend.ready)

    def test_missing_model_does_not_create_sessions(self):
        (self.root / MODEL_REGISTRY["resnet50"].filename).unlink()
        backend = self.backend()
        with self.assertRaisesRegex(RuntimeError, "file not found"):
            backend.prepare()
        self.factory.assert_not_called()

    def test_bad_metadata_is_rejected(self):
        for shape, dtype in (
            ([1, 224, 224, 3], "tensor(float)"),
            ([1, 3, 224, 224], "tensor(double)"),
        ):

            def malformed(path, **kwargs):
                session = self.make_session(path, **kwargs)
                session.get_inputs.return_value[0].shape = shape
                session.get_inputs.return_value[0].type = dtype
                return session

            self.factory.side_effect = malformed
            backend = self.backend()
            with self.subTest(shape=shape, dtype=dtype), self.assertRaisesRegex(
                RuntimeError, "invalid"
            ):
                backend.prepare()
            self.assertFalse(backend.ready)

    def test_bad_requests_do_not_poison_next_job(self):
        backend = self.backend()
        backend.prepare()
        for model in ("unknown", None, []):
            with self.subTest(model=model), self.assertRaises(ValueError):
                backend.infer(model, "input.png")
        with self.assertRaises(FileNotFoundError):
            backend.infer("mobilenetv2", "missing.png")
        with self.assertRaises(ValueError):
            backend.infer("mobilenetv2", "../outside.png")
        (self.root / "bad.jpg").write_bytes(b"bad image")
        with self.assertRaises(OSError):
            backend.infer("mobilenetv2", "bad.jpg")
        backend.infer("mobilenetv2", "input.png")

    def test_input_root_is_independent_of_cwd(self):
        backend = self.backend()
        backend.prepare()
        previous = Path.cwd()
        try:
            os.chdir(self.root / "models")
            backend.infer("resnet50", "input.png")
        finally:
            os.chdir(previous)

    def test_cuda_precision_provider_setting_is_explicit(self):
        backend = self.backend(GPUBackend)
        backend.prepare()
        import edge_scheduler.inference.onnx_backend as backend_module

        requested = [call.kwargs["providers"][0][1] for call in self.factory.call_args_list]
        for options in requested:
            if backend_module._ort_version_at_least(1, 18):
                self.assertEqual(options["use_tf32"], 0)
            else:
                self.assertNotIn("use_tf32", options)
            self.assertEqual(options["cudnn_conv_algo_search"], "EXHAUSTIVE")
        backend.close()

        self.factory.reset_mock()
        import edge_scheduler.inference.onnx_backend as backend_module

        if backend_module._ort_version_at_least(1, 18):
            tf32_backend = self.backend(GPUBackend, use_tf32=True)
            tf32_backend.prepare()
            requested = [call.kwargs["providers"][0][1] for call in self.factory.call_args_list]
            self.assertTrue(all(options["use_tf32"] == 1 for options in requested))
        else:
            with self.assertRaisesRegex(ValueError, "use_tf32 requires ONNX Runtime >= 1.18"):
                self.backend(GPUBackend, use_tf32=True)

    def test_legacy_ort_api_omits_newer_session_and_tf32_options(self):
        import edge_scheduler.inference.onnx_backend as backend_module

        backend = self.backend(GPUBackend)
        original_factory = self.factory.side_effect

        def legacy_factory(path, sess_options=None, providers=None):
            return original_factory(path, sess_options=sess_options, providers=providers)

        preload = backend_module.ort.preload_dlls
        delattr(backend_module.ort, "preload_dlls")
        try:
            with patch.object(backend_module.ort, "__version__", "1.10.0"), patch.object(
                backend_module.ort, "InferenceSession", new=legacy_factory
            ):
                backend.prepare()
        finally:
            backend_module.ort.preload_dlls = preload

        self.preload.assert_not_called()
        requested = [call.kwargs["providers"][0][1] for call in self.factory.call_args_list]
        self.assertTrue(all("use_tf32" not in options for options in requested))
        self.assertEqual(len(self.sessions), 2)
        for session in self.sessions:
            session.disable_fallback.assert_called_once()

    def test_legacy_ort_rejects_unsupported_explicit_tf32_setting(self):
        import edge_scheduler.inference.onnx_backend as backend_module

        with patch.object(backend_module.ort, "__version__", "1.16.3"):
            with self.assertRaisesRegex(ValueError, "use_tf32 requires ONNX Runtime >= 1.18"):
                self.backend(GPUBackend, preload_cuda=False, use_tf32=True)

    def test_gpu_run_failure_is_not_retried_on_cpu(self):
        backend = self.backend(GPUBackend, device_id=2)
        backend.prepare()
        self.preload.assert_called_once()
        import edge_scheduler.inference.onnx_backend as backend_module

        expected_options = {
            "device_id": 2,
            "cudnn_conv_algo_search": "EXHAUSTIVE",
        }
        if backend_module._ort_version_at_least(1, 18):
            expected_options["use_tf32"] = 0
        self.assertEqual(
            self.factory.call_args.kwargs["providers"][0],
            ("CUDAExecutionProvider", expected_options),
        )
        session = self.sessions[0]
        count = session.run.call_count
        session.run.side_effect = RuntimeError("CUDA device lost")
        with self.assertRaisesRegex(RuntimeError, "gpu inference.*CUDA device lost"):
            backend.infer("mobilenetv2", "input.png")
        self.assertEqual(session.run.call_count, count + 1)
        self.assertEqual(self.factory.call_count, 2)
        session.set_providers.assert_not_called()

    def test_invalid_output_is_rejected(self):
        backend = self.backend()
        backend.prepare()
        for output in (
            np.zeros((1, 999), np.float32),
            np.zeros((1, 1000), np.float64),
            np.full((1, 1000), np.nan, np.float32),
            "invalid",
        ):
            self.sessions[0].run.return_value = [output]
            with self.subTest(output_type=type(output)), self.assertRaises(RuntimeError):
                backend.infer("mobilenetv2", "input.png")

    def test_profile_finalization_failure_still_releases_sessions(self):
        backend = self.backend(profile_dir=self.root / "profiles")
        backend.prepare()
        self.sessions[0].end_profiling.side_effect = RuntimeError("disk error")
        with self.assertRaisesRegex(RuntimeError, "disk error"):
            backend.close()
        self.sessions[1].end_profiling.assert_called_once()
        self.assertFalse(backend.ready)
        self.assertEqual(backend.session_providers, {})
        backend.close()

    def test_invalid_configuration(self):
        for options in (
            {"warmup_runs": 0},
            {"intra_op_num_threads": 0},
            {"device_id": -1},
            {"warmup_runs": True},
            {"use_tf32": 1},
            {"cudnn_conv_algo_search": "UNKNOWN"},
            {"gpu_mem_limit_mb": 0},
            {"gpu_mem_limit_mb": True},
            {"cuda_arena_extend_strategy": "invalid"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CPUBackend(**options)

    def test_cuda_memory_options_are_gpu_only_and_forwarded_when_set(self):
        for options in (
            {"gpu_mem_limit_mb": 512},
            {"cuda_arena_extend_strategy": "kSameAsRequested"},
        ):
            with self.subTest(options=options), self.assertRaisesRegex(
                ValueError, "only supported for GPU"
            ):
                self.backend(CPUBackend, **options)

        backend = self.backend(
            GPUBackend,
            gpu_mem_limit_mb=512,
            cuda_arena_extend_strategy="kSameAsRequested",
        )
        backend.prepare()
        requested = [call.kwargs["providers"][0][1] for call in self.factory.call_args_list]
        for options in requested:
            self.assertEqual(options["gpu_mem_limit"], 512_000_000)
            self.assertEqual(options["arena_extend_strategy"], "kSameAsRequested")

    def test_trace_requires_cuda_compute_not_copy_or_provider_list(self):
        path = self.root / "trace.json"
        events = [
            {"cat": "Session", "args": {"provider": "CUDAExecutionProvider"}},
            {"cat": "Node", "args": {"provider": "CPUExecutionProvider", "op_name": "Conv"}},
            {
                "cat": "Node",
                "args": {"provider": "CUDAExecutionProvider", "op_name": "MemcpyFromHost"},
            },
        ]
        path.write_text(json.dumps(events))
        self.assertFalse(summarize_profile(path)["cuda_compute_verified"])
        events.append(
            {"cat": "Node", "args": {"provider": "CUDAExecutionProvider", "op_name": "Conv"}}
        )
        path.write_text(json.dumps(events))
        self.assertTrue(summarize_profile(path)["cuda_compute_verified"])


if __name__ == "__main__":
    unittest.main()
