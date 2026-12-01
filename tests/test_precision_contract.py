"""Precision metadata must agree across T11 calibration and T13 scheduling."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from edge_scheduler.artifacts import runtime_packages
from edge_scheduler.core.models import Device
from edge_scheduler.main import build_pipeline, parse_args
from edge_scheduler.runtime.schedulers import ServiceTimeProfile


def fixture(path, tf32):
    data = {
        "run_type": "profiling",
        "status": "passed",
        "trace_enabled": False,
        "profiles": [
            {
                "model_id": model,
                "device": device.value,
                "status": "passed",
                "mean_service_s": 0.05 if device is Device.CPU else 0.01,
            }
            for model in ("mobilenetv2", "resnet50")
            for device in (Device.CPU, Device.GPU)
        ],
    }
    if tf32 is not None:
        data["cuda_tf32"] = tf32
        data["cuda_cudnn_conv_algo_search"] = "EXHAUSTIVE"
        data["packages"] = runtime_packages()
    path.write_text(json.dumps(data))
    return path


class PrecisionContractTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def arguments(self, profile, *opts):
        return parse_args(
            [
                "--scheduler",
                "resource-aware",
                "--service-profile",
                str(profile),
                "--no-gpu-telemetry",
                *opts,
            ]
        )

    def _assert_build_rejected(self, args, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            pipeline = build_pipeline(args, self.root)
            for component in (
                pipeline.display,
                pipeline.monitor,
                pipeline.collector,
                pipeline.logger,
            ):
                if component is not None:
                    try:
                        component.close()
                    except Exception:
                        pass

    def test_missing_precision_metadata_requires_new_profile(self):
        profile = fixture(self.root / "old.json", None)
        self.assertIsNone(ServiceTimeProfile.from_file(profile).cuda_tf32)
        args = self.arguments(profile)
        self._assert_build_rejected(args, "legacy T11 profile")

    def test_profile_precision_mismatch_is_rejected(self):
        profile = fixture(self.root / "tf32.json", True)
        args = self.arguments(profile)
        self._assert_build_rejected(args, "does not match")

    def test_cudnn_algorithm_mismatch_is_rejected(self):
        profile = fixture(self.root / "algo.json", False)
        data = json.loads(profile.read_text())
        data["cuda_cudnn_conv_algo_search"] = "DEFAULT"
        profile.write_text(json.dumps(data))
        self._assert_build_rejected(self.arguments(profile), "cuDNN algorithm search")

    def test_cudnn_algorithm_matching_nondefault_is_accepted(self):
        profile = fixture(self.root / "algo-heuristic.json", False)
        data = json.loads(profile.read_text())
        data["cuda_cudnn_conv_algo_search"] = "HEURISTIC"
        profile.write_text(json.dumps(data))
        pipeline = build_pipeline(
            self.arguments(profile, "--cudnn-conv-algo-search", "HEURISTIC"),
            self.root,
        )
        try:
            self.assertTrue(
                all(b.backend.cudnn_conv_algo_search == "HEURISTIC" for b in pipeline.backends.values())
            )
        finally:
            pipeline.collector.close()
            pipeline.logger.close()

    def test_runtime_package_mismatch_is_rejected(self):
        profile = fixture(self.root / "packages.json", False)
        data = json.loads(profile.read_text())
        current = data["packages"].get("nvidia-cudnn-cu12")
        data["packages"]["nvidia-cudnn-cu12"] = (
            "0.0.0-mismatch" if current != "0.0.0-mismatch" else "0.0.1-mismatch"
        )
        profile.write_text(json.dumps(data))
        self._assert_build_rejected(self.arguments(profile), "runtime package versions")

    def test_malformed_precision_metadata_is_rejected(self):
        profile = fixture(self.root / "bad.json", "false")
        with self.assertRaisesRegex(ValueError, "invalid cuda_tf32"):
            ServiceTimeProfile.from_file(profile)

    def test_precision_matching_profile_is_accepted(self):
        profile = fixture(self.root / "tf32.json", True)
        args = self.arguments(profile, "--cuda-tf32")
        with patch("edge_scheduler.inference.onnx_backend.ort.__version__", "1.18.0"):
            pipeline = build_pipeline(args, self.root)
            try:
                self.assertTrue(pipeline.controller.scheduler.profile.cuda_tf32)
                self.assertTrue(all(b.backend.use_tf32 for b in pipeline.backends.values()))
            finally:
                pipeline.collector.close()
                pipeline.logger.close()

    def test_tf32_is_rejected_by_legacy_ort_runtime(self):
        profile = fixture(self.root / "tf32-legacy.json", True)
        args = self.arguments(profile, "--cuda-tf32")
        with patch("edge_scheduler.inference.onnx_backend.ort.__version__", "1.16.3"):
            self._assert_build_rejected(args, "use_tf32 requires ONNX Runtime >= 1.18")


if __name__ == "__main__":
    unittest.main()
