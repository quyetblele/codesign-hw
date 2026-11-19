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

    def test_missing_precision_metadata_requires_new_profile(self):
        profile = fixture(self.root / "old.json", None)
        self.assertIsNone(ServiceTimeProfile.from_file(profile).cuda_tf32)
        args = self.arguments(profile)
        with self.assertRaisesRegex(ValueError, "legacy T11 profile"):
            build_pipeline(args, self.root)

    def test_profile_precision_mismatch_is_rejected(self):
        profile = fixture(self.root / "tf32.json", True)
        args = self.arguments(profile)
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_pipeline(args, self.root)

    def test_cudnn_algorithm_mismatch_is_rejected(self):
        profile = fixture(self.root / "algo.json", False)
        data = json.loads(profile.read_text())
        data["cuda_cudnn_conv_algo_search"] = "DEFAULT"
        profile.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "cuDNN algorithm search"):
            build_pipeline(self.arguments(profile), self.root)

    def test_runtime_package_mismatch_is_rejected(self):
        profile = fixture(self.root / "packages.json", False)
        data = json.loads(profile.read_text())
        data["packages"]["nvidia-cudnn-cu12"] = "9.27.0.42"
        profile.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "runtime package versions"):
            build_pipeline(self.arguments(profile), self.root)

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
            with self.assertRaisesRegex(ValueError, "use_tf32 requires ONNX Runtime >= 1.18"):
                build_pipeline(args, self.root)


if __name__ == "__main__":
    unittest.main()
