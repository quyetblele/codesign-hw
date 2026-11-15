import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from edge_scheduler.inference.model_registry import resolve_project_root


class ProjectRootTests(unittest.TestCase):
    def test_source_layout_is_discovered_from_module_path(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            module = root / "src" / "edge_scheduler" / "inference" / "model_registry.py"
            module.parent.mkdir(parents=True)
            (root / "models").mkdir()
            (root / "inputs").mkdir()
            elsewhere = root / "caller"
            elsewhere.mkdir()

            self.assertEqual(
                resolve_project_root(module, working_directory=elsewhere),
                root.resolve(),
            )

    def test_configured_root_takes_precedence(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "asset-root"
            root.mkdir()
            module = Path(temporary) / "site-packages" / "edge_scheduler" / "model_registry.py"

            self.assertEqual(
                resolve_project_root(module, configured_root=str(root)),
                root.resolve(),
            )

    def test_installed_package_uses_working_directory_fallback(self):
        with TemporaryDirectory() as temporary:
            cwd = Path(temporary) / "project-assets"
            cwd.mkdir()
            module = Path(temporary) / "venv" / "site-packages" / "edge_scheduler" / "model_registry.py"

            self.assertEqual(
                resolve_project_root(module, working_directory=cwd),
                cwd.resolve(),
            )

    def test_missing_configured_root_is_rejected(self):
        with TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing"
            with self.assertRaises(NotADirectoryError):
                resolve_project_root(configured_root=str(missing))


if __name__ == "__main__":
    unittest.main()
