import unittest
from unittest.mock import patch
from types import SimpleNamespace
from nnunetv2.architectures._resolve import (
    LEGACY_MODULE, LOCAL_MODULE, resolve_project_architecture,
)


class TestArchitectureResolution(unittest.TestCase):
    def test_old_and_new_path(self):
        cls = type("Example", (), {})
        with patch("nnunetv2.architectures._resolve.import_module", return_value=SimpleNamespace(Example=cls)) as load:
            for module in (LEGACY_MODULE, LOCAL_MODULE):
                self.assertIs(resolve_project_architecture(module + ".Example"), cls)
                load.assert_called_with(LOCAL_MODULE)

    def test_upstream_path_not_intercepted(self):
        self.assertIsNone(resolve_project_architecture("dynamic_network_architectures.architectures.unet.PlainConvUNet"))

    def test_missing_project_source(self):
        with patch("nnunetv2.architectures._resolve.import_module", side_effect=ModuleNotFoundError(name=LOCAL_MODULE)):
            with self.assertRaisesRegex(ModuleNotFoundError, "unet_multimodalv2.py"):
                resolve_project_architecture(LEGACY_MODULE + ".Example")

    def test_missing_dependency_not_hidden(self):
        exc = ModuleNotFoundError(name="example_dependency")
        with patch("nnunetv2.architectures._resolve.import_module", side_effect=exc):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                resolve_project_architecture(LOCAL_MODULE + ".Example")
            self.assertIs(ctx.exception, exc)


if __name__ == "__main__":
    unittest.main()
