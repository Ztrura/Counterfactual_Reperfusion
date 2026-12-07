"""Tests for plans patching, with no clinical data or nnU-Net dependencies."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("configure_plans", ROOT / "scripts" / "configure_plans.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class TestConfigurePlans(unittest.TestCase):
    def setUp(self):
        self.original = {
            "dataset_name": "Dataset003_Stroke",
            "configurations": {
                "3d_fullres": {
                    "patch_size": [16, 384, 256],
                    "spacing": [5.0, 0.5, 0.5],
                    "batch_size": 2,
                    "normalization_schemes": ["CTNormalization"],
                    "use_mask_for_norm": [False],
                    "resampling_fn_data": "custom_resampling_fn",
                    "architecture": {"network_class_name": "old.module.OldNet"},
                },
                "2d": {"architecture": {"network_class_name": "standard.module.OtherNet"}}
            },
        }
        self.overrides = mod.read_json(ROOT / "configs" / "architecture_3d_fullres.json")

    def test_overrides_only_target_configuration(self):
        changed = mod.apply_configuration(self.original, self.overrides, "3d_fullres")
        self.assertEqual(changed["configurations"]["2d"], self.original["configurations"]["2d"])
        config = changed["configurations"]["3d_fullres"]
        self.assertEqual(config["spacing"], [5.0, 0.5, 0.5])
        self.assertEqual(config["batch_size"], 2)
        self.assertEqual(config["normalization_schemes"], ["ZScoreNormalization"])
        self.assertEqual(config["use_mask_for_norm"], [True])
        self.assertEqual(config["resampling_fn_data"], "custom_resampling_fn")
        self.assertEqual(config["architecture"], self.overrides["architecture"])
        self.assertEqual(self.original["configurations"]["3d_fullres"]["architecture"]["network_class_name"], "old.module.OldNet")
        self.assertEqual(self.original["configurations"]["3d_fullres"]["normalization_schemes"], ["CTNormalization"])

    def test_incompatible_patch_rejected(self):
        self.original["configurations"]["3d_fullres"]["patch_size"] = [16, 352, 256]
        with self.assertRaisesRegex(ValueError, "incompatible"):
            mod.apply_configuration(self.original, self.overrides, "3d_fullres")

    def test_multichannel_plan_rejected(self):
        self.original["configurations"]["3d_fullres"]["normalization_schemes"] = ["ZScoreNormalization", "ZScoreNormalization"]
        with self.assertRaisesRegex(ValueError, "exactly one channel"):
            mod.apply_configuration(self.original, self.overrides, "3d_fullres")

    def test_reference_plans_is_complete(self):
        ref = mod.read_json(ROOT / "configs" / "nnUNetPlans_reference.json")
        self.assertEqual(ref["dataset_name"], "Dataset008")
        self.assertIn("2d", ref["configurations"])
        self.assertIn("3d_fullres", ref["configurations"])
        self.assertEqual(ref["configurations"]["3d_fullres"]["patch_size"], [16, 384, 256])
        self.assertEqual(ref["configurations"]["3d_fullres"]["normalization_schemes"], ["ZScoreNormalization"])
        self.assertEqual(ref["foreground_intensity_properties_per_channel"]["0"]["mean"], 253.8228302001953)

    def test_unknown_configuration_rejected(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            mod.apply_configuration(self.original, self.overrides, "3d_lowres")

    def test_cli_creates_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nnUNetPlans.json"
            raw = json.dumps(self.original, indent=2)
            path.write_text(raw, encoding="utf-8")
            result = mod.main(["--plans", str(path), "--in-place"])
            self.assertEqual(result, 0)
            self.assertEqual((Path(directory) / "nnUNetPlans.json.bak").read_text(encoding="utf-8"), raw)
            output = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(output["configurations"]["3d_fullres"]["architecture"], self.overrides["architecture"])
            self.assertEqual(output["configurations"]["3d_fullres"]["normalization_schemes"], ["ZScoreNormalization"])
            self.assertEqual(output["configurations"]["3d_fullres"]["use_mask_for_norm"], [True])


if __name__ == "__main__":
    unittest.main()
