"""Lightweight checks of the project architecture and upstream import separation."""
import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestArchitectureStructure(unittest.TestCase):
    def test_plans_entry_matches_implemented_class(self):
        config = json.loads((ROOT / 'configs/architecture_3d_fullres.json').read_text())
        path = config['architecture']['network_class_name']
        self.assertEqual(path, 'nnunetv2.architectures.unet_multimodalv2.PlainConvUNet_MultiModalv2_dec_7')
        code = ast.parse((ROOT / 'nnunetv2/architectures/unet_multimodalv2.py').read_text())
        self.assertEqual([node.name for node in code.body if isinstance(node, ast.ClassDef)],
                         ['PlainConvUNet_MultiModalv2_dec_7'])

    def test_decoder_has_six_mlps(self):
        decoder = (ROOT / 'nnunetv2/architectures/unet_decoder_multimodalv2_7.py').read_text()
        tree = ast.parse(decoder)
        mlps = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and
                isinstance(n.value.func, ast.Name) and n.value.func.id == 'MLP']
        self.assertEqual(len(mlps), 6)
        self.assertIn('x = x * gamma1 + beta1', decoder)

    def test_batch_modality_is_sample_specific(self):
        trainer = (ROOT / 'nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py').read_text()
        self.assertEqual(trainer.count('[[int(sample[7])] for sample in info_lists]'), 2)

    def test_deep_supervision_passed_to_constructor(self):
        factory = (ROOT / 'nnunetv2/utilities/get_network_from_plans.py').read_text()
        self.assertIn("architecture_kwargs['deep_supervision'] = deep_supervision", factory)


if __name__ == '__main__':
    unittest.main()
