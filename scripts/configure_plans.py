#!/usr/bin/env python3
"""Apply the project's 3D network and normalization to nnU-Net v2 plans.

Only the selected configuration's network, project flags, Z-score normalization
and normalization mask are replaced. Other automatically planned settings stay.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "architecture_3d_fullres.json"
PROJECT_KEYS = (
    "architecture", "wandb", "crop_use_ref", "info_use",
    "normalization_schemes", "use_mask_for_norm",
)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_patch_size(configuration: dict, architecture: dict) -> None:
    """Ensure the existing planned patch size supports the selected strides."""
    patch = configuration.get("patch_size")
    strides = architecture["arch_kwargs"]["strides"]
    if patch is None:
        raise ValueError("The target plans configuration is missing 'patch_size'.")
    if len(patch) != 3 or any(not isinstance(v, int) or v <= 0 for v in patch):
        raise ValueError(f"Expected positive 3D patch_size; got {patch!r}")
    if len(strides) != architecture["arch_kwargs"]["n_stages"] or any(len(s) != 3 for s in strides):
        raise ValueError("The architecture must specify 3D strides for all stages.")
    div = [math.prod(s[dim] for s in strides) for dim in range(3)]
    if any(p % d for p, d in zip(patch, div)):
        raise ValueError(
            f"Planned patch_size {patch} is incompatible with the architecture's "
            f"total downsampling factors {div}. Adjust the patch size in the "
            "generated plans or use a compatible dataset plan."
        )


def apply_configuration(plans: dict, overrides: dict, name: str) -> dict:
    if "configurations" not in plans or name not in plans["configurations"]:
        raise ValueError(f"Configuration {name!r} not found in nnUNetPlans.json")
    if any(key not in overrides for key in PROJECT_KEYS):
        raise ValueError("Override JSON is missing required project keys")
    selected = plans["configurations"][name]
    if not isinstance(selected, dict):
        raise ValueError(f"Configuration {name!r} is not a JSON object")
    # This conditional network accepts one image channel per sample.
    # Do not silently turn a multi-channel plan into a one-channel plan.
    for key in ("normalization_schemes", "use_mask_for_norm"):
        old = selected.get(key)
        if old is not None and (not isinstance(old, list) or len(old) != 1):
            raise ValueError(f"{key} must contain exactly one channel; got {old!r}")
    if overrides["normalization_schemes"] != ["ZScoreNormalization"]:
        raise ValueError("Expected normalization_schemes=['ZScoreNormalization']")
    if overrides["use_mask_for_norm"] != [True]:
        raise ValueError("Expected use_mask_for_norm=[True]")
    validate_patch_size(selected, overrides["architecture"])
    # JSON round-trip prevents mutating the input value in callers/tests.
    new_plans = json.loads(json.dumps(plans))
    target = new_plans["configurations"][name]
    for key in PROJECT_KEYS:
        target[key] = overrides[key]
    return new_plans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, required=True, help="Path to generated nnUNetPlans.json")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Architecture override JSON")
    parser.add_argument("--configuration", default="3d_fullres", help="Plans configuration to update")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--in-place", action="store_true", help="Replace plans, keeping an adjacent .bak copy")
    dest.add_argument("--output", type=Path, help="Write modified plans to this path")
    args = parser.parse_args(argv)

    plans_path = args.plans.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    plans = read_json(plans_path)
    overrides = read_json(config_path)
    updated = apply_configuration(plans, overrides, args.configuration)
    output_path = plans_path if args.in_place else args.output.expanduser().resolve()

    if not args.in_place and plans_path == output_path:
        parser.error("Use --in-place to replace the input plans")
    if args.in_place:
        backup = plans_path.with_suffix(plans_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(plans_path, backup)
            print(f"Backup: {backup}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(updated, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"Updated {args.configuration} in {output_path}")
    print("Architecture:", updated["configurations"][args.configuration]["architecture"]["network_class_name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
