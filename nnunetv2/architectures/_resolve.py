"""Resolve the former site-packages location without modifying third-party files."""
from importlib import import_module

LEGACY_MODULE = "dynamic_network_architectures.architectures.unet_multimodalv2"
LOCAL_MODULE = "nnunetv2.architectures.unet_multimodalv2"


def resolve_project_architecture(class_path):
    module, _, name = class_path.rpartition(".")
    if module not in (LEGACY_MODULE, LOCAL_MODULE):
        return None
    try:
        architecture = import_module(LOCAL_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != LOCAL_MODULE:
            raise
        raise ModuleNotFoundError(
            "The project architecture source is missing. Add the original "
            "unet_multimodalv2.py to nnunetv2/architectures/ and reinstall Counterfactual_Reperfusion."
        ) from exc
    return getattr(architecture, name)
