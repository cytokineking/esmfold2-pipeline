"""Adapters that isolate optional ESMFold2 dependencies."""

from typing import TYPE_CHECKING, Any

from esmfold2_pipeline.esm_adapter.imports import EnvCheck, check_environment

if TYPE_CHECKING:
    from esmfold2_pipeline.esm_adapter.afm_bridge import AfmActivationReport
    from esmfold2_pipeline.esm_adapter.binder_design import (
        DesignCandidateArtifact,
        ModelPreflightResult,
    )
    from esmfold2_pipeline.esm_adapter.encoder_cache import (
        TargetBinderESMCEncoderCache,
    )
    from esmfold2_pipeline.esm_adapter.execution_plan import FoldOutputMode
    from esmfold2_pipeline.esm_adapter.feature_cache import (
        StaticTargetFeatureCache,
        TemplateBiasCache,
    )

__all__ = [
    "AfmActivationReport",
    "DesignCandidateArtifact",
    "EnvCheck",
    "FoldOutputMode",
    "ModelPreflightResult",
    "StaticTargetFeatureCache",
    "TargetBinderESMCEncoderCache",
    "TemplateBiasCache",
    "activate_esmfold2_acceleration",
    "check_environment",
    "forward_experimental_model",
    "preflight_models",
    "run_binder_design_artifact",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DesignCandidateArtifact": (
        "esmfold2_pipeline.esm_adapter.binder_design",
        "DesignCandidateArtifact",
    ),
    "ModelPreflightResult": (
        "esmfold2_pipeline.esm_adapter.binder_design",
        "ModelPreflightResult",
    ),
    "preflight_models": (
        "esmfold2_pipeline.esm_adapter.binder_design",
        "preflight_models",
    ),
    "run_binder_design_artifact": (
        "esmfold2_pipeline.esm_adapter.binder_design",
        "run_binder_design_artifact",
    ),
    "FoldOutputMode": (
        "esmfold2_pipeline.esm_adapter.execution_plan",
        "FoldOutputMode",
    ),
    "forward_experimental_model": (
        "esmfold2_pipeline.esm_adapter.execution_plan",
        "forward_experimental_model",
    ),
    "TemplateBiasCache": (
        "esmfold2_pipeline.esm_adapter.feature_cache",
        "TemplateBiasCache",
    ),
    "StaticTargetFeatureCache": (
        "esmfold2_pipeline.esm_adapter.feature_cache",
        "StaticTargetFeatureCache",
    ),
    "TargetBinderESMCEncoderCache": (
        "esmfold2_pipeline.esm_adapter.encoder_cache",
        "TargetBinderESMCEncoderCache",
    ),
    "activate_esmfold2_acceleration": (
        "esmfold2_pipeline.esm_adapter.afm_bridge",
        "activate_esmfold2_acceleration",
    ),
    "AfmActivationReport": (
        "esmfold2_pipeline.esm_adapter.afm_bridge",
        "AfmActivationReport",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        import importlib

        return getattr(importlib.import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
