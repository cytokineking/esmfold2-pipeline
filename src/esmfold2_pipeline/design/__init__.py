"""Local binder design-loop components."""

from esmfold2_pipeline.design.spec import (
    BinderPromptPlan,
    DesignRunResult,
    DesignSpec,
    RuntimeModels,
)
from esmfold2_pipeline.design.loop import (
    AA_DIMS,
    CYS_IDX,
    MUTABLE_TOKEN,
    StepResult,
    build_gradient_mask,
    build_initial_soft_sequence_logits,
    calculate_confidence_for_temperature,
    design_fold_sampling_steps,
    normalized_gradient_tensor,
    plm_gradient_weight,
    run_design_loop,
    run_gradient_design_loop,
    sequence_to_one_hot,
    sequence_to_one_hot_indices,
    select_inversion_model,
    temperature_for_step,
)
from esmfold2_pipeline.design.batching import (
    DesignBucket,
    DesignLaneSpec,
    partition_design_buckets,
)
from esmfold2_pipeline.design.early_exit import (
    EarlyExitDecision,
    EarlyExitEvaluator,
)
from esmfold2_pipeline.design.lineage import (
    HarvestedCandidate,
    TrajectoryCandidateHarvester,
)
from esmfold2_pipeline.design.metrics import (
    binding_confidence_entropy,
    compute_distogram_iptm_proxy,
    compute_distogram_iptm_proxy_batch,
    entropy_to_confidence,
)
from esmfold2_pipeline.design.plm import (
    PlmStaticContext,
    compute_esmc_pseudoperplexity_nll,
    folding_trunk_to_lm_aa_vocab_matrix,
    get_plm_static_context,
    one_hot_from_probs,
    straight_through,
)
from esmfold2_pipeline.design.telemetry import (
    StepTelemetryRecord,
    TrajectoryTelemetryWriter,
)

__all__ = [
    "AA_DIMS",
    "BinderPromptPlan",
    "CYS_IDX",
    "DesignBucket",
    "DesignLaneSpec",
    "DesignRunResult",
    "DesignSpec",
    "EarlyExitDecision",
    "EarlyExitEvaluator",
    "HarvestedCandidate",
    "MUTABLE_TOKEN",
    "PlmStaticContext",
    "RuntimeModels",
    "StepResult",
    "StepTelemetryRecord",
    "TrajectoryCandidateHarvester",
    "TrajectoryTelemetryWriter",
    "build_gradient_mask",
    "build_initial_soft_sequence_logits",
    "binding_confidence_entropy",
    "calculate_confidence_for_temperature",
    "compute_distogram_iptm_proxy",
    "compute_distogram_iptm_proxy_batch",
    "compute_esmc_pseudoperplexity_nll",
    "design_fold_sampling_steps",
    "entropy_to_confidence",
    "folding_trunk_to_lm_aa_vocab_matrix",
    "get_plm_static_context",
    "normalized_gradient_tensor",
    "one_hot_from_probs",
    "partition_design_buckets",
    "plm_gradient_weight",
    "run_design_loop",
    "run_gradient_design_loop",
    "sequence_to_one_hot",
    "sequence_to_one_hot_indices",
    "select_inversion_model",
    "straight_through",
    "temperature_for_step",
]
