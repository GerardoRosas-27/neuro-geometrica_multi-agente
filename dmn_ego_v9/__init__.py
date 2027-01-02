"""Arquitectura v9 (Fase 1): Red Neuronal por Defecto (DMN) y Ego Predictivo.

Este paquete implementa **conciencia funcional / de acceso** (auto-modelo predictivo,
error causal de autopredicción, memoria autobiográfica con *idle replay* y fricción
intersubjetiva multi-agente) acoplada a `quantum_metacog` (v8.1) y `fep_marcus_core`.
No afirma conciencia fenoménica (*qualia*).
"""
from .autobiographical_memory import AutobiographicalMemory
from .dmn_loop import (
    BaseMetacogAdapter,
    DMNLoop,
    FepMarcusMetacogAdapter,
    MetacogDMNBridge,
    TrilayerMpoAdapter,
)
from .interfaces import (
    ACTION_NAMES,
    FEATURE_DIM,
    N_ACTIONS,
    N_REGIMES,
    REGIME_NAMES,
    TRAIT_DIM,
    TRAIT_NAMES,
    AutobiographicalSummary,
    ContextSignal,
    DmnStepOutcome,
    EpisodeRecord,
    MetacogSnapshot,
    PeerFeedback,
    PhaseHooks,
    SelfPrediction,
)
from .self_model import (
    SelfModelState,
    compute_causal_ego_modulation,
    compute_self_prediction_error,
    cosine_similarity,
    extract_self_features,
    infer_context_regime,
    js_divergence_norm,
    predict_own_response,
    update_self_model,
)
from .social_ego_friction import PeerObserverModel, SocialEgoFrictionEngine
from .claim_audit import audit_llm_narrative, build_tagged_ego_claims
from .ego_drift_monitor import EgoDriftMonitor
from .ego_falsification import (
    EgoFalsificationEngine,
    FalsificationEvidence,
    FalsificationRecord,
    RevisionProposal,
)
from .ego_revision_gate import EgoRevisionGate, RevisionDecision
from .metrics_v9_1 import (
    compute_action_entropy_norm,
    compute_auroc,
    compute_brier,
    compute_decision_and_prediction_metrics,
    compute_ece,
    compute_identity_metrics,
    holm_bonferroni_adjust,
    paired_stats_with_ci95,
    summarize_with_ci95,
)
from .v9_1_loop import FalsifiableEgoLoop, V9_1_VARIANTS

__all__ = [
    "ACTION_NAMES",
    "FEATURE_DIM",
    "N_ACTIONS",
    "N_REGIMES",
    "REGIME_NAMES",
    "TRAIT_DIM",
    "TRAIT_NAMES",
    "V9_1_VARIANTS",
    "AutobiographicalMemory",
    "AutobiographicalSummary",
    "BaseMetacogAdapter",
    "ContextSignal",
    "DMNLoop",
    "DmnStepOutcome",
    "EgoDriftMonitor",
    "EgoFalsificationEngine",
    "EgoRevisionGate",
    "EpisodeRecord",
    "FalsifiableEgoLoop",
    "FalsificationEvidence",
    "FalsificationRecord",
    "FepMarcusMetacogAdapter",
    "MetacogDMNBridge",
    "MetacogSnapshot",
    "PeerFeedback",
    "PeerObserverModel",
    "PhaseHooks",
    "RevisionDecision",
    "RevisionProposal",
    "SelfModelState",
    "SelfPrediction",
    "SocialEgoFrictionEngine",
    "TrilayerMpoAdapter",
    "audit_llm_narrative",
    "build_tagged_ego_claims",
    "compute_action_entropy_norm",
    "compute_auroc",
    "compute_brier",
    "compute_causal_ego_modulation",
    "compute_decision_and_prediction_metrics",
    "compute_ece",
    "compute_identity_metrics",
    "compute_self_prediction_error",
    "cosine_similarity",
    "extract_self_features",
    "holm_bonferroni_adjust",
    "infer_context_regime",
    "js_divergence_norm",
    "paired_stats_with_ci95",
    "predict_own_response",
    "summarize_with_ci95",
    "update_self_model",
]
