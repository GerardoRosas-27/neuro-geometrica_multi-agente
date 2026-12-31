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

__all__ = [
    "ACTION_NAMES",
    "FEATURE_DIM",
    "N_ACTIONS",
    "N_REGIMES",
    "REGIME_NAMES",
    "TRAIT_DIM",
    "TRAIT_NAMES",
    "AutobiographicalMemory",
    "AutobiographicalSummary",
    "BaseMetacogAdapter",
    "ContextSignal",
    "DMNLoop",
    "DmnStepOutcome",
    "EpisodeRecord",
    "FepMarcusMetacogAdapter",
    "MetacogDMNBridge",
    "MetacogSnapshot",
    "PeerFeedback",
    "PeerObserverModel",
    "PhaseHooks",
    "SelfModelState",
    "SelfPrediction",
    "SocialEgoFrictionEngine",
    "TrilayerMpoAdapter",
    "compute_causal_ego_modulation",
    "compute_self_prediction_error",
    "cosine_similarity",
    "extract_self_features",
    "infer_context_regime",
    "js_divergence_norm",
    "predict_own_response",
    "update_self_model",
]
