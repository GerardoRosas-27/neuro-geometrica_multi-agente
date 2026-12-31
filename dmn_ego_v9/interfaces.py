"""Interfaces y contratos de datos para la Arquitectura v9 (Fase 1: DMN y Ego Predictivo).

Nota epistemológica:
    Todas las estructuras aquí definidas modelan **conciencia funcional / de acceso**
    (auto-modelo predictivo comprimido, coherencia autobiográfica, integración por
    error de autopredicción y fricción intersubjetiva). No afirman ni demuestran
    **conciencia fenoménica** (*qualia* o experiencia subjetiva).

Hooks de Fases 2–5:
    `PhaseHooks` deja expuestos parámetros opcionales y no destructivos para
    Homeostasis/Valencia (Fase 2), Workspace/Binding global (Fase 3), Agencia
    Sensorimotora con copia de eferencia (Fase 4) y Neuromodulación/Arousal (Fase 5).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

ACTION_NAMES: tuple[str, ...] = ("nutrientes", "explorar", "evitar", "conservar")
REGIME_NAMES: tuple[str, ...] = (
    "clean_reward",
    "novel_explore",
    "toxic_hazard",
    "energy_scarcity",
)
TRAIT_NAMES: tuple[str, ...] = (
    "risk_aversion",
    "exploration_drive",
    "conservation_bias",
    "metacog_trust",
    "social_openness",
    "shift_reactivity",
    "self_consistency",
    "calibration_bias",
)

N_ACTIONS = 4
N_REGIMES = 4
FEATURE_DIM = 8
TRAIT_DIM = 8


@dataclass
class PhaseHooks:
    """Hooks limpios para acoplar Fases 2–5 sin refactorizaciones masivas."""

    affective_signal: Optional[float] = None
    viability_stress: float = 0.0
    workspace_broadcast: Optional[Dict[str, float]] = None
    efference_copy: Optional[List[float]] = None
    agency_attribution: Optional[float] = None
    modulator_gain: float = 1.0
    arousal_level: float = 0.5

    def effective_gain(self, modulator_gain_override: Optional[float] = None) -> float:
        g = self.modulator_gain if modulator_gain_override is None else modulator_gain_override
        return float(max(0.1, min(3.0, g)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PhaseHooks":
        return cls(
            affective_signal=data.get("affective_signal"),
            viability_stress=float(data.get("viability_stress", 0.0)),
            workspace_broadcast=dict(data["workspace_broadcast"])
            if data.get("workspace_broadcast") is not None
            else None,
            efference_copy=list(data["efference_copy"])
            if data.get("efference_copy") is not None
            else None,
            agency_attribution=data.get("agency_attribution"),
            modulator_gain=float(data.get("modulator_gain", 1.0)),
            arousal_level=float(data.get("arousal_level", 0.5)),
        )


@dataclass
class ContextSignal:
    """Observación sensorial pre-acción en el tick t (sin fuga de recompensas)."""

    tick: int
    regime_hint: int
    nut: List[float]
    tox: List[float]
    front: List[float]
    vein: List[float]
    energy_ratio: float
    is_perturbation: bool = False
    phase_label: str = "A"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContextSignal":
        return cls(
            tick=int(data["tick"]),
            regime_hint=int(data["regime_hint"]),
            nut=[float(v) for v in data["nut"]],
            tox=[float(v) for v in data["tox"]],
            front=[float(v) for v in data["front"]],
            vein=[float(v) for v in data["vein"]],
            energy_ratio=float(data["energy_ratio"]),
            is_perturbation=bool(data.get("is_perturbation", False)),
            phase_label=str(data.get("phase_label", "A")),
        )


@dataclass
class MetacogSnapshot:
    """Resumen de la capa metacognitiva base (v8.1 MPO-POVM o FEP-MARCUS v3)."""

    confidence: float
    temperature: float
    pred_error_ema: float
    retro_or_anomaly: float
    entanglement_entropy: float = 0.0
    lambda_strength: float = 0.44
    expected_rewards: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])
    policy_probs: List[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    action_idx: int = 0
    trace_err: float = 0.0
    povm_err: float = 0.0
    bond_dim: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetacogSnapshot":
        return cls(
            confidence=float(data["confidence"]),
            temperature=float(data["temperature"]),
            pred_error_ema=float(data["pred_error_ema"]),
            retro_or_anomaly=float(data["retro_or_anomaly"]),
            entanglement_entropy=float(data.get("entanglement_entropy", 0.0)),
            lambda_strength=float(data.get("lambda_strength", 0.44)),
            expected_rewards=[float(v) for v in data.get("expected_rewards", [0.5] * 4)],
            policy_probs=[float(v) for v in data.get("policy_probs", [0.25] * 4)],
            action_idx=int(data.get("action_idx", 0)),
            trace_err=float(data.get("trace_err", 0.0)),
            povm_err=float(data.get("povm_err", 0.0)),
            bond_dim=int(data.get("bond_dim", 1)),
        )


@dataclass
class SelfPrediction:
    """Autopredicción pre-acción emitida por la DMN antes de observar el resultado."""

    predicted_action: int
    action_probs: List[float]
    predicted_confidence: float
    predicted_reward: float
    regime_idx: int
    self_uncertainty: float
    features: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SelfPrediction":
        return cls(
            predicted_action=int(data["predicted_action"]),
            action_probs=[float(v) for v in data["action_probs"]],
            predicted_confidence=float(data["predicted_confidence"]),
            predicted_reward=float(data["predicted_reward"]),
            regime_idx=int(data["regime_idx"]),
            self_uncertainty=float(data["self_uncertainty"]),
            features=[float(v) for v in data["features"]],
        )


@dataclass
class EpisodeRecord:
    """Registro episódico almacenado por la memoria autobiográfica."""

    tick: int
    episode_id: int
    regime_idx: int
    phase_label: str
    features: List[float]
    predicted_action: int
    actual_action: int
    predicted_confidence: float
    actual_confidence: float
    actual_policy_probs: List[float]
    observed_reward: float
    eps_self: float
    action_hit: float
    action_nll: float
    js_div: float
    conf_err: float
    eps_social: float = 0.0
    dissonance: float = 0.0
    contradiction_flag: bool = False
    resolved: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpisodeRecord":
        return cls(
            tick=int(data["tick"]),
            episode_id=int(data["episode_id"]),
            regime_idx=int(data["regime_idx"]),
            phase_label=str(data["phase_label"]),
            features=[float(v) for v in data["features"]],
            predicted_action=int(data["predicted_action"]),
            actual_action=int(data["actual_action"]),
            predicted_confidence=float(data["predicted_confidence"]),
            actual_confidence=float(data["actual_confidence"]),
            actual_policy_probs=[float(v) for v in data["actual_policy_probs"]],
            observed_reward=float(data["observed_reward"]),
            eps_self=float(data["eps_self"]),
            action_hit=float(data["action_hit"]),
            action_nll=float(data["action_nll"]),
            js_div=float(data["js_div"]),
            conf_err=float(data["conf_err"]),
            eps_social=float(data.get("eps_social", 0.0)),
            dissonance=float(data.get("dissonance", 0.0)),
            contradiction_flag=bool(data.get("contradiction_flag", False)),
            resolved=bool(data.get("resolved", False)),
        )


@dataclass
class AutobiographicalSummary:
    """Resumen comprimido de un ciclo de consolidación en reposo (*idle replay*)."""

    cycle_id: int
    tick_start: int
    tick_end: int
    n_episodes: int
    mean_eps_self: float
    mean_reward: float
    dominant_action: str
    regime_action_profile: List[List[float]]
    trait_snapshot: List[float]
    contradictions_before: int
    contradictions_after: int
    dissonance_resolution_rate: float
    replay_err_before: float
    replay_err_after: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AutobiographicalSummary":
        return cls(
            cycle_id=int(data["cycle_id"]),
            tick_start=int(data["tick_start"]),
            tick_end=int(data["tick_end"]),
            n_episodes=int(data["n_episodes"]),
            mean_eps_self=float(data["mean_eps_self"]),
            mean_reward=float(data["mean_reward"]),
            dominant_action=str(data["dominant_action"]),
            regime_action_profile=[[float(v) for v in row] for row in data["regime_action_profile"]],
            trait_snapshot=[float(v) for v in data["trait_snapshot"]],
            contradictions_before=int(data["contradictions_before"]),
            contradictions_after=int(data["contradictions_after"]),
            dissonance_resolution_rate=float(data["dissonance_resolution_rate"]),
            replay_err_before=float(data["replay_err_before"]),
            replay_err_after=float(data["replay_err_after"]),
        )


@dataclass
class PeerFeedback:
    """Retroalimentación intersubjetiva multi-agente (sin acceso a recompensas futuras)."""

    tick: int
    eps_social: float
    peer_consensus_probs: List[float]
    peer_consensus_conf: float
    social_surprise: float
    tom_prediction_error: float
    peer_disagreement: float
    per_peer_errors: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PeerFeedback":
        return cls(
            tick=int(data["tick"]),
            eps_social=float(data["eps_social"]),
            peer_consensus_probs=[float(v) for v in data["peer_consensus_probs"]],
            peer_consensus_conf=float(data["peer_consensus_conf"]),
            social_surprise=float(data["social_surprise"]),
            tom_prediction_error=float(data["tom_prediction_error"]),
            peer_disagreement=float(data["peer_disagreement"]),
            per_peer_errors={str(k): float(v) for k, v in data.get("per_peer_errors", {}).items()},
        )


@dataclass
class DmnStepOutcome:
    """Salida trazable completa de un tick del ciclo DMN + Metacognición."""

    tick: int
    condition: str
    phase_label: str
    regime_idx: int
    is_perturbation: bool
    base_action: int
    actual_action: int
    optimal_action: int
    predicted_action: int
    base_confidence: float
    actual_confidence: float
    predicted_confidence: float
    observed_reward: float
    optimal_hit: int
    tox_avoid_hit: Optional[int]
    eps_self: float
    action_hit: float
    action_nll: float
    js_div: float
    conf_err: float
    eps_social: float
    tom_error: float
    dissonance: float
    ego_blend_eta: float
    ego_overrode_action: bool
    autobiographical_coherence: float
    identity_retention: float
    mpo_trace_err: float = 0.0
    mpo_povm_err: float = 0.0
    mpo_bond_dim: int = 1
    mpo_entanglement_entropy: float = 0.0
    mpo_lambda: float = 0.44

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
