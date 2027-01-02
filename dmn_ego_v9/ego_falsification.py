"""Motor de falsación y revisión del auto-modelo (`EgoFalsificationEngine`).

Implementa §2.1 A de V9.1:
  - `register_prediction(...)`       : estrictamente pre-acción (cero fuga).
  - `observe_outcome(...)`           : única puerta donde entra la observación/recompensa.
  - `compute_falsification_evidence`: combina tasa de refutaciones, z-score de NLL,
                                       diagnóstico del monitor de deriva y fiabilidad
                                       del calibrador.
  - `detect_regime_shift(...)`       : identifica regímenes desplazados con certeza.
  - `propose_model_revision(...)`    : entrena un candidato **solo** en `train_episodes`,
                                       nunca en `val_episodes`. Si el calibrador externo
                                       no es confiable (`calibrator_trusted=False`), aísla
                                       los pesos de confianza del calibrador degradado (T4).
  - `evaluate_revision(...)`         : delega la aprobación en `EgoRevisionGate`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .autobiographical_memory import _predict_from_features
from .ego_drift_monitor import EgoDriftMonitor
from .ego_revision_gate import EgoRevisionGate, RevisionDecision
from .interfaces import (
    ACTION_NAMES,
    ContextSignal,
    EpisodeRecord,
    N_ACTIONS,
    REGIME_NAMES,
    SelfPrediction,
)
from .self_model import (
    SelfModelState,
    _normalize_probs,
    compute_self_prediction_error,
    update_self_model,
)


@dataclass
class FalsificationRecord:
    """Traza completa de una predicción falsable del Ego (antes y después del resultado)."""

    episode_id: int
    tick: int
    regime_idx: int
    regime_name: str
    phase_label: str
    model_version_step: int
    model_sha256: str
    predicted_action: int
    predicted_action_probs: List[float]
    predicted_confidence: float
    predicted_reward: float
    features: List[float]
    is_heldout_eval: bool = False
    used_for_update: bool = False
    # Campos rellenados ÚNICAMENTE en observe_outcome()
    observed: bool = False
    actual_action: Optional[int] = None
    actual_confidence: Optional[float] = None
    actual_policy_probs: Optional[List[float]] = None
    observed_reward: Optional[float] = None
    optimal_reward: Optional[float] = None
    action_hit: float = 0.0
    action_nll: float = 0.0
    policy_brier: float = 0.0
    eps_self: float = 0.0
    conf_err: float = 0.0
    surprise_score: float = 0.0
    is_refuted: bool = False
    revision_decision: str = "none"
    revision_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FalsificationRecord":
        return cls(
            episode_id=int(data["episode_id"]),
            tick=int(data["tick"]),
            regime_idx=int(data["regime_idx"]),
            regime_name=str(data.get("regime_name", REGIME_NAMES[int(data["regime_idx"]) % 4])),
            phase_label=str(data.get("phase_label", "A")),
            model_version_step=int(data.get("model_version_step", 0)),
            model_sha256=str(data.get("model_sha256", "")),
            predicted_action=int(data["predicted_action"]),
            predicted_action_probs=[float(x) for x in data.get("predicted_action_probs", [0.25] * N_ACTIONS)],
            predicted_confidence=float(data.get("predicted_confidence", 0.5)),
            predicted_reward=float(data.get("predicted_reward", 0.5)),
            features=[float(x) for x in data.get("features", [])],
            is_heldout_eval=bool(data.get("is_heldout_eval", False)),
            used_for_update=bool(data.get("used_for_update", False)),
            observed=bool(data.get("observed", False)),
            actual_action=int(data["actual_action"]) if data.get("actual_action") is not None else None,
            actual_confidence=float(data["actual_confidence"]) if data.get("actual_confidence") is not None else None,
            actual_policy_probs=(
                [float(x) for x in data["actual_policy_probs"]]
                if data.get("actual_policy_probs") is not None
                else None
            ),
            observed_reward=float(data["observed_reward"]) if data.get("observed_reward") is not None else None,
            optimal_reward=float(data["optimal_reward"]) if data.get("optimal_reward") is not None else None,
            action_hit=float(data.get("action_hit", 0.0)),
            action_nll=float(data.get("action_nll", 0.0)),
            policy_brier=float(data.get("policy_brier", 0.0)),
            eps_self=float(data.get("eps_self", 0.0)),
            conf_err=float(data.get("conf_err", 0.0)),
            surprise_score=float(data.get("surprise_score", 0.0)),
            is_refuted=bool(data.get("is_refuted", False)),
            revision_decision=str(data.get("revision_decision", "none")),
            revision_reason=str(data.get("revision_reason", "")),
        )


@dataclass
class FalsificationEvidence:
    """Resumen cuantitativo de la evidencia contra el auto-modelo vigente."""

    window_n: int
    refuted_count: int
    refutation_rate: float
    mean_nll: float
    mean_eps_self: float
    mean_surprise: float
    drift_state: str
    drift_score: float
    nll_z_score: float
    shifted_regimes: List[int]
    calibrator_suspect: bool
    calibrator_drift_score: float
    evidence_strength: float
    diagnosis_uncertainty: float
    should_propose_revision: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RevisionProposal:
    """Hipótesis candidata de actualización del auto-modelo."""

    tick: int
    source_sha256: str
    candidate_sha256: str
    candidate_model: SelfModelState
    train_n: int
    val_n: int
    shifted_regimes: List[int]
    evidence_strength: float
    calibrator_trusted: bool
    drift_state: str
    rationale: str


class EgoFalsificationEngine:
    """Gestiona predicciones falsables, detección de refutaciones y propuestas de revisión."""

    def __init__(
        self,
        *,
        refutation_prob_threshold: float = 0.36,
        refutation_eps_threshold: float = 0.40,
        refutation_conf_threshold: float = 0.34,
        evidence_threshold: float = 0.42,
        max_records: int = 512,
    ) -> None:
        self.refutation_prob_threshold = float(refutation_prob_threshold)
        self.refutation_eps_threshold = float(refutation_eps_threshold)
        self.refutation_conf_threshold = float(refutation_conf_threshold)
        self.evidence_threshold = float(evidence_threshold)
        self.max_records = max(32, int(max_records))

        self.records: List[FalsificationRecord] = []
        self.total_predictions: int = 0
        self.total_refutations: int = 0
        self.total_proposals: int = 0
        self.total_revisions_accepted: int = 0

    def register_prediction(
        self,
        *,
        episode_id: int,
        tick: int,
        context: ContextSignal,
        pred: SelfPrediction,
        self_model: SelfModelState,
        is_heldout_eval: bool = False,
    ) -> FalsificationRecord:
        """Registra una predicción estrictamente pre-acción (sin acceso a resultados)."""
        r_idx = int(max(0, min(len(REGIME_NAMES) - 1, pred.regime_idx)))
        rec = FalsificationRecord(
            episode_id=int(episode_id),
            tick=int(tick),
            regime_idx=r_idx,
            regime_name=REGIME_NAMES[r_idx],
            phase_label=str(context.phase_label),
            model_version_step=int(self_model.version_step),
            model_sha256=self_model.sha256()[:16],
            predicted_action=int(pred.predicted_action),
            predicted_action_probs=[round(float(x), 6) for x in _normalize_probs(pred.action_probs, N_ACTIONS)],
            predicted_confidence=round(float(pred.predicted_confidence), 6),
            predicted_reward=round(float(pred.predicted_reward), 6),
            features=[round(float(x), 6) for x in pred.features],
            is_heldout_eval=bool(is_heldout_eval),
            used_for_update=False,
        )
        self.total_predictions += 1
        self.records.append(rec)
        if len(self.records) > self.max_records:
            self.records = self.records[-self.max_records:]
        return rec

    def observe_outcome(
        self,
        record: FalsificationRecord,
        *,
        actual_action: int,
        actual_confidence: float,
        actual_policy_probs: Optional[Sequence[float]] = None,
        observed_reward: Optional[float] = None,
        optimal_reward: Optional[float] = None,
    ) -> FalsificationRecord:
        """Contrasta la predicción previa con la observación real (cero fuga)."""
        a_idx = int(max(0, min(N_ACTIONS - 1, actual_action)))
        a_conf = float(max(0.01, min(0.99, actual_confidence)))
        p_hat = _normalize_probs(record.predicted_action_probs, N_ACTIONS)
        dummy_pred = SelfPrediction(
            predicted_action=record.predicted_action,
            action_probs=[float(x) for x in p_hat],
            predicted_confidence=record.predicted_confidence,
            predicted_reward=record.predicted_reward,
            regime_idx=record.regime_idx,
            self_uncertainty=0.5,
            features=list(record.features),
        )
        err = compute_self_prediction_error(
            dummy_pred,
            a_idx,
            a_conf,
            actual_policy_probs=actual_policy_probs,
        )
        y = np.zeros(N_ACTIONS, dtype=np.float64)
        y[a_idx] = 1.0
        p_brier = float(np.sum((p_hat - y) ** 2))
        p_act = float(max(1e-6, min(1.0, p_hat[a_idx])))
        surprise = float(max(0.0, min(1.0, 1.0 - math.exp(-0.55 * float(err["action_nll"])))))

        is_refuted = bool(
            (a_idx != record.predicted_action and p_act < self.refutation_prob_threshold)
            or float(err["eps_self"]) >= self.refutation_eps_threshold
            or float(err["conf_err"]) >= self.refutation_conf_threshold
        )

        record.observed = True
        record.actual_action = a_idx
        record.actual_confidence = round(a_conf, 6)
        record.actual_policy_probs = (
            [round(float(x), 6) for x in _normalize_probs(actual_policy_probs, N_ACTIONS)]
            if actual_policy_probs is not None
            else None
        )
        record.observed_reward = (
            round(float(max(0.0, min(1.0, observed_reward))), 6) if observed_reward is not None else None
        )
        record.optimal_reward = (
            round(float(max(0.0, min(1.0, optimal_reward))), 6) if optimal_reward is not None else None
        )
        record.action_hit = float(err["action_hit"])
        record.action_nll = round(float(err["action_nll"]), 6)
        record.policy_brier = round(p_brier, 6)
        record.eps_self = round(float(err["eps_self"]), 6)
        record.conf_err = round(float(err["conf_err"]), 6)
        record.surprise_score = round(surprise, 6)
        record.is_refuted = is_refuted
        if is_refuted:
            self.total_refutations += 1
        return record

    def detect_regime_shift(self, drift_monitor: EgoDriftMonitor) -> Tuple[bool, List[int], float]:
        diag = drift_monitor.diagnose()
        shifted = [int(r) for r in diag.get("shifted_regimes", [])]
        is_shift = bool(
            diag.get("state") in ("regime_shift", "progressive_drift", "persistent_model_failure")
            or (shifted and float(diag.get("drift_score", 0.0)) >= 0.45)
        )
        return is_shift, shifted, float(diag.get("drift_score", 0.0))

    def compute_falsification_evidence(
        self,
        drift_monitor: EgoDriftMonitor,
        *,
        recent_window: int = 20,
    ) -> FalsificationEvidence:
        obs = [r for r in self.records if r.observed][-max(4, int(recent_window)):]
        diag = drift_monitor.diagnose()
        if not obs:
            return FalsificationEvidence(
                window_n=0,
                refuted_count=0,
                refutation_rate=0.0,
                mean_nll=0.0,
                mean_eps_self=0.0,
                mean_surprise=0.0,
                drift_state=str(diag.get("state", "nominal")),
                drift_score=float(diag.get("drift_score", 0.0)),
                nll_z_score=float(diag.get("nll_z_score", 0.0)),
                shifted_regimes=list(diag.get("shifted_regimes", [])),
                calibrator_suspect=bool(diag.get("calibrator_suspect", False)),
                calibrator_drift_score=float(diag.get("calibrator_drift_score", 0.0)),
                evidence_strength=0.0,
                diagnosis_uncertainty=1.0,
                should_propose_revision=False,
            )
        ref_n = sum(1 for r in obs if r.is_refuted)
        ref_rate = ref_n / len(obs)
        mean_nll = float(np.mean([r.action_nll for r in obs]))
        mean_eps = float(np.mean([r.eps_self for r in obs]))
        mean_surp = float(np.mean([r.surprise_score for r in obs]))
        drift_score = float(diag.get("drift_score", 0.0))
        cal_suspect = bool(diag.get("calibrator_suspect", False))
        cal_score = float(diag.get("calibrator_drift_score", 0.0))
        diag_state = str(diag.get("state", "nominal"))

        # Evidencia combinada acotada en [0, 1]; nunca se dispara por un único outlier aislado
        raw_ev = (
            0.40 * drift_score
            + 0.30 * ref_rate
            + 0.20 * mean_surp
            + 0.10 * max(0.0, min(1.0, (mean_eps - 0.12) / 0.45))
        )
        if diag_state in ("isolated_error", "nominal") and ref_rate < 0.35:
            raw_ev = min(raw_ev, 0.36)
        ev_strength = float(max(0.0, min(1.0, raw_ev)))

        should_prop = bool(
            (diag.get("should_consider_revision", False) and ev_strength >= self.evidence_threshold)
            or (ref_rate >= 0.45 and len(obs) >= 6 and diag_state != "isolated_error")
            or (cal_suspect and cal_score >= 0.50)
        )
        return FalsificationEvidence(
            window_n=len(obs),
            refuted_count=ref_n,
            refutation_rate=round(ref_rate, 5),
            mean_nll=round(mean_nll, 5),
            mean_eps_self=round(mean_eps, 5),
            mean_surprise=round(mean_surp, 5),
            drift_state=diag_state,
            drift_score=round(drift_score, 5),
            nll_z_score=float(diag.get("nll_z_score", 0.0)),
            shifted_regimes=list(diag.get("shifted_regimes", [])),
            calibrator_suspect=cal_suspect,
            calibrator_drift_score=round(cal_score, 5),
            evidence_strength=round(ev_strength, 5),
            diagnosis_uncertainty=float(diag.get("diagnosis_uncertainty", 0.5)),
            should_propose_revision=should_prop,
        )

    def propose_model_revision(
        self,
        *,
        tick: int,
        self_model: SelfModelState,
        evidence: FalsificationEvidence,
        train_episodes: Sequence[EpisodeRecord],
        val_episodes: Sequence[EpisodeRecord],
        anchor_episodes: Sequence[EpisodeRecord] = (),
        ewc_lambda: float = 0.16,
        calibrator_trusted: bool = True,
        n_passes: int = 2,
    ) -> Optional[RevisionProposal]:
        """Construye una hipótesis candidata entrenando SOLO sobre `train_episodes`."""
        if not train_episodes:
            return None
        self.total_proposals += 1
        src_sha = self_model.sha256()[:16]
        cand = self_model.clone()

        # Guardar parámetros del calibrador para aislarlos si el calibrador externo está degradado (T4)
        saved_conf_weights = cand.conf_weights.copy()
        saved_cal_bias = float(cand.calibration_bias_ema)

        # Focalizar aprendizaje en regímenes desplazados + mezcla ligera con anclas históricas
        shifted_set = set(int(r) for r in evidence.shifted_regimes)
        ordered_train = list(train_episodes)
        if anchor_episodes:
            ordered_train.extend(list(anchor_episodes)[: max(2, len(train_episodes) // 3)])

        for pass_i in range(max(1, int(n_passes))):
            decay = 0.85 ** pass_i
            for ep in ordered_train:
                pred = _predict_from_features(cand, ep)
                is_shifted = int(ep.regime_idx) in shifted_set
                lr_s = (0.72 if is_shifted else 0.34) * decay
                # Menor tirón EWC solo sobre regímenes explícitamente desplazados
                loc_ewc = ewc_lambda * (0.35 if is_shifted else 1.0)
                eff_conf = ep.actual_confidence if calibrator_trusted else ep.observed_reward
                update_self_model(
                    cand,
                    pred,
                    ep.actual_action,
                    eff_conf,
                    ep.observed_reward,
                    actual_policy_probs=ep.actual_policy_probs,
                    social_error=0.0,
                    ewc_lambda=loc_ewc,
                    lr_scale=lr_s,
                )

        if not calibrator_trusted:
            # Preservar integridad del calibrador ante degradación externa deliberada
            cand.conf_weights = saved_conf_weights
            cand.calibration_bias_ema = saved_cal_bias

        rationale = (
            f"state={evidence.drift_state}, ev={evidence.evidence_strength:.3f}, "
            f"ref_rate={evidence.refutation_rate:.3f}, shifted={evidence.shifted_regimes}, "
            f"cal_trusted={calibrator_trusted}"
        )
        return RevisionProposal(
            tick=int(tick),
            source_sha256=src_sha,
            candidate_sha256=cand.sha256()[:16],
            candidate_model=cand,
            train_n=len(train_episodes),
            val_n=len(val_episodes),
            shifted_regimes=list(evidence.shifted_regimes),
            evidence_strength=float(evidence.evidence_strength),
            calibrator_trusted=bool(calibrator_trusted),
            drift_state=str(evidence.drift_state),
            rationale=rationale,
        )

    def evaluate_revision(
        self,
        *,
        proposal: RevisionProposal,
        current_model: SelfModelState,
        val_episodes: Sequence[EpisodeRecord],
        anchor_episodes: Sequence[EpisodeRecord],
        revision_gate: EgoRevisionGate,
        force_sleep_eval: bool = False,
    ) -> RevisionDecision:
        dec = revision_gate.evaluate(
            tick=proposal.tick,
            current_model=current_model,
            candidate_model=proposal.candidate_model,
            val_episodes=val_episodes,
            anchor_episodes=anchor_episodes,
            shifted_regimes=proposal.shifted_regimes,
            evidence_strength=proposal.evidence_strength,
            calibrator_trusted=proposal.calibrator_trusted,
            drift_state=proposal.drift_state,
            force_sleep_eval=force_sleep_eval,
        )
        if dec.decision == "accept":
            self.total_revisions_accepted += 1
        return dec

    def summary(self) -> Dict[str, Any]:
        return {
            "total_predictions": int(self.total_predictions),
            "total_refutations": int(self.total_refutations),
            "refutation_rate": round(
                self.total_refutations / max(1, self.total_predictions), 5
            ),
            "total_proposals": int(self.total_proposals),
            "total_revisions_accepted": int(self.total_revisions_accepted),
            "recent_records_count": len(self.records),
        }

    def save_state_dict(self) -> Dict[str, Any]:
        return {
            "refutation_prob_threshold": self.refutation_prob_threshold,
            "refutation_eps_threshold": self.refutation_eps_threshold,
            "refutation_conf_threshold": self.refutation_conf_threshold,
            "evidence_threshold": self.evidence_threshold,
            "max_records": self.max_records,
            "total_predictions": self.total_predictions,
            "total_refutations": self.total_refutations,
            "total_proposals": self.total_proposals,
            "total_revisions_accepted": self.total_revisions_accepted,
            "records": [r.to_dict() for r in self.records[-128:]],
        }

    @classmethod
    def load_state_dict(cls, data: Dict[str, Any]) -> "EgoFalsificationEngine":
        eng = cls(
            refutation_prob_threshold=float(data.get("refutation_prob_threshold", 0.36)),
            refutation_eps_threshold=float(data.get("refutation_eps_threshold", 0.40)),
            refutation_conf_threshold=float(data.get("refutation_conf_threshold", 0.34)),
            evidence_threshold=float(data.get("evidence_threshold", 0.42)),
            max_records=int(data.get("max_records", 512)),
        )
        eng.total_predictions = int(data.get("total_predictions", 0))
        eng.total_refutations = int(data.get("total_refutations", 0))
        eng.total_proposals = int(data.get("total_proposals", 0))
        eng.total_revisions_accepted = int(data.get("total_revisions_accepted", 0))
        eng.records = [FalsificationRecord.from_dict(r) for r in data.get("records", [])]
        return eng
