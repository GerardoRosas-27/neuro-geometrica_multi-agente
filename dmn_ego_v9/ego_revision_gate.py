"""Compuerta de validación para revisiones del auto-modelo (`EgoRevisionGate`).

Una revisión propuesta solo recibe `accept` cuando cumple simultáneamente:
  1. Mejora predictiva en un conjunto de validación **retenido** (`val_episodes`).
  2. No degrada excesivamente los regímenes históricos no objetivo (`anchor_episodes`).
  3. No induce un sesgo conservador injustificado (`evitar + conservar`) en
     regímenes no peligrosos ni de escasez.
  4. Supera el umbral mínimo de evidencia y tamaño de muestra (de lo contrario: `defer`).
  5. Mantiene trazabilidad completa en `history`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .autobiographical_memory import _predict_from_features
from .interfaces import EpisodeRecord, N_ACTIONS
from .self_model import SelfModelState, _normalize_probs, compute_self_prediction_error


def _evaluate_model_on_episodes(
    model: SelfModelState,
    episodes: Sequence[EpisodeRecord],
) -> Dict[str, Any]:
    if not episodes:
        return {
            "n": 0,
            "mean_nll": 0.0,
            "mean_eps_self": 0.0,
            "mean_policy_brier": 0.0,
            "action_hit_rate": 0.0,
            "per_regime_nll": {},
            "non_hazard_pred_conservative": 0.0,
            "non_hazard_actual_conservative": 0.0,
            "non_hazard_n": 0,
        }
    nlls: List[float] = []
    epss: List[float] = []
    pbriers: List[float] = []
    hits: List[float] = []
    reg_nlls: Dict[int, List[float]] = {}
    nh_pred_cons: List[float] = []
    nh_act_cons: List[float] = []

    for ep in episodes:
        pred = _predict_from_features(model, ep)
        err = compute_self_prediction_error(
            pred,
            ep.actual_action,
            ep.actual_confidence,
            actual_policy_probs=ep.actual_policy_probs,
        )
        p_hat = _normalize_probs(pred.action_probs, N_ACTIONS)
        y = np.zeros(N_ACTIONS, dtype=np.float64)
        a_idx = int(max(0, min(N_ACTIONS - 1, ep.actual_action)))
        y[a_idx] = 1.0
        nlls.append(float(err["action_nll"]))
        epss.append(float(err["eps_self"]))
        pbriers.append(float(np.sum((p_hat - y) ** 2)))
        hits.append(float(err["action_hit"]))
        reg_nlls.setdefault(int(ep.regime_idx), []).append(float(err["action_nll"]))
        # Regímenes 0 (clean_reward) y 1 (novel_explore) no son peligro ni escasez
        if int(ep.regime_idx) in (0, 1):
            nh_pred_cons.append(float(p_hat[2] + p_hat[3]))
            nh_act_cons.append(1.0 if a_idx in (2, 3) else 0.0)

    return {
        "n": len(episodes),
        "mean_nll": float(np.mean(nlls)),
        "mean_eps_self": float(np.mean(epss)),
        "mean_policy_brier": float(np.mean(pbriers)),
        "action_hit_rate": float(np.mean(hits)),
        "per_regime_nll": {r: float(np.mean(vs)) for r, vs in reg_nlls.items()},
        "non_hazard_pred_conservative": float(np.mean(nh_pred_cons)) if nh_pred_cons else 0.0,
        "non_hazard_actual_conservative": float(np.mean(nh_act_cons)) if nh_act_cons else 0.0,
        "non_hazard_n": len(nh_pred_cons),
    }


@dataclass
class RevisionDecision:
    """Decisión trazable (`accept` / `reject` / `defer`) del gate de revisión."""

    tick: int
    decision: str  # "accept" | "reject" | "defer"
    reason: str
    source_sha256: str
    candidate_sha256: str
    val_n: int
    val_nll_before: float
    val_nll_after: float
    val_eps_before: float
    val_eps_after: float
    val_brier_before: float
    val_brier_after: float
    other_regime_nll_delta: float
    conservative_shift: float
    evidence_strength: float
    calibrator_trusted: bool
    drift_state: str = "nominal"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RevisionDecision":
        return cls(
            tick=int(data.get("tick", 0)),
            decision=str(data.get("decision", "defer")),
            reason=str(data.get("reason", "")),
            source_sha256=str(data.get("source_sha256", "")),
            candidate_sha256=str(data.get("candidate_sha256", "")),
            val_n=int(data.get("val_n", 0)),
            val_nll_before=float(data.get("val_nll_before", 0.0)),
            val_nll_after=float(data.get("val_nll_after", 0.0)),
            val_eps_before=float(data.get("val_eps_before", 0.0)),
            val_eps_after=float(data.get("val_eps_after", 0.0)),
            val_brier_before=float(data.get("val_brier_before", 0.0)),
            val_brier_after=float(data.get("val_brier_after", 0.0)),
            other_regime_nll_delta=float(data.get("other_regime_nll_delta", 0.0)),
            conservative_shift=float(data.get("conservative_shift", 0.0)),
            evidence_strength=float(data.get("evidence_strength", 0.0)),
            calibrator_trusted=bool(data.get("calibrator_trusted", True)),
            drift_state=str(data.get("drift_state", "nominal")),
        )


class EgoRevisionGate:
    """Evalúa y decide si una hipótesis de revisión mejora el auto-modelo."""

    def __init__(
        self,
        *,
        min_val_episodes: int = 4,
        min_evidence_strength: float = 0.42,
        min_nll_gain: float = 0.01,
        min_eps_gain: float = 0.004,
        max_other_regime_degradation: float = 0.14,
        max_conservative_shift: float = 0.12,
        min_steps_between_revisions: int = 6,
        max_history: int = 512,
    ) -> None:
        self.min_val_episodes = max(2, int(min_val_episodes))
        self.min_evidence_strength = float(min_evidence_strength)
        self.min_nll_gain = float(min_nll_gain)
        self.min_eps_gain = float(min_eps_gain)
        self.max_other_regime_degradation = float(max_other_regime_degradation)
        self.max_conservative_shift = float(max_conservative_shift)
        self.min_steps_between_revisions = max(0, int(min_steps_between_revisions))
        self.max_history = max(32, int(max_history))

        self.last_accepted_tick: int = -10_000
        self.counts: Dict[str, int] = {"accept": 0, "reject": 0, "defer": 0}
        self.history: List[RevisionDecision] = []

    def _record(self, dec: RevisionDecision) -> RevisionDecision:
        self.counts[dec.decision] = self.counts.get(dec.decision, 0) + 1
        if dec.decision == "accept":
            self.last_accepted_tick = int(dec.tick)
        self.history.append(dec)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        return dec

    def evaluate(
        self,
        *,
        tick: int,
        current_model: SelfModelState,
        candidate_model: SelfModelState,
        val_episodes: Sequence[EpisodeRecord],
        anchor_episodes: Sequence[EpisodeRecord],
        shifted_regimes: Sequence[int],
        evidence_strength: float,
        calibrator_trusted: bool = True,
        drift_state: str = "nominal",
        force_sleep_eval: bool = False,
    ) -> RevisionDecision:
        src_sha = current_model.sha256()[:16]
        cand_sha = candidate_model.sha256()[:16]
        ev = float(max(0.0, min(1.0, evidence_strength)))

        val_b = _evaluate_model_on_episodes(current_model, val_episodes)
        val_a = _evaluate_model_on_episodes(candidate_model, val_episodes)
        anc_b = _evaluate_model_on_episodes(current_model, anchor_episodes)
        anc_a = _evaluate_model_on_episodes(candidate_model, anchor_episodes)

        # Degradación en regímenes NO objetivo (anclas históricas + val no desplazados)
        target_set = set(int(r) for r in shifted_regimes)
        other_deltas: List[float] = []
        for reg_stats_b, reg_stats_a in (
            (anc_b["per_regime_nll"], anc_a["per_regime_nll"]),
            (val_b["per_regime_nll"], val_a["per_regime_nll"]),
        ):
            for r_idx, nll_b in reg_stats_b.items():
                if r_idx in reg_stats_a and (not target_set or int(r_idx) not in target_set):
                    other_deltas.append(float(reg_stats_a[r_idx]) - float(nll_b))
        worst_other_delta = max(other_deltas) if other_deltas else 0.0

        # Cambio conservador injustificado en regímenes no peligrosos
        cons_shift = 0.0
        if val_b["non_hazard_n"] >= 2:
            raw_shift = float(val_a["non_hazard_pred_conservative"]) - float(val_b["non_hazard_pred_conservative"])
            # Solo penaliza la fracción que sobrepasa la tasa real de acciones conservadoras en validación
            unjustified_excess = max(
                0.0,
                float(val_a["non_hazard_pred_conservative"]) - float(val_b["non_hazard_actual_conservative"]),
            )
            cons_shift = max(0.0, min(raw_shift, unjustified_excess))

        def _mk(decision: str, reason: str) -> RevisionDecision:
            return self._record(
                RevisionDecision(
                    tick=int(tick),
                    decision=decision,
                    reason=reason,
                    source_sha256=src_sha,
                    candidate_sha256=cand_sha,
                    val_n=len(val_episodes),
                    val_nll_before=round(float(val_b["mean_nll"]), 5),
                    val_nll_after=round(float(val_a["mean_nll"]), 5),
                    val_eps_before=round(float(val_b["mean_eps_self"]), 5),
                    val_eps_after=round(float(val_a["mean_eps_self"]), 5),
                    val_brier_before=round(float(val_b["mean_policy_brier"]), 5),
                    val_brier_after=round(float(val_a["mean_policy_brier"]), 5),
                    other_regime_nll_delta=round(float(worst_other_delta), 5),
                    conservative_shift=round(float(cons_shift), 5),
                    evidence_strength=round(ev, 5),
                    calibrator_trusted=bool(calibrator_trusted),
                    drift_state=str(drift_state),
                )
            )

        # Criterio 4a: límite de frecuencia entre revisiones
        if not force_sleep_eval and (int(tick) - self.last_accepted_tick) < self.min_steps_between_revisions:
            return _mk("defer", "cooldown_active")

        # Criterio 4b: evidencia y tamaño de muestra suficientes
        if len(val_episodes) < self.min_val_episodes:
            return _mk("defer", f"insufficient_validation_episodes({len(val_episodes)}<{self.min_val_episodes})")
        if not force_sleep_eval and ev < self.min_evidence_strength:
            return _mk("defer", f"insufficient_evidence({ev:.3f}<{self.min_evidence_strength:.3f})")

        # Criterio 1: mejora real en conjunto de validación retenido sin empeorar Brier/NLL
        nll_gain = float(val_b["mean_nll"]) - float(val_a["mean_nll"])
        eps_gain = float(val_b["mean_eps_self"]) - float(val_a["mean_eps_self"])
        brier_delta = float(val_a["mean_policy_brier"]) - float(val_b["mean_policy_brier"])
        improved = (nll_gain >= self.min_nll_gain) or (eps_gain >= self.min_eps_gain)
        if not improved or nll_gain < -1e-4 or brier_delta > 0.025:
            return _mk(
                "reject",
                f"no_heldout_gain(nll_gain={nll_gain:.4f},eps_gain={eps_gain:.4f},brier_delta={brier_delta:.4f})",
            )

        # Criterio 2: no degradar regímenes históricos no objetivo
        if worst_other_delta > self.max_other_regime_degradation:
            return _mk(
                "reject",
                f"other_regime_degradation({worst_other_delta:.4f}>{self.max_other_regime_degradation:.4f})",
            )

        # Criterio 3: no aumentar rigidez conservadora injustificada
        if cons_shift > self.max_conservative_shift:
            return _mk(
                "reject",
                f"unjustified_conservative_shift({cons_shift:.4f}>{self.max_conservative_shift:.4f})",
            )

        return _mk(
            "accept",
            f"heldout_verified(nll_gain={nll_gain:.4f},eps_gain={eps_gain:.4f},other_delta={worst_other_delta:.4f})",
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "total_decisions": sum(self.counts.values()),
            "last_accepted_tick": int(self.last_accepted_tick),
            "recent_decisions": [d.to_dict() for d in self.history[-10:]],
        }

    def save_state_dict(self) -> Dict[str, Any]:
        return {
            "min_val_episodes": self.min_val_episodes,
            "min_evidence_strength": self.min_evidence_strength,
            "min_nll_gain": self.min_nll_gain,
            "min_eps_gain": self.min_eps_gain,
            "max_other_regime_degradation": self.max_other_regime_degradation,
            "max_conservative_shift": self.max_conservative_shift,
            "min_steps_between_revisions": self.min_steps_between_revisions,
            "max_history": self.max_history,
            "last_accepted_tick": self.last_accepted_tick,
            "counts": dict(self.counts),
            "history": [d.to_dict() for d in self.history],
        }

    @classmethod
    def load_state_dict(cls, data: Dict[str, Any]) -> "EgoRevisionGate":
        gate = cls(
            min_val_episodes=int(data.get("min_val_episodes", 4)),
            min_evidence_strength=float(data.get("min_evidence_strength", 0.42)),
            min_nll_gain=float(data.get("min_nll_gain", 0.01)),
            min_eps_gain=float(data.get("min_eps_gain", 0.004)),
            max_other_regime_degradation=float(data.get("max_other_regime_degradation", 0.14)),
            max_conservative_shift=float(data.get("max_conservative_shift", 0.12)),
            min_steps_between_revisions=int(data.get("min_steps_between_revisions", 6)),
            max_history=int(data.get("max_history", 512)),
        )
        gate.last_accepted_tick = int(data.get("last_accepted_tick", -10_000))
        raw_c = data.get("counts", {})
        gate.counts = {k: int(raw_c.get(k, 0)) for k in ("accept", "reject", "defer")}
        gate.history = [RevisionDecision.from_dict(d) for d in data.get("history", [])]
        return gate
