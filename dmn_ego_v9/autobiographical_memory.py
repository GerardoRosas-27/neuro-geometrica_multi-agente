"""Memoria autobiográfica y ciclo de consolidación en reposo (*idle replay*).

Implementa el almacenamiento episódico de la DMN (Fase 1):
  - Buffer reciente acotado + reserva estratificada por régimen de episodios ancla
    históricos (para evitar olvido de la identidad previa).
  - Detección de contradicciones históricas entre lo que `SelfModelState` predice
    hoy sobre un episodio pasado y lo que realmente ejecutó.
  - Rutina `consolidate_idle_cycle()` que mezcla replay priorizado de episodios
    contradictorios (65%) con anclas históricas (35%), reduce disonancia y comprime
    un `AutobiographicalSummary` persistente actualizando `identity_baseline_traits`
    de forma suave con regularización EWC.

Nota epistemológica:
    La coherencia autobiográfica aquí medida evalúa estabilidad funcional de un
    auto-modelo comprimido, no memoria fenomenológica subjetiva.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from .interfaces import (
    ACTION_NAMES,
    N_ACTIONS,
    N_REGIMES,
    AutobiographicalSummary,
    EpisodeRecord,
    SelfPrediction,
)
from .self_model import (
    SelfModelState,
    _normalize_probs,
    _sigmoid,
    _softmax,
    compute_self_prediction_error,
    cosine_similarity,
    update_self_model,
)


def _predict_from_features(self_model: SelfModelState, ep: EpisodeRecord) -> SelfPrediction:
    feats = np.asarray(ep.features, dtype=np.float64)
    r_idx = int(max(0, min(N_REGIMES - 1, ep.regime_idx)))
    obs_n = float(self_model.regime_obs_counts[r_idx])
    prior_w = 0.65 + 0.55 * (obs_n / (obs_n + 6.0))
    prior_probs = _normalize_probs(self_model.action_prior_by_regime[r_idx], N_ACTIONS)
    trait_bias = np.array(
        [
            0.12 * (self_model.trait_vector[3] - 0.5),
            0.14 * (self_model.trait_vector[1] - 0.5),
            0.16 * (self_model.trait_vector[0] - 0.5),
            0.14 * (self_model.trait_vector[2] - 0.5),
        ],
        dtype=np.float64,
    )
    lin_logits = self_model.action_weights @ feats
    logits = lin_logits + prior_w * np.log(np.clip(prior_probs, 1e-6, 1.0)) + trait_bias
    pred_temp = max(0.45, min(1.35, 0.72 + 0.45 * self_model.self_uncertainty))
    probs = _softmax(logits, temp=pred_temp)
    pred_action = int(np.argmax(probs))
    pred_conf = _sigmoid(float(np.dot(self_model.conf_weights, feats)))
    pred_rew = _sigmoid(float(np.dot(self_model.reward_weights[pred_action], feats)))
    return SelfPrediction(
        predicted_action=pred_action,
        action_probs=[float(x) for x in probs],
        predicted_confidence=float(max(0.01, min(0.99, pred_conf))),
        predicted_reward=float(max(0.01, min(0.99, pred_rew))),
        regime_idx=r_idx,
        self_uncertainty=float(self_model.self_uncertainty),
        features=[float(x) for x in feats],
    )


class AutobiographicalMemory:
    """Almacén episódico + resúmenes autobiográficos + replay SWR en reposo."""

    def __init__(
        self,
        max_recent: int = 64,
        max_anchor_episodes: int = 32,
        contradiction_threshold: float = 0.38,
    ) -> None:
        self.max_recent = max(4, int(max_recent))
        self.max_anchor_episodes = max(4, int(max_anchor_episodes))
        self.contradiction_threshold = float(contradiction_threshold)
        self.recent_buffer: Deque[EpisodeRecord] = deque(maxlen=self.max_recent)
        self.anchor_episodes: List[EpisodeRecord] = []
        self.summaries: List[AutobiographicalSummary] = []
        self.total_recorded: int = 0
        self.total_contradictions_detected: int = 0
        self.total_contradictions_resolved: int = 0
        self._per_regime_anchor_cap = max(2, self.max_anchor_episodes // N_REGIMES)

    def record_episode(self, ep: EpisodeRecord) -> None:
        self.recent_buffer.append(ep)
        self.total_recorded += 1

        # Reserva estratificada de anclas históricas (priorizando alta recompensa o baja disonancia)
        same_reg = [a for a in self.anchor_episodes if a.regime_idx == ep.regime_idx]
        if len(same_reg) < self._per_regime_anchor_cap:
            self.anchor_episodes.append(ep)
        elif ep.observed_reward >= 0.70 and ep.eps_self <= 0.45:
            # Reemplaza el ancla más antigua del mismo régimen para mantener vigencia sin olvidar otros
            idx_old = next(i for i, a in enumerate(self.anchor_episodes) if a.regime_idx == ep.regime_idx)
            self.anchor_episodes[idx_old] = ep

    def detect_historical_contradictions(
        self,
        self_model: SelfModelState,
        episodes: Optional[List[EpisodeRecord]] = None,
    ) -> Tuple[int, float, List[int]]:
        """Evalúa consistencia retrospectiva entre episodios y M_self actual."""
        pool = list(self.recent_buffer) if episodes is None else list(episodes)
        if not pool:
            return 0, 0.0, []
        errs: List[float] = []
        bad_indices: List[int] = []
        for idx, ep in enumerate(pool):
            pred_now = _predict_from_features(self_model, ep)
            e = compute_self_prediction_error(
                pred_now,
                ep.actual_action,
                ep.actual_confidence,
                actual_policy_probs=ep.actual_policy_probs,
            )
            eps_now = e["eps_self"]
            errs.append(eps_now)
            p_act = pred_now.action_probs[int(max(0, min(N_ACTIONS - 1, ep.actual_action)))]
            is_contradiction = (
                (ep.actual_action != pred_now.predicted_action and p_act < 0.35)
                or (eps_now > self.contradiction_threshold)
                or (e["conf_err"] > 0.32)
            )
            if is_contradiction:
                bad_indices.append(idx)
        return len(bad_indices), float(np.mean(errs)), bad_indices

    def consolidate_idle_cycle(
        self,
        self_model: SelfModelState,
        n_replay_steps: int = 16,
        ewc_lambda: float = 0.18,
        rng: Optional[np.random.Generator] = None,
    ) -> AutobiographicalSummary:
        """Ejecuta un ciclo de *idle replay* SWR, resuelve disonancias y comprime memoria."""
        local_rng = rng if rng is not None else np.random.default_rng(1000 + len(self.summaries))
        recent = list(self.recent_buffer)
        cycle_id = len(self.summaries) + 1

        if not recent:
            empty = AutobiographicalSummary(
                cycle_id=cycle_id,
                tick_start=0,
                tick_end=0,
                n_episodes=0,
                mean_eps_self=float(self_model.eps_self_ema),
                mean_reward=0.0,
                dominant_action=ACTION_NAMES[0],
                regime_action_profile=[[0.25] * N_ACTIONS for _ in range(N_REGIMES)],
                trait_snapshot=[float(x) for x in self_model.trait_vector],
                contradictions_before=0,
                contradictions_after=0,
                dissonance_resolution_rate=1.0,
                replay_err_before=0.0,
                replay_err_after=0.0,
            )
            self.summaries.append(empty)
            return empty

        n_before, err_before, bad_before = self.detect_historical_contradictions(self_model, recent)
        bad_set = set(bad_before)
        for i, ep in enumerate(recent):
            ep.contradiction_flag = i in bad_set
        self.total_contradictions_detected += n_before

        # Construir perfil régimen→acción y estadísticas del bloque antes de vaciar
        prof = np.full((N_REGIMES, N_ACTIONS), 1e-6, dtype=np.float64)
        act_counts: Counter[int] = Counter()
        for ep in recent:
            prof[int(ep.regime_idx) % N_REGIMES, int(ep.actual_action) % N_ACTIONS] += 1.0
            act_counts[int(ep.actual_action) % N_ACTIONS] += 1
        prof = prof / np.sum(prof, axis=1, keepdims=True)
        dom_act = ACTION_NAMES[act_counts.most_common(1)[0][0]]

        # Replay balanceado SWR sobre candidato clonado (evita sobreajuste a un único outlier):
        # mezcla equilibrada de episodios recientes (prioridad moderada a contradicciones) y
        # anclas históricas; solo consolida si mejora el error de replay y no dispara contradicciones.
        recent_bad = [recent[i] for i in bad_before]
        anchors = list(self.anchor_episodes)
        n_steps = max(4, int(n_replay_steps))
        candidate = self_model.clone()
        best_model = self_model.clone()
        best_n = n_before
        best_err = err_before

        for s in range(n_steps):
            u = float(local_rng.random())
            if anchors and u < 0.22:
                ep = anchors[int(local_rng.integers(0, len(anchors)))]
                lr_s = 0.22
            elif recent_bad and len(recent_bad) >= 2 and u < 0.55:
                ep = recent_bad[int(local_rng.integers(0, len(recent_bad)))]
                lr_s = 0.42
            else:
                ep = recent[int(local_rng.integers(0, len(recent)))]
                lr_s = 0.36

            pred_r = _predict_from_features(candidate, ep)
            update_self_model(
                candidate,
                pred_r,
                ep.actual_action,
                ep.actual_confidence,
                ep.observed_reward,
                actual_policy_probs=ep.actual_policy_probs,
                social_error=0.0,
                ewc_lambda=ewc_lambda,
                lr_scale=lr_s * (0.95 ** s),
            )
            if (s + 1) % 4 == 0 or s == n_steps - 1:
                n_cur, err_cur, _ = self.detect_historical_contradictions(candidate, recent)
                if (n_cur < best_n) or (n_cur == best_n and err_cur < best_err):
                    best_n = n_cur
                    best_err = err_cur
                    best_model = candidate.clone()

        if (best_n < n_before) or (best_n == n_before and best_err <= err_before):
            self_model.action_weights = best_model.action_weights
            self_model.conf_weights = best_model.conf_weights
            self_model.reward_weights = best_model.reward_weights
            self_model.action_prior_by_regime = best_model.action_prior_by_regime
            self_model.regime_obs_counts = best_model.regime_obs_counts
            self_model.trait_vector = best_model.trait_vector
            self_model.narrative_anchors = best_model.narrative_anchors
            self_model.self_uncertainty = best_model.self_uncertainty

        n_after, err_after, bad_after = self.detect_historical_contradictions(self_model, recent)
        bad_after_set = set(bad_after)
        for i in bad_before:
            if i not in bad_after_set:
                recent[i].resolved = True
        resolved_count = max(0, n_before - n_after)
        self.total_contradictions_resolved += resolved_count
        res_rate = float(resolved_count / n_before) if n_before > 0 else 1.0

        # Actualizar ancla consolidada de identidad (EWC suave sin olvido catastrófico)
        if self_model.identity_baseline_traits is None:
            self_model.identity_baseline_traits = self_model.trait_vector.copy()
        else:
            self_model.identity_baseline_traits = (
                0.80 * self_model.identity_baseline_traits + 0.20 * self_model.trait_vector
            )

        summary = AutobiographicalSummary(
            cycle_id=cycle_id,
            tick_start=int(recent[0].tick),
            tick_end=int(recent[-1].tick),
            n_episodes=len(recent),
            mean_eps_self=round(float(np.mean([ep.eps_self for ep in recent])), 6),
            mean_reward=round(float(np.mean([ep.observed_reward for ep in recent])), 6),
            dominant_action=dom_act,
            regime_action_profile=[[round(float(v), 6) for v in row] for row in prof],
            trait_snapshot=[round(float(x), 6) for x in self_model.trait_vector],
            contradictions_before=int(n_before),
            contradictions_after=int(n_after),
            dissonance_resolution_rate=round(res_rate, 6),
            replay_err_before=round(float(err_before), 6),
            replay_err_after=round(float(err_after), 6),
        )
        self.summaries.append(summary)
        self.recent_buffer.clear()
        return summary

    def autobiographical_coherence_score(self, self_model: SelfModelState) -> float:
        """Consistencia coseno del vector de rasgos actual frente a los resúmenes históricos."""
        if not self.summaries:
            return 1.0
        hist_traits = [s.trait_snapshot for s in self.summaries if len(s.trait_snapshot) == len(self_model.trait_vector)]
        if not hist_traits:
            return 1.0
        mean_hist = np.mean(np.asarray(hist_traits, dtype=np.float64), axis=0)
        sim = cosine_similarity(self_model.trait_vector, mean_hist)
        # Normaliza [-1, 1] -> [0, 1] preservando alta sensibilidad en rasgos positivos
        return float(max(0.0, min(1.0, sim if sim >= 0.0 else 0.0)))

    def identity_retention_score(self, self_model: SelfModelState) -> float:
        """Retención de identidad respecto al primer resumen consolidado o ancla EWC."""
        if self.summaries and len(self.summaries[0].trait_snapshot) == len(self_model.trait_vector):
            ref = self.summaries[0].trait_snapshot
        elif self_model.identity_baseline_traits is not None:
            ref = self_model.identity_baseline_traits
        else:
            return 1.0
        sim = cosine_similarity(self_model.trait_vector, ref)
        if not math.isfinite(sim):
            return 0.0
        return float(max(0.0, min(1.0, sim)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_recent": self.max_recent,
            "max_anchor_episodes": self.max_anchor_episodes,
            "contradiction_threshold": self.contradiction_threshold,
            "total_recorded": self.total_recorded,
            "total_contradictions_detected": self.total_contradictions_detected,
            "total_contradictions_resolved": self.total_contradictions_resolved,
            "summaries": [s.to_dict() for s in self.summaries],
            "recent_count": len(self.recent_buffer),
            "anchor_count": len(self.anchor_episodes),
        }

    def save_state_dict(self) -> Dict[str, Any]:
        """Serialización completa del estado episódico para reanudación exacta."""
        return {
            "max_recent": int(self.max_recent),
            "max_anchor_episodes": int(self.max_anchor_episodes),
            "contradiction_threshold": float(self.contradiction_threshold),
            "total_recorded": int(self.total_recorded),
            "total_contradictions_detected": int(self.total_contradictions_detected),
            "total_contradictions_resolved": int(self.total_contradictions_resolved),
            "recent_buffer": [ep.to_dict() for ep in self.recent_buffer],
            "anchor_episodes": [ep.to_dict() for ep in self.anchor_episodes],
            "summaries": [s.to_dict() for s in self.summaries],
        }

    @classmethod
    def load_state_dict(cls, data: Dict[str, Any]) -> "AutobiographicalMemory":
        """Restaura el estado episódico completo desde `save_state_dict()`."""
        mem = cls(
            max_recent=int(data.get("max_recent", 64)),
            max_anchor_episodes=int(data.get("max_anchor_episodes", 32)),
            contradiction_threshold=float(data.get("contradiction_threshold", 0.38)),
        )
        mem.total_recorded = int(data.get("total_recorded", 0))
        mem.total_contradictions_detected = int(data.get("total_contradictions_detected", 0))
        mem.total_contradictions_resolved = int(data.get("total_contradictions_resolved", 0))
        for raw_ep in data.get("recent_buffer", []):
            mem.recent_buffer.append(EpisodeRecord.from_dict(raw_ep))
        mem.anchor_episodes = [EpisodeRecord.from_dict(raw_ep) for raw_ep in data.get("anchor_episodes", [])]
        mem.summaries = [AutobiographicalSummary.from_dict(raw_s) for raw_s in data.get("summaries", [])]
        return mem
