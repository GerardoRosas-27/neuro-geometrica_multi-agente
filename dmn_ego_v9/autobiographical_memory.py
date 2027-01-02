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

        # Extensiones V9.1 (§2.1 D y §3.3): memoria falsable y trazabilidad versionada
        self.refuted_predictions: List[Dict[str, Any]] = []
        self.revision_history: List[Dict[str, Any]] = []
        self.model_snapshots: List[Dict[str, Any]] = []
        self.unresolved_contradictions: List[EpisodeRecord] = []
        self.heldout_eval_episodes: List[EpisodeRecord] = []
        self.narrative_records: List[Dict[str, Any]] = []
        self.replay_v9_1_history: List[Dict[str, Any]] = []
        self._max_refuted = 256
        self._max_revisions = 256
        self._max_snapshots = 32
        self._max_unresolved = 128
        self._max_heldout = 96

    def record_episode(self, ep: EpisodeRecord, *, is_heldout: bool = False) -> None:
        if is_heldout:
            self.heldout_eval_episodes.append(ep)
            if len(self.heldout_eval_episodes) > self._max_heldout:
                self.heldout_eval_episodes = self.heldout_eval_episodes[-self._max_heldout:]
            self.total_recorded += 1
            return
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

    def record_refuted_prediction(self, record: Dict[str, Any]) -> None:
        self.refuted_predictions.append(dict(record))
        if len(self.refuted_predictions) > self._max_refuted:
            self.refuted_predictions = self.refuted_predictions[-self._max_refuted:]

    def record_revision_decision(self, decision: Dict[str, Any]) -> None:
        self.revision_history.append(dict(decision))
        if len(self.revision_history) > self._max_revisions:
            self.revision_history = self.revision_history[-self._max_revisions:]

    def save_model_snapshot(self, self_model: SelfModelState, reason: str = "checkpoint") -> str:
        sha = self_model.sha256()[:16]
        self.model_snapshots.append(
            {
                "version_step": int(self_model.version_step),
                "sha256": sha,
                "reason": str(reason),
                "state": self_model.to_dict(),
            }
        )
        if len(self.model_snapshots) > self._max_snapshots:
            self.model_snapshots = self.model_snapshots[-self._max_snapshots:]
        return sha

    def restore_model_version(self, sha_prefix_or_step: str | int) -> Optional[SelfModelState]:
        key_str = str(sha_prefix_or_step)
        for snap in reversed(self.model_snapshots):
            if str(snap.get("sha256", "")).startswith(key_str) or str(snap.get("version_step", "")) == key_str:
                return SelfModelState.from_dict(snap["state"])
        return None

    def record_narrative(self, narrative: Dict[str, Any]) -> None:
        """Almacena narraciones LLM estrictamente separadas de los episodios observados."""
        self.narrative_records.append(dict(narrative))
        if len(self.narrative_records) > self._max_revisions:
            self.narrative_records = self.narrative_records[-self._max_revisions:]

    def retrieve_episodes(
        self,
        *,
        regime_idx: Optional[int] = None,
        phase_label: Optional[str] = None,
        limit: int = 8,
    ) -> List[EpisodeRecord]:
        """Recupera episodios concretos de anclas + buffer reciente sin narraciones."""
        pool = list(self.anchor_episodes) + list(self.recent_buffer)
        filtered = [
            ep for ep in pool
            if (regime_idx is None or int(ep.regime_idx) == int(regime_idx))
            and (phase_label is None or str(ep.phase_label) == str(phase_label))
        ]
        return filtered[-max(1, int(limit)):]

    def evaluate_heldout_retention(
        self,
        self_model: SelfModelState,
        episodes: Optional[List[EpisodeRecord]] = None,
    ) -> Dict[str, Any]:
        """Evalúa retención y calibración sobre episodios retenidos o anclas."""
        pool = (
            list(episodes)
            if episodes is not None
            else (list(self.heldout_eval_episodes) if self.heldout_eval_episodes else list(self.anchor_episodes))
        )
        if not pool:
            return {"n": 0, "action_accuracy": 0.0, "mean_eps_self": 0.0, "action_log_loss": 0.0, "contradictions": 0}
        hits: List[float] = []
        epss: List[float] = []
        nlls: List[float] = []
        n_bad = 0
        for ep in pool:
            pred = _predict_from_features(self_model, ep)
            e = compute_self_prediction_error(
                pred, ep.actual_action, ep.actual_confidence, actual_policy_probs=ep.actual_policy_probs
            )
            hits.append(float(e["action_hit"]))
            epss.append(float(e["eps_self"]))
            nlls.append(float(e["action_nll"]))
            if e["eps_self"] > self.contradiction_threshold:
                n_bad += 1
        return {
            "n": len(pool),
            "action_accuracy": round(float(np.mean(hits)), 5),
            "mean_eps_self": round(float(np.mean(epss)), 5),
            "action_log_loss": round(float(np.mean(nlls)), 5),
            "contradictions": int(n_bad),
        }

    def consolidate_idle_cycle_v9_1(
        self,
        self_model: SelfModelState,
        *,
        heldout_ratio: float = 0.30,
        n_replay_steps: int = 16,
        ewc_lambda: float = 0.18,
        max_other_regime_degradation: float = 0.14,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """Consolidación en reposo V9.1 (§3.3) con split train/held-out estricto.

        NO aprueba un replay solo porque disminuyan las contradicciones: exige que
        el error en episodios retenidos (`replay_val`) no empeore. Conserva las
        contradicciones no resueltas en `self.unresolved_contradictions`.
        """
        local_rng = rng if rng is not None else np.random.default_rng(2000 + len(self.summaries))
        recent = list(self.recent_buffer)
        cycle_id = len(self.summaries) + 1
        if not recent:
            empty_dict = AutobiographicalSummary(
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
            ).to_dict()
            empty_dict.update(
                {
                    "replay_accepted": False,
                    "replay_train_n": 0,
                    "replay_val_n": 0,
                    "replay_train_err_before": 0.0,
                    "replay_train_err_after": 0.0,
                    "replay_val_err_before": 0.0,
                    "replay_val_err_after": 0.0,
                    "contradictions_new": 0,
                    "contradiction_drop_error_rise": False,
                    "per_regime_err_delta": {},
                    "unresolved_total": len(self.unresolved_contradictions),
                }
            )
            self.replay_v9_1_history.append(empty_dict)
            return empty_dict

        # Split determinista replay_train / replay_val (nunca se entrena con replay_val)
        n_val = max(2, int(round(len(recent) * max(0.15, min(0.50, heldout_ratio))))) if len(recent) >= 6 else 0
        replay_train: List[EpisodeRecord] = []
        replay_val: List[EpisodeRecord] = []
        if n_val > 0:
            step = max(2, int(round(len(recent) / n_val)))
            for idx, ep in enumerate(recent):
                if len(replay_val) < n_val and (idx % step == step - 1):
                    replay_val.append(ep)
                else:
                    replay_train.append(ep)
        else:
            replay_train = list(recent)
            replay_val = list(self.anchor_episodes)[:6]

        n_before, err_before, bad_before = self.detect_historical_contradictions(self_model, recent)
        bad_before_set = set(bad_before)
        _, train_err_before, train_bad = self.detect_historical_contradictions(self_model, replay_train)
        _, val_err_before, _ = self.detect_historical_contradictions(self_model, replay_val)
        self.total_contradictions_detected += n_before

        # Error por régimen antes
        reg_before: Dict[int, float] = {}
        for r_idx in range(N_REGIMES):
            sub = [ep for ep in recent if int(ep.regime_idx) == r_idx]
            if sub:
                _, r_err, _ = self.detect_historical_contradictions(self_model, sub)
                reg_before[r_idx] = r_err

        # Perfil resumen antes de vaciar
        prof = np.full((N_REGIMES, N_ACTIONS), 1e-6, dtype=np.float64)
        act_counts: Counter[int] = Counter()
        for ep in recent:
            prof[int(ep.regime_idx) % N_REGIMES, int(ep.actual_action) % N_ACTIONS] += 1.0
            act_counts[int(ep.actual_action) % N_ACTIONS] += 1
        prof = prof / np.sum(prof, axis=1, keepdims=True)
        dom_act = ACTION_NAMES[act_counts.most_common(1)[0][0]]

        # Entrenar candidato SOLO en replay_train + anclas históricas
        train_bad_eps = [replay_train[i] for i in train_bad]
        anchors = list(self.anchor_episodes)
        candidate = self_model.clone()
        best_model = self_model.clone()
        best_val_err = val_err_before
        n_steps = max(4, int(n_replay_steps))

        for s in range(n_steps):
            u = float(local_rng.random())
            if anchors and u < 0.25:
                ep = anchors[int(local_rng.integers(0, len(anchors)))]
                lr_s = 0.22
            elif train_bad_eps and u < 0.58:
                ep = train_bad_eps[int(local_rng.integers(0, len(train_bad_eps)))]
                lr_s = 0.38
            else:
                ep = replay_train[int(local_rng.integers(0, len(replay_train)))]
                lr_s = 0.34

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
                if replay_val:
                    _, v_err_cur, _ = self.detect_historical_contradictions(candidate, replay_val)
                else:
                    _, v_err_cur, _ = self.detect_historical_contradictions(candidate, replay_train)
                if v_err_cur < best_val_err:
                    best_val_err = v_err_cur
                    best_model = candidate.clone()

        # Verificar no degradación severa por régimen y gate estricto sobre replay_val
        per_reg_delta: Dict[str, float] = {}
        worst_reg_deg = 0.0
        for r_idx, b_err in reg_before.items():
            sub = [ep for ep in recent if int(ep.regime_idx) == r_idx]
            _, a_err, _ = self.detect_historical_contradictions(best_model, sub)
            d = float(a_err - b_err)
            per_reg_delta[str(r_idx)] = round(d, 5)
            worst_reg_deg = max(worst_reg_deg, d)

        replay_accepted = bool(
            (best_val_err <= val_err_before - 1e-4)
            and (worst_reg_deg <= max_other_regime_degradation)
        )
        if replay_accepted:
            self.save_model_snapshot(self_model, reason=f"pre_sleep_replay_{cycle_id}")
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
        _, train_err_after, _ = self.detect_historical_contradictions(self_model, replay_train)
        _, val_err_after, _ = self.detect_historical_contradictions(self_model, replay_val)
        new_contradictions = len(bad_after_set - bad_before_set)
        resolved_count = len(bad_before_set - bad_after_set)
        self.total_contradictions_resolved += resolved_count
        res_rate = float(resolved_count / len(bad_before_set)) if bad_before_set else 1.0

        # Conservar contradicciones NO resueltas (nunca borrarlas para inflar coherencia)
        for i in bad_after:
            ep_u = recent[i]
            ep_u.contradiction_flag = True
            ep_u.resolved = False
            self.unresolved_contradictions.append(ep_u)
        if len(self.unresolved_contradictions) > self._max_unresolved:
            self.unresolved_contradictions = self.unresolved_contradictions[-self._max_unresolved:]

        # Actualizar ancla consolidada de identidad (suave)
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
        # Guardar copia del split retenido en la bóveda de evaluación sin usarla para gradiente
        for ep_v in replay_val:
            self.heldout_eval_episodes.append(ep_v)
        if len(self.heldout_eval_episodes) > self._max_heldout:
            self.heldout_eval_episodes = self.heldout_eval_episodes[-self._max_heldout:]
        self.recent_buffer.clear()

        drop_but_err_rise = bool((n_after < n_before) and (val_err_after > val_err_before + 1e-4))
        out = summary.to_dict()
        out.update(
            {
                "replay_accepted": replay_accepted,
                "replay_train_n": len(replay_train),
                "replay_val_n": len(replay_val),
                "replay_train_err_before": round(float(train_err_before), 6),
                "replay_train_err_after": round(float(train_err_after), 6),
                "replay_val_err_before": round(float(val_err_before), 6),
                "replay_val_err_after": round(float(val_err_after), 6),
                "contradictions_new": int(new_contradictions),
                "contradiction_drop_error_rise": drop_but_err_rise,
                "per_regime_err_delta": per_reg_delta,
                "unresolved_total": len(self.unresolved_contradictions),
            }
        )
        self.replay_v9_1_history.append(out)
        if len(self.replay_v9_1_history) > self._max_revisions:
            self.replay_v9_1_history = self.replay_v9_1_history[-self._max_revisions:]
        return out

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
            "refuted_count": len(self.refuted_predictions),
            "revision_count": len(self.revision_history),
            "model_snapshots_count": len(self.model_snapshots),
            "unresolved_contradictions_count": len(self.unresolved_contradictions),
            "heldout_eval_count": len(self.heldout_eval_episodes),
            "narrative_count": len(self.narrative_records),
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
            # Extensiones V9.1
            "refuted_predictions": list(self.refuted_predictions[-128:]),
            "revision_history": list(self.revision_history[-128:]),
            "model_snapshots": list(self.model_snapshots[-16:]),
            "unresolved_contradictions": [ep.to_dict() for ep in self.unresolved_contradictions[-128:]],
            "heldout_eval_episodes": [ep.to_dict() for ep in self.heldout_eval_episodes[-96:]],
            "narrative_records": list(self.narrative_records[-128:]),
            "replay_v9_1_history": list(self.replay_v9_1_history[-128:]),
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
        # Extensiones V9.1 (retrocompatibles con checkpoints V9)
        mem.refuted_predictions = list(data.get("refuted_predictions", []))
        mem.revision_history = list(data.get("revision_history", []))
        mem.model_snapshots = list(data.get("model_snapshots", []))
        mem.unresolved_contradictions = [
            EpisodeRecord.from_dict(raw_ep) for raw_ep in data.get("unresolved_contradictions", [])
        ]
        mem.heldout_eval_episodes = [
            EpisodeRecord.from_dict(raw_ep) for raw_ep in data.get("heldout_eval_episodes", [])
        ]
        mem.narrative_records = list(data.get("narrative_records", []))
        mem.replay_v9_1_history = list(data.get("replay_v9_1_history", []))
        return mem
