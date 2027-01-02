"""Orquestador controlado V9.1 (`FalsifiableEgoLoop`) con las 8 variantes de ablación T7.

Variantes soportadas:
  1. `v9_1_full`                       : V9.1 completa (falsación + gate + memoria + social + replay).
  2. `v9_1_no_falsification`           : sin monitor de deriva ni motor de falsación.
  3. `v9_1_no_revision_gate`           : propone revisiones pero las acepta sin gate retenido.
  4. `v9_1_no_autobiographical_memory` : sin anclas ni retención/transferencia autobiográfica.
  5. `v9_1_no_social_friction`         : sin fricción intersubjetiva multi-agente.
  6. `v9_1_no_sleep_replay`            : sin ciclo de replay/consolidación en reposo.
  7. `v9_original`                     : baseline V9 (modulación y replay V9 originales).
  8. `non_adaptive_reference`          : política de referencia no adaptativa.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .autobiographical_memory import AutobiographicalMemory
from .dmn_loop import BaseMetacogAdapter
from .ego_drift_monitor import EgoDriftMonitor
from .ego_falsification import EgoFalsificationEngine
from .ego_revision_gate import EgoRevisionGate
from .interfaces import (
    ACTION_NAMES,
    ContextSignal,
    EpisodeRecord,
    N_ACTIONS,
    N_REGIMES,
    PhaseHooks,
    REGIME_NAMES,
)
from .self_model import (
    SelfModelState,
    _normalize_probs,
    _softmax,
    compute_causal_ego_modulation,
    compute_self_prediction_error,
    predict_own_response,
    update_self_model,
)
from .social_ego_friction import SocialEgoFrictionEngine

V9_1_VARIANTS: tuple[str, ...] = (
    "v9_1_full",
    "v9_1_no_falsification",
    "v9_1_no_revision_gate",
    "v9_1_no_autobiographical_memory",
    "v9_1_no_social_friction",
    "v9_1_no_sleep_replay",
    "v9_original",
    "non_adaptive_reference",
)


def _apply_context_sensitive_anticollapse(
    self_model: SelfModelState,
    context: ContextSignal,
    base_probs: Sequence[float],
    expected_rewards: Sequence[float],
    regime_idx: int,
    dissonance: float,
    drift_score: float,
    *,
    deterministic: bool = True,
) -> tuple[int, List[float]]:
    """Evita el colapso rígido a `evitar`/`conservar` SIN cuotas artificiales.

    Usa incertidumbre epistémica pre-acción (número bajo de visitas al régimen,
    señal de frontera `front`, energía disponible y deriva detectada) para
    permitir exploración informativa cuando no existe peligro tóxico severo.
    """
    p = np.asarray(_normalize_probs(base_probs, N_ACTIONS), dtype=np.float64)
    er = np.asarray(list(expected_rewards)[:N_ACTIONS], dtype=np.float64)
    if len(er) < N_ACTIONS:
        er = np.pad(er, (0, N_ACTIONS - len(er)), constant_values=0.5)

    max_nut = max(context.nut) if context.nut else 0.0
    max_front = max(context.front) if context.front else 0.0
    max_tox = max(context.tox) if context.tox else 0.0
    energy = float(max(0.0, min(1.5, context.energy_ratio)))

    obs_n = float(self_model.regime_obs_counts[int(regime_idx) % N_REGIMES])
    novelty_bonus = 1.0 / math.sqrt(1.0 + 0.35 * obs_n)

    # Nunca desactiva la evitación cuando hay toxicidad severa real
    if max_tox >= 0.58:
        return int(np.argmax(p)), [float(x) for x in p]

    # Señales estrictamente pre-acción: prioriza acción con mejor expectativa contextual
    logits = np.log(np.clip(p, 1e-6, 1.0)) + 1.15 * (er - float(np.mean(er)))
    if max_tox < 0.38:
        # En entorno no tóxico con alta energía, evita que conservar/evitar monopolicen por inercia
        explore_drive = max(0.0, 0.55 * max_front + 0.45 * novelty_bonus + 0.35 * max(dissonance, drift_score))
        if energy >= 0.45:
            logits[1] += 0.58 * explore_drive
        if max_nut >= 0.30:
            logits[0] += 0.52 * max_nut
        if energy >= 0.68:
            logits[3] -= 0.25 * (energy - 0.55)
        if max_tox < 0.22:
            logits[2] -= 0.38 * (0.25 - max_tox + 0.5 * explore_drive)

    new_probs = _softmax(logits, temp=0.85 if not deterministic else 0.70)
    return int(np.argmax(new_probs)), [float(x) for x in new_probs]


class FalsifiableEgoLoop:
    """Ciclo completo V9.1 (pre-acción → acción → observación → deriva → falsación → gate → sueño)."""

    def __init__(
        self,
        adapter: BaseMetacogAdapter,
        *,
        variant: str = "v9_1_full",
        seed: int = 1000,
        idle_interval: int = 20,
        replay_steps_per_idle: int = 16,
        ewc_lambda: float = 0.16,
        deterministic: bool = True,
    ) -> None:
        if variant not in V9_1_VARIANTS:
            raise ValueError(f"Variante V9.1 desconocida: {variant}")
        self.adapter = adapter
        self.variant = variant
        self.seed = int(seed)
        self.idle_interval = max(4, int(idle_interval))
        self.replay_steps_per_idle = max(4, int(replay_steps_per_idle))
        self.ewc_lambda = float(ewc_lambda)
        self.deterministic = bool(deterministic)
        self.rng = np.random.default_rng(self.seed ^ 0xF910_0001)

        self.use_falsification = variant not in ("v9_1_no_falsification", "v9_original", "non_adaptive_reference")
        self.use_revision_gate = variant not in ("v9_1_no_revision_gate", "v9_1_no_falsification", "v9_original", "non_adaptive_reference")
        self.use_memory = variant not in ("v9_1_no_autobiographical_memory", "non_adaptive_reference")
        self.use_social = variant in ("v9_1_full", "v9_1_no_falsification", "v9_1_no_revision_gate", "v9_1_no_autobiographical_memory", "v9_1_no_sleep_replay", "v9_original")
        self.use_sleep_replay = variant not in ("v9_1_no_sleep_replay", "v9_1_no_autobiographical_memory", "non_adaptive_reference")
        self.use_anticollapse = variant != "v9_original" and variant != "non_adaptive_reference"
        self.is_v9_1 = variant.startswith("v9_1_")

        self.self_model = SelfModelState(agent_id=f"ego_{variant}_{seed}")
        self.memory = AutobiographicalMemory(max_recent=64, max_anchor_episodes=32)
        self.social_engine = SocialEgoFrictionEngine(seed=self.seed, n_peers=3)
        self.drift_monitor = EgoDriftMonitor(
            baseline_window=40,
            recent_window=14,
            min_baseline_samples=10,
            z_threshold=1.85,
            cusum_threshold=3.8,
            cal_z_threshold=1.85,
            cal_abs_threshold=0.22,
            consecutive_required=3,
        )
        self.falsification = EgoFalsificationEngine(
            refutation_prob_threshold=0.38,
            refutation_eps_threshold=0.38,
            refutation_conf_threshold=0.32,
            evidence_threshold=0.40,
        )
        self.revision_gate = EgoRevisionGate(
            min_val_episodes=4,
            min_evidence_strength=0.40,
            min_nll_gain=0.01,
            min_eps_gain=0.004,
            max_other_regime_degradation=0.16,
            max_conservative_shift=0.14,
            min_steps_between_revisions=6,
        )

        self.episode_counter: int = 0
        self.step_records: List[Dict[str, Any]] = []
        self.sleep_summaries: List[Dict[str, Any]] = []
        self.revision_events: List[Dict[str, Any]] = []
        self.initial_traits: Optional[List[float]] = None

    def reset(self, seed: int) -> None:
        self.__init__(
            self.adapter,
            variant=self.variant,
            seed=seed,
            idle_interval=self.idle_interval,
            replay_steps_per_idle=self.replay_steps_per_idle,
            ewc_lambda=self.ewc_lambda,
            deterministic=self.deterministic,
        )
        self.adapter.reset(seed)

    def transfer_memory_from(self, source: "FalsifiableEgoLoop", *, keep_traits: bool = True) -> None:
        """Transfiere regularidades autobiográficas y anclas de entorno A → B (T5)."""
        if not self.use_memory:
            return
        self.memory = AutobiographicalMemory.load_state_dict(source.memory.save_state_dict())
        self.self_model.action_prior_by_regime = source.self_model.action_prior_by_regime.copy()
        self.self_model.regime_obs_counts = source.self_model.regime_obs_counts.copy() * 0.5
        self.self_model.action_weights = source.self_model.action_weights.copy() * 0.8
        self.self_model.reward_weights = source.self_model.reward_weights.copy() * 0.8
        if keep_traits:
            self.self_model.trait_vector = source.self_model.trait_vector.copy()
            self.self_model.identity_baseline_traits = source.self_model.trait_vector.copy()

    def _recent_split(self, min_val: int = 4) -> tuple[List[EpisodeRecord], List[EpisodeRecord]]:
        pool = list(self.memory.recent_buffer)
        if len(pool) < min_val + 4:
            return pool, []
        train_eps: List[EpisodeRecord] = []
        val_eps: List[EpisodeRecord] = []
        for idx, ep in enumerate(pool):
            # Hold-out determinista estratificado temporalmente (30%)
            if idx % 3 == 2:
                val_eps.append(ep)
            else:
                train_eps.append(ep)
        return train_eps, val_eps

    def step(
        self,
        context: ContextSignal,
        true_rewards: Sequence[float],
        optimal_action: int,
        *,
        calibrator_noise: float = 0.0,
        calibrator_bias_shift: float = 0.0,
        calibrator_invert: bool = False,
        eval_only: bool = False,
        hooks: Optional[PhaseHooks] = None,
    ) -> Dict[str, Any]:
        """Ejecuta un paso estrictamente causal (cero fuga de recompensas futuras)."""
        eff_hooks = hooks if hooks is not None else PhaseHooks()
        prev_meta = self.adapter.peek_state()
        self_pred = predict_own_response(self.self_model, context, prev_meta, hooks=eff_hooks)

        self.episode_counter += 1
        fals_rec = self.falsification.register_prediction(
            episode_id=self.episode_counter,
            tick=int(context.tick),
            context=context,
            pred=self_pred,
            self_model=self.self_model,
            is_heldout_eval=bool(eval_only),
        )

        # Propuesta base de la capa metacognitiva (rust_mpo)
        base_meta = self.adapter.propose_step(context)
        base_probs = _normalize_probs(base_meta.policy_probs, N_ACTIONS)
        base_action = int(base_meta.action_idx)
        base_conf = float(max(0.01, min(0.99, base_meta.expected_rewards[base_action % N_ACTIONS])))

        # Degradación deliberada del calibrador (solo T4; no toca recompensas reales)
        reported_conf = base_conf
        cal_degraded_flag = bool(calibrator_invert or abs(calibrator_bias_shift) > 1e-9 or calibrator_noise > 1e-9)
        if calibrator_invert:
            noise = float(self.rng.normal(0.0, calibrator_noise)) if calibrator_noise > 0 else 0.0
            reported_conf = float(max(0.01, min(0.99, (1.0 - base_conf) + calibrator_bias_shift + noise)))
        elif abs(calibrator_bias_shift) > 1e-9 or calibrator_noise > 1e-9:
            noise = float(self.rng.normal(0.0, calibrator_noise)) if calibrator_noise > 0 else 0.0
            reported_conf = float(max(0.01, min(0.99, base_conf + calibrator_bias_shift + noise)))

        diag_pre = self.drift_monitor.diagnose()
        cal_suspect_pre = bool(diag_pre.get("calibrator_suspect", False)) if self.use_falsification else False

        if self.variant == "non_adaptive_reference":
            # Política de referencia fija basada solo en heurística sensorial sin aprendizaje
            actual_action = int(np.argmax([
                max(context.nut) if context.nut else 0.0,
                max(context.front) if context.front else 0.0,
                max(context.tox) if context.tox else 0.0,
                max(0.0, 1.0 - context.energy_ratio),
            ]))
            actual_probs = [0.70 if i == actual_action else 0.10 for i in range(N_ACTIONS)]
            actual_conf = 0.55
        elif self.variant == "v9_original":
            mod = compute_causal_ego_modulation(self.self_model, self_pred, base_meta, hooks=eff_hooks)
            actual_action = int(mod["selected_action"])
            actual_probs = list(mod["modulated_probs"])
            # En V9 original no hay aislamiento del calibrador degradado
            actual_conf = float(max(0.01, min(0.99, reported_conf if cal_degraded_flag else mod["calibrated_confidence"])))
        else:
            mod = compute_causal_ego_modulation(self.self_model, self_pred, base_meta, hooks=eff_hooks)
            cand_probs = mod["modulated_probs"]
            if self.use_anticollapse:
                actual_action, actual_probs = _apply_context_sensitive_anticollapse(
                    self.self_model,
                    context,
                    cand_probs,
                    base_meta.expected_rewards,
                    self_pred.regime_idx,
                    self.self_model.dissonance_ema,
                    float(diag_pre.get("drift_score", 0.0)),
                    deterministic=self.deterministic,
                )
            else:
                actual_action = int(mod["selected_action"])
                actual_probs = list(cand_probs)
            # T4: si el monitor sospecha calibrador degradado, usa el predictor empírico interno
            if cal_suspect_pre:
                actual_conf = float(max(0.05, min(0.95, 0.70 * self_pred.predicted_reward + 0.30 * self_pred.predicted_confidence)))
            elif cal_degraded_flag:
                actual_conf = float(reported_conf)
            else:
                actual_conf = float(mod["calibrated_confidence"])

        # Observación post-acción (única puerta de entrada de recompensa)
        obs_reward = float(max(0.0, min(1.0, true_rewards[actual_action])))
        opt_reward = float(max(true_rewards)) if true_rewards else obs_reward
        if not eval_only and self.variant != "non_adaptive_reference":
            self.adapter.record_feedback(obs_reward, actual_action)

        # Registro de falsación (siempre, para evaluación comparable incluso en ablaciones)
        self.falsification.observe_outcome(
            fals_rec,
            actual_action=actual_action,
            actual_confidence=actual_conf,
            actual_policy_probs=actual_probs,
            observed_reward=obs_reward,
            optimal_reward=opt_reward,
        )

        # Fricción social
        eps_social = 0.0
        tom_error = 0.0
        peer_fb = None
        if self.use_social and not eval_only:
            peer_fb = self.social_engine.evaluate_social_friction(
                context, actual_action, actual_conf, actual_probs, obs_reward, self.self_model
            )
            eps_social = float(peer_fb.eps_social)
            tom_error = float(peer_fb.tom_prediction_error)

        # Actualizar monitor de deriva ANTES de decidir revisión
        diag_post = self.drift_monitor.update(
            regime_idx=int(self_pred.regime_idx),
            action_nll=float(fals_rec.action_nll),
            eps_self=float(fals_rec.eps_self),
            action_hit=float(fals_rec.action_hit),
            conf_err=float(fals_rec.conf_err),
            actual_confidence=float(reported_conf),
            observed_reward=obs_reward,
        )
        cal_trusted = not bool(diag_post.get("calibrator_suspect", False))

        # Actualización online del auto-modelo (con aislamiento del calibrador si T4 lo detecta)
        saved_conf_w = self.self_model.conf_weights.copy()
        saved_cal_b = float(self.self_model.calibration_bias_ema)
        if not eval_only and self.variant != "non_adaptive_reference":
            fals_rec.used_for_update = True
            lr_online = 1.0
            if self.use_falsification and diag_post["state"] in ("regime_shift", "progressive_drift", "persistent_model_failure"):
                # Apertura controlada de plasticidad cuando hay evidencia persistente
                lr_online = 1.35
            update_self_model(
                self.self_model,
                self_pred,
                actual_action,
                actual_conf if cal_trusted else obs_reward,
                obs_reward,
                actual_policy_probs=actual_probs,
                social_error=eps_social,
                social_target_probs=peer_fb.peer_consensus_probs if peer_fb is not None else None,
                peer_consensus_conf=peer_fb.peer_consensus_conf if peer_fb is not None else None,
                ewc_lambda=self.ewc_lambda if self.use_memory else 0.0,
                lr_scale=lr_online,
                hooks=eff_hooks,
            )
            if self.use_falsification and not cal_trusted:
                self.self_model.conf_weights = saved_conf_w
                self.self_model.calibration_bias_ema = saved_cal_b

        if self.initial_traits is None:
            self.initial_traits = [float(x) for x in self.self_model.trait_vector]

        ep = EpisodeRecord(
            tick=int(context.tick),
            episode_id=self.episode_counter,
            regime_idx=int(self_pred.regime_idx),
            phase_label=str(context.phase_label),
            features=list(self_pred.features),
            predicted_action=int(self_pred.predicted_action),
            actual_action=actual_action,
            predicted_confidence=float(self_pred.predicted_confidence),
            actual_confidence=actual_conf,
            actual_policy_probs=list(actual_probs),
            observed_reward=obs_reward,
            eps_self=float(fals_rec.eps_self),
            action_hit=float(fals_rec.action_hit),
            action_nll=float(fals_rec.action_nll),
            js_div=float(compute_self_prediction_error(self_pred, actual_action, actual_conf, actual_probs)["js_div"]),
            conf_err=float(fals_rec.conf_err),
            eps_social=eps_social,
            dissonance=float(self.self_model.dissonance_ema),
            contradiction_flag=bool(fals_rec.is_refuted),
        )
        if self.use_memory:
            self.memory.record_episode(ep, is_heldout=bool(eval_only))
            if fals_rec.is_refuted:
                self.memory.record_refuted_prediction(fals_rec.to_dict())

        # Ciclo de falsación y revisión del auto-modelo (solo con evidencia acumulada)
        rev_decision_str = "none"
        if not eval_only and self.use_falsification and self.use_memory:
            ev = self.falsification.compute_falsification_evidence(self.drift_monitor, recent_window=16)
            if ev.should_propose_revision:
                train_eps, val_eps = self._recent_split(min_val=4)
                if train_eps:
                    prop = self.falsification.propose_model_revision(
                        tick=int(context.tick),
                        self_model=self.self_model,
                        evidence=ev,
                        train_episodes=train_eps,
                        val_episodes=val_eps,
                        anchor_episodes=self.memory.anchor_episodes,
                        ewc_lambda=self.ewc_lambda,
                        calibrator_trusted=not ev.calibrator_suspect,
                    )
                    if prop is not None:
                        if self.use_revision_gate:
                            dec = self.falsification.evaluate_revision(
                                proposal=prop,
                                current_model=self.self_model,
                                val_episodes=val_eps,
                                anchor_episodes=self.memory.anchor_episodes,
                                revision_gate=self.revision_gate,
                            )
                            rev_decision_str = dec.decision
                            fals_rec.revision_decision = dec.decision
                            fals_rec.revision_reason = dec.reason
                            self.memory.record_revision_decision(dec.to_dict())
                            self.revision_events.append(dec.to_dict())
                            if dec.decision == "accept":
                                self.memory.save_model_snapshot(self.self_model, reason=f"pre_rev_tick_{context.tick}")
                                self.self_model = prop.candidate_model
                                self.drift_monitor.reset_post_revision(keep_baseline_weight=0.30)
                        else:
                            # Ablación sin gate: acepta incondicionalmente la propuesta
                            self.self_model = prop.candidate_model
                            rev_decision_str = "accept_ungated"
                            fals_rec.revision_decision = rev_decision_str
                            fals_rec.revision_reason = "no_revision_gate_ablation"
                            self.revision_events.append(
                                {
                                    "tick": int(context.tick),
                                    "decision": "accept",
                                    "reason": "ungated",
                                    "evidence_strength": ev.evidence_strength,
                                }
                            )

        # Replay/consolidación periódica en reposo
        if (
            not eval_only
            and self.use_sleep_replay
            and self.use_memory
            and len(self.memory.recent_buffer) >= self.idle_interval
        ):
            self.run_sleep_cycle()

        rec_out = {
            "tick": int(context.tick),
            "episode_id": self.episode_counter,
            "variant": self.variant,
            "phase_label": str(context.phase_label),
            "regime_idx": int(self_pred.regime_idx),
            "regime_name": REGIME_NAMES[int(self_pred.regime_idx)],
            "is_perturbation": bool(context.is_perturbation),
            "eval_only": bool(eval_only),
            "predicted_action": int(self_pred.predicted_action),
            "pred_action_probs": [float(x) for x in self_pred.action_probs],
            "actual_action": int(actual_action),
            "actual_action_name": ACTION_NAMES[actual_action],
            "optimal_action": int(optimal_action),
            "predicted_confidence": float(self_pred.predicted_confidence),
            "actual_confidence": float(actual_conf),
            "reported_confidence": float(reported_conf),
            "observed_reward": obs_reward,
            "optimal_reward": opt_reward,
            "regret": max(0.0, opt_reward - obs_reward),
            "eps_self": float(fals_rec.eps_self),
            "action_hit": float(fals_rec.action_hit),
            "action_nll": float(fals_rec.action_nll),
            "policy_brier": float(fals_rec.policy_brier),
            "conf_err": float(fals_rec.conf_err),
            "is_refuted": bool(fals_rec.is_refuted),
            "eps_social": eps_social,
            "tom_error": tom_error,
            "drift_state": str(diag_post["state"]),
            "drift_score": float(diag_post["drift_score"]),
            "calibrator_suspect": bool(diag_post["calibrator_suspect"]),
            "calibrator_drift_score": float(diag_post["calibrator_drift_score"]),
            "revision_decision": rev_decision_str,
            "trait_vector": [float(x) for x in self.self_model.trait_vector],
        }
        self.step_records.append(rec_out)
        return rec_out

    def run_sleep_cycle(self) -> Optional[Dict[str, Any]]:
        if not self.use_sleep_replay or not self.use_memory:
            return None
        if self.variant == "v9_original":
            s = self.memory.consolidate_idle_cycle(
                self.self_model,
                n_replay_steps=self.replay_steps_per_idle,
                ewc_lambda=self.ewc_lambda,
                rng=self.rng,
            )
            out = s.to_dict()
            self.sleep_summaries.append(out)
            return out
        out = self.memory.consolidate_idle_cycle_v9_1(
            self.self_model,
            heldout_ratio=0.30,
            n_replay_steps=self.replay_steps_per_idle,
            ewc_lambda=self.ewc_lambda,
            rng=self.rng,
        )
        self.sleep_summaries.append(out)
        return out
