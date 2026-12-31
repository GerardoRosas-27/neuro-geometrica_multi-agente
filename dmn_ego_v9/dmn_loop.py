"""Orquestador DMN (`DMNLoop`) y adaptadores (`MetacogDMNBridge`) hacia v8.1 y FEP-MARCUS v3.

Acopla la Fase 1 (DMN / Ego Predictivo) sin romper ninguna API existente de:
  - `trilayer_live` / `quantum_metacog` v8.1 (`TrilayerMpoAdapter`)
  - `scripts/fep_marcus_core.py` (`FepMarcusMetacogAdapter`)

Modos experimentales soportados:
  - `baseline_metacog`: Metacognición sola (sin modulación causal DMN ni fricción social;
    mantiene un predictor sombra pasivo de solo lectura para medir eps_self comparable).
  - `dmn_isolated`: Metacognición + Ego/DMN activa + *idle replay*, sin fricción social.
  - `dmn_social`: Metacognición + Ego/DMN activa + *idle replay* + fricción intersubjetiva.

Nota epistemológica:
    Los bucles activos y en reposo aquí implementados constituyen **conciencia
    funcional / de acceso** (autopredicción, disonancia causal, consolidación
    autobiográfica), no experiencia subjetiva (*qualia*).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol, Sequence

import numpy as np

from .autobiographical_memory import AutobiographicalMemory
from .interfaces import (
    ACTION_NAMES,
    N_ACTIONS,
    AutobiographicalSummary,
    ContextSignal,
    DmnStepOutcome,
    EpisodeRecord,
    MetacogSnapshot,
    PeerFeedback,
    PhaseHooks,
)
from .self_model import (
    SelfModelState,
    _normalize_probs,
    compute_causal_ego_modulation,
    predict_own_response,
    update_self_model,
)


class SocialFrictionProtocol(Protocol):
    """Protocolo desacoplado para el motor de fricción intersubjetiva multi-agente."""

    def evaluate_social_friction(
        self,
        context: ContextSignal,
        actual_action: int,
        actual_confidence: float,
        actual_policy_probs: Sequence[float],
        observed_reward: float,
        self_model: SelfModelState,
    ) -> PeerFeedback:
        ...


class BaseMetacogAdapter(ABC):
    """Contrato común para acoplar la DMN a distintos sustratos metacognitivos."""

    @abstractmethod
    def reset(self, seed: int) -> None:
        ...

    @abstractmethod
    def peek_state(self) -> MetacogSnapshot:
        ...

    @abstractmethod
    def propose_step(self, context: ContextSignal) -> MetacogSnapshot:
        ...

    @abstractmethod
    def record_feedback(self, observed_reward: float, action_idx: int) -> Dict[str, Any]:
        ...


class TrilayerMpoAdapter(BaseMetacogAdapter):
    """Adaptador sin cambios destructivos hacia `trilayer_live` (`QUANTUM-METACOG v8.1`)."""

    def __init__(
        self,
        client: Any,
        *,
        alpha: float = 0.55,
        beta: float = 0.38,
        gamma: float = 0.16,
        decay: float = 0.24,
        n_sites: int = 6,
        max_bond_dim: int = 8,
        deterministic: bool = False,
    ) -> None:
        self.client = client
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.decay = float(decay)
        self.n_sites = int(n_sites)
        self.max_bond_dim = int(max_bond_dim)
        self.deterministic = bool(deterministic)
        self._last = MetacogSnapshot(confidence=0.85, temperature=0.38, pred_error_ema=0.06, retro_or_anomaly=0.0)

    def reset(self, seed: int) -> None:
        self.client.send(
            {
                "cmd": "mpo_configure",
                "n_sites": self.n_sites,
                "max_bond_dim": self.max_bond_dim,
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
                "decay": self.decay,
                "disable_retrodiction": False,
                "use_mpo_prior": True,
                "use_anti_zeno_diversity": True,
                "reset_seed": int(seed),
            }
        )
        self._last = MetacogSnapshot(
            confidence=0.85,
            temperature=0.38,
            pred_error_ema=0.06,
            retro_or_anomaly=0.0,
            lambda_strength=0.44,
        )

    def peek_state(self) -> MetacogSnapshot:
        return self._last

    def propose_step(self, context: ContextSignal) -> MetacogSnapshot:
        rep = self.client.send(
            {
                "cmd": "mpo_step",
                "nut_sense": context.nut,
                "tox_sense": context.tox,
                "frontier_sense": context.front,
                "vein_sense": context.vein,
                "energy_ratio": float(context.energy_ratio),
                "deterministic": self.deterministic,
            }
        )["report"]
        snap = MetacogSnapshot(
            confidence=float(rep["confidence"]),
            temperature=float(rep["temperature"]),
            pred_error_ema=float(rep["pred_error_ema"]),
            retro_or_anomaly=float(rep["retro_error"]),
            entanglement_entropy=float(rep["entanglement_entropy"]),
            lambda_strength=float(rep["lambda"]),
            expected_rewards=[float(x) for x in rep["expected_rewards"]],
            policy_probs=[float(x) for x in rep["policy_probs"]],
            action_idx=int(rep["action_idx"]),
            trace_err=float(rep["trace_err"]),
            povm_err=float(rep["povm_completeness_err"]),
            bond_dim=int(rep["bond_dim"]),
        )
        self._last = snap
        return snap

    def record_feedback(self, observed_reward: float, action_idx: int) -> Dict[str, Any]:
        act_name = ACTION_NAMES[int(max(0, min(N_ACTIONS - 1, action_idx)))]
        fb = self.client.send(
            {
                "cmd": "mpo_feedback",
                "observed_reward": float(max(0.0, min(1.0, observed_reward))),
                "action": act_name,
            }
        )["report"]
        self._last.confidence = float(fb["confidence"])
        self._last.temperature = float(fb["temperature"])
        self._last.pred_error_ema = float(fb["pred_error_ema"])
        return dict(fb)


class FepMarcusMetacogAdapter(BaseMetacogAdapter):
    """Adaptador no destructivo hacia `scripts/fep_marcus_core.MetacognitiveSystem`."""

    def __init__(self, window_size: int = 100) -> None:
        from scripts.fep_marcus_core import MetacognitiveSystem

        self._cls = MetacognitiveSystem
        self.window_size = int(window_size)
        self.system = self._cls(window_size=self.window_size)
        self._last_assessment: Optional[Dict[str, Any]] = None
        self._last_s_init: float = 0.4
        self._channel_ema = np.array([0.55, 0.50, 0.50, 0.50], dtype=np.float64)
        self._channel_cnt = np.zeros(N_ACTIONS, dtype=np.float64)
        self._rng = np.random.default_rng(42)
        self._last = MetacogSnapshot(confidence=0.72, temperature=0.55, pred_error_ema=0.18, retro_or_anomaly=0.0)

    def reset(self, seed: int) -> None:
        self.system = self._cls(window_size=self.window_size)
        self._last_assessment = None
        self._last_s_init = 0.4
        self._channel_ema = np.array([0.55, 0.50, 0.50, 0.50], dtype=np.float64)
        self._channel_cnt = np.zeros(N_ACTIONS, dtype=np.float64)
        self._rng = np.random.default_rng(int(seed))
        self._last = MetacogSnapshot(confidence=0.72, temperature=0.55, pred_error_ema=0.18, retro_or_anomaly=0.0)

    def peek_state(self) -> MetacogSnapshot:
        return self._last

    def propose_step(self, context: ContextSignal) -> MetacogSnapshot:
        max_nut = max(context.nut) if context.nut else 0.0
        max_front = max(context.front) if context.front else 0.0
        max_tox = max(context.tox) if context.tox else 0.0
        max_vein = max(context.vein) if context.vein else 0.0
        scarcity = max(0.0, min(1.0, 1.0 - float(context.energy_ratio)))

        raw_u = np.array(
            [
                math.tanh(max_nut) * (1.0 - 0.78 * min(1.0, max_tox)),
                math.tanh(max_front) * (0.45 + 0.55 * (1.0 - min(1.0, max_nut))) * (1.0 - 0.75 * min(1.0, max_tox)),
                math.tanh(max_tox),
                scarcity * math.tanh(max_vein + 0.1),
            ],
            dtype=np.float64,
        )
        obs_w = np.clip(self._channel_cnt / (self._channel_cnt + 6.0), 0.0, 0.55)
        exp_rew = np.clip((1.0 - obs_w) * raw_u + obs_w * self._channel_ema, 0.01, 0.99)

        s_init = float(0.25 + 0.90 * max_tox + 0.35 * scarcity)
        v_rel = np.array([max_tox - 0.3, scarcity - 0.3, max_front - 0.4, 0.1 - max_nut], dtype=np.float64)
        breakdown = {
            "perceptual": float(min(1.0, 0.15 + 0.45 * max_tox)),
            "algebraic": float(0.05),
            "physical": float(min(1.0, 0.65 * max_tox)) if max_tox > 0.35 else 0.0,
            "causal": float(min(1.0, 0.40 * max_tox)) if max_tox > 0.50 else 0.0,
            "epistemic": float(min(1.0, 0.30 * max_front)),
            "hrr_cosine_sim": float(max(0.15, min(0.95, 0.78 - 0.55 * max_tox))),
            "physical_violation": bool(max_tox > 0.75),
        }
        pre_tier, _ = self.system.predict_pre_step_effort(prior_conf=float(np.max(exp_rew)), fact_known=max_nut > 0.45)
        assessment = self.system.assess_and_control(
            pre_tier=pre_tier,
            v_rel_heads=v_rel,
            s_init=s_init,
            surprise_breakdown=breakdown,
            prior_conf=float(np.max(exp_rew)),
            fact_known=max_nut > 0.45,
            base_surprise_threshold=0.78,
        )
        self._last_assessment = assessment
        self._last_s_init = s_init

        temp = float(max(0.22, min(1.25, 1.0 / max(0.8, float(assessment["gamma_policy"]) * 0.65))))
        logits = 2.0 * exp_rew - np.array([0.8 * max_tox, 0.7 * max_tox, 0.0, 0.0], dtype=np.float64)
        z = np.clip((logits - np.max(logits)) / temp, -40.0, 40.0)
        probs = np.exp(z)
        probs /= float(np.sum(probs))
        act = int(self._rng.choice(N_ACTIONS, p=probs))

        snap = MetacogSnapshot(
            confidence=float(assessment["meta_confidence"]),
            temperature=temp,
            pred_error_ema=float(self.system.recent_ece_ema),
            retro_or_anomaly=float(assessment["conflict_index"]),
            expected_rewards=[float(x) for x in exp_rew],
            policy_probs=[float(x) for x in probs],
            action_idx=act,
        )
        self._last = snap
        return snap

    def record_feedback(self, observed_reward: float, action_idx: int) -> Dict[str, Any]:
        obs = float(max(0.0, min(1.0, observed_reward)))
        a = int(max(0, min(N_ACTIONS - 1, action_idx)))
        self._channel_cnt[a] += 1.0
        lr = float(max(0.14, min(0.45, 1.0 / min(self._channel_cnt[a], 10.0))))
        self._channel_ema[a] = (1.0 - lr) * self._channel_ema[a] + lr * obs
        s_final = float(0.18 if obs >= 0.65 else 1.05)
        if self._last_assessment is not None:
            out = self.system.record_outcome(
                assessment=self._last_assessment,
                s_final=s_final,
                f_init=self._last_s_init,
                f_opt=min(self._last_s_init, s_final),
                actual_e_steps=4 if self._last_assessment["effort_tier"] == "System1Fast" else 9,
                baseline_e_steps=9,
                unresolved_violation=(obs < 0.35),
                mutate_memory=True,
            )
            self._last.confidence = float(1.0 - self.system.recent_ece_ema)
            self._last.pred_error_ema = float(self.system.recent_ece_ema)
            return dict(out)
        return {"observed_reward": obs}


class MetacogDMNBridge:
    """Puente limpio entre la DMN (`SelfModelState` + `AutobiographicalMemory`) y la capa metacognitiva."""

    def __init__(
        self,
        adapter: BaseMetacogAdapter,
        condition: str = "dmn_isolated",
        social_engine: Optional[SocialFrictionProtocol] = None,
        *,
        idle_interval: int = 20,
        replay_steps_per_idle: int = 16,
        ewc_lambda: float = 0.16,
        seed: int = 42,
    ) -> None:
        if condition not in ("baseline_metacog", "dmn_isolated", "dmn_social"):
            raise ValueError(f"Condición DMN no válida: {condition}")
        self.adapter = adapter
        self.condition = condition
        self.social_engine = social_engine
        self.idle_interval = max(4, int(idle_interval))
        self.replay_steps_per_idle = max(4, int(replay_steps_per_idle))
        self.ewc_lambda = float(ewc_lambda)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed ^ 0xD901)

        self.self_model = SelfModelState(agent_id=f"ego_v9_{condition}_{seed}")
        self.memory = AutobiographicalMemory(max_recent=64, max_anchor_episodes=32)
        self.episode_counter = 0
        self.history: List[DmnStepOutcome] = []

    def reset(self, seed: int) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed ^ 0xD901)
        self.adapter.reset(self.seed)
        self.self_model = SelfModelState(agent_id=f"ego_v9_{self.condition}_{seed}")
        self.memory = AutobiographicalMemory(max_recent=64, max_anchor_episodes=32)
        self.episode_counter = 0
        self.history.clear()

    def active_step(
        self,
        context: ContextSignal,
        true_rewards: Sequence[float],
        optimal_action: int,
        *,
        hooks: Optional[PhaseHooks] = None,
        affective_signal: Optional[float] = None,
        modulator_gain: float = 1.0,
    ) -> DmnStepOutcome:
        """Ejecuta un paso estrictamente causal (autopredicción y acción ANTES de ver true_rewards)."""
        eff_hooks = hooks if hooks is not None else PhaseHooks(
            affective_signal=affective_signal, modulator_gain=modulator_gain
        )

        # 1) Autopredicción pre-acción desde estado previo de metacognición (cero fuga)
        prev_meta = self.adapter.peek_state()
        self_pred = predict_own_response(
            self.self_model,
            context,
            prev_meta,
            hooks=eff_hooks,
        )

        # 2) Propuesta de la capa metacognitiva base (v8.1 MPO-POVM o FEP-MARCUS v3)
        base_meta = self.adapter.propose_step(context)
        base_probs = _normalize_probs(base_meta.policy_probs, N_ACTIONS)
        base_action = int(base_meta.action_idx)
        base_exp_conf = float(max(0.01, min(0.99, base_meta.expected_rewards[base_action % N_ACTIONS])))

        # 3) Modulación causal del Ego (desactivada en baseline_metacog)
        if self.condition == "baseline_metacog":
            actual_action = base_action
            actual_probs = base_probs.tolist()
            actual_conf = base_exp_conf
            eta_ego = 0.0
            overrode = False
        else:
            mod = compute_causal_ego_modulation(
                self.self_model,
                self_pred,
                base_meta,
                hooks=eff_hooks,
            )
            actual_action = int(mod["selected_action"])
            actual_probs = list(mod["modulated_probs"])
            actual_conf = float(mod["calibrated_confidence"])
            eta_ego = float(mod["eta_ego"])
            overrode = bool(mod["overrode_action"])

        # 4) Revelación del entorno DESPUÉS de decidir (cero fuga de recompensas)
        obs_reward = float(max(0.0, min(1.0, true_rewards[actual_action])))
        self.adapter.record_feedback(obs_reward, actual_action)

        # 5) Fricción social intersubjetiva multi-agente (solo en dmn_social)
        peer_fb: Optional[PeerFeedback] = None
        eps_social = 0.0
        tom_error = 0.0
        if self.condition == "dmn_social" and self.social_engine is not None:
            peer_fb = self.social_engine.evaluate_social_friction(
                context=context,
                actual_action=actual_action,
                actual_confidence=actual_conf,
                actual_policy_probs=actual_probs,
                observed_reward=obs_reward,
                self_model=self.self_model,
            )
            eps_social = float(peer_fb.eps_social)
            tom_error = float(peer_fb.tom_prediction_error)

        # 6) Actualización del auto-modelo:
        #    - baseline_metacog mantiene un predictor sombra pasivo de solo lectura (sin modulación causal
        #      ni replay autobiográfico ni fricción social) para medir eps_self justo.
        upd_lr = 0.25 if self.condition == "baseline_metacog" else 1.0
        upd = update_self_model(
            self.self_model,
            self_pred,
            actual_action,
            actual_conf,
            obs_reward,
            actual_policy_probs=actual_probs,
            social_error=eps_social,
            social_target_probs=peer_fb.peer_consensus_probs if peer_fb is not None else None,
            peer_consensus_conf=peer_fb.peer_consensus_conf if peer_fb is not None else None,
            ewc_lambda=0.0 if self.condition == "baseline_metacog" else self.ewc_lambda,
            lr_scale=upd_lr,
            hooks=eff_hooks,
        )

        # 7) Registro episódico en memoria autobiográfica
        self.episode_counter += 1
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
            actual_policy_probs=actual_probs,
            observed_reward=obs_reward,
            eps_self=float(upd["eps_self"]),
            action_hit=float(upd["action_hit"]),
            action_nll=float(upd["action_nll"]),
            js_div=float(upd["js_div"]),
            conf_err=float(upd["conf_err"]),
            eps_social=eps_social,
            dissonance=float(upd["dissonance"]),
        )
        if self.condition != "baseline_metacog":
            self.memory.record_episode(ep)

        coh = (
            self.memory.autobiographical_coherence_score(self.self_model)
            if self.condition != "baseline_metacog"
            else 1.0
        )
        ret = (
            self.memory.identity_retention_score(self.self_model)
            if self.condition != "baseline_metacog"
            else 1.0
        )
        tox_avoid_hit: Optional[int] = (1 if actual_action == 2 else 0) if optimal_action == 2 else None

        outcome = DmnStepOutcome(
            tick=int(context.tick),
            condition=self.condition,
            phase_label=str(context.phase_label),
            regime_idx=int(self_pred.regime_idx),
            is_perturbation=bool(context.is_perturbation),
            base_action=base_action,
            actual_action=actual_action,
            optimal_action=int(optimal_action),
            predicted_action=int(self_pred.predicted_action),
            base_confidence=base_exp_conf,
            actual_confidence=actual_conf,
            predicted_confidence=float(self_pred.predicted_confidence),
            observed_reward=obs_reward,
            optimal_hit=1 if actual_action == int(optimal_action) else 0,
            tox_avoid_hit=tox_avoid_hit,
            eps_self=float(upd["eps_self"]),
            action_hit=float(upd["action_hit"]),
            action_nll=float(upd["action_nll"]),
            js_div=float(upd["js_div"]),
            conf_err=float(upd["conf_err"]),
            eps_social=eps_social,
            tom_error=tom_error,
            dissonance=float(upd["dissonance"]),
            ego_blend_eta=eta_ego,
            ego_overrode_action=overrode,
            autobiographical_coherence=coh,
            identity_retention=ret,
            mpo_trace_err=float(base_meta.trace_err),
            mpo_povm_err=float(base_meta.povm_err),
            mpo_bond_dim=int(base_meta.bond_dim),
            mpo_entanglement_entropy=float(base_meta.entanglement_entropy),
            mpo_lambda=float(base_meta.lambda_strength),
        )
        self.history.append(outcome)
        return outcome

    def run_idle_cycle(self) -> Optional[AutobiographicalSummary]:
        if self.condition == "baseline_metacog":
            return None
        return self.memory.consolidate_idle_cycle(
            self.self_model,
            n_replay_steps=self.replay_steps_per_idle,
            ewc_lambda=self.ewc_lambda,
            rng=self.rng,
        )


class DMNLoop:
    """Orquestador de alto nivel que alterna pasos activos y consolidación en reposo."""

    def __init__(self, bridge: MetacogDMNBridge) -> None:
        self.bridge = bridge

    def step(
        self,
        context: ContextSignal,
        true_rewards: Sequence[float],
        optimal_action: int,
        *,
        hooks: Optional[PhaseHooks] = None,
        affective_signal: Optional[float] = None,
        modulator_gain: float = 1.0,
    ) -> DmnStepOutcome:
        outcome = self.bridge.active_step(
            context,
            true_rewards,
            optimal_action,
            hooks=hooks,
            affective_signal=affective_signal,
            modulator_gain=modulator_gain,
        )
        if (
            self.bridge.condition != "baseline_metacog"
            and len(self.bridge.memory.recent_buffer) >= self.bridge.idle_interval
        ):
            self.bridge.run_idle_cycle()
        return outcome

    def finalize_idle(self) -> Optional[AutobiographicalSummary]:
        if (
            self.bridge.condition != "baseline_metacog"
            and len(self.bridge.memory.recent_buffer) > 0
        ):
            return self.bridge.run_idle_cycle()
        return None
