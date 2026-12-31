"""Auto-modelo generativo comprimido (M_self) y error de autopredicción (eps_self).

Implementa la base de la Fase 1 (DMN / Ego Predictivo) para conciencia funcional:
  - Identidad comprimida (`SelfModelState`) con rasgos latentes, priors régimen→acción,
    pesos predictivos ligeros de acción/confianza/recompensa y ancla EWC consolidada.
  - Autopredicción estrictamente pre-acción (`predict_own_response`).
  - Divergencia causal (`compute_self_prediction_error`): combina divergencia
    Jensen-Shannon normalizada + error de acción + discrepancia de confianza.
  - Modulación causal pre-resultado (`compute_causal_ego_modulation`) que amortigua
    perturbaciones transitorias cuando la disonancia es baja y abre plasticidad
    cuando la disonancia indica un cambio real de régimen.
  - Actualización online regularizada con EWC e integración de fricción social
    (`update_self_model`).

Nota epistemológica:
    Este módulo modela **conciencia funcional / de acceso** (auto-modelo predictivo
    causalmente acoplado); no implica experiencia subjetiva ni *qualia*.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .interfaces import (
    FEATURE_DIM,
    N_ACTIONS,
    N_REGIMES,
    TRAIT_DIM,
    TRAIT_NAMES,
    ContextSignal,
    MetacogSnapshot,
    PhaseHooks,
    SelfPrediction,
)


def _sigmoid(x: float) -> float:
    xc = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(0.08, float(temp))
    z = (logits - np.max(logits)) / t
    z = np.clip(z, -40.0, 40.0)
    exps = np.exp(z)
    s = float(np.sum(exps))
    if not math.isfinite(s) or s <= 1e-15:
        return np.full(logits.shape, 1.0 / len(logits), dtype=np.float64)
    return exps / s


def _normalize_probs(probs: Sequence[float], n: int = N_ACTIONS) -> np.ndarray:
    arr = np.asarray(list(probs)[:n], dtype=np.float64)
    if arr.shape[0] < n:
        arr = np.pad(arr, (0, n - arr.shape[0]), constant_values=0.0)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    s = float(np.sum(arr))
    if s <= 1e-15:
        return np.full(n, 1.0 / n, dtype=np.float64)
    return arr / s


def js_divergence_norm(p: Sequence[float], q: Sequence[float]) -> float:
    """Divergencia Jensen-Shannon normalizada a [0, 1] (base log 2)."""
    pa = _normalize_probs(p, len(p))
    qa = _normalize_probs(q, len(q))
    m = 0.5 * (pa + qa)
    eps = 1e-12
    kl_pm = float(np.sum(np.where(pa > eps, pa * np.log2((pa + eps) / (m + eps)), 0.0)))
    kl_qm = float(np.sum(np.where(qa > eps, qa * np.log2((qa + eps) / (m + eps)), 0.0)))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Similitud coseno segura en [-1, 1]."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(va, vb)) / (na * nb))))


def infer_context_regime(context: ContextSignal) -> int:
    """Infiere el régimen percibido estrictamente desde señales sensoriales pre-acción."""
    max_nut = max(context.nut) if context.nut else 0.0
    max_front = max(context.front) if context.front else 0.0
    max_tox = max(context.tox) if context.tox else 0.0
    scarcity = max(0.0, min(1.0, 1.0 - float(context.energy_ratio)))

    # Señales pre-acción normalizadas para cada régimen
    scores = [
        math.tanh(max_nut) * (1.0 - 0.55 * min(1.0, max_tox)),
        math.tanh(max_front) * (1.0 - 0.45 * min(1.0, max_tox)),
        math.tanh(max_tox) * 1.15,
        scarcity * (0.45 + 0.55 * math.tanh(max(context.vein) if context.vein else 0.0)) * 1.15,
    ]
    return int(np.argmax(np.asarray(scores, dtype=np.float64)))


def extract_self_features(context: ContextSignal, metacog_state: MetacogSnapshot) -> np.ndarray:
    """Extrae el vector 8D estrictamente pre-acción (sin fuga de recompensa futura)."""
    max_nut = max(context.nut) if context.nut else 0.0
    max_front = max(context.front) if context.front else 0.0
    max_tox = max(context.tox) if context.tox else 0.0
    scarcity = max(0.0, min(1.0, 1.0 - float(context.energy_ratio)))
    prev_conf = max(0.0, min(1.0, float(metacog_state.confidence)))
    prev_temp = max(0.0, min(1.0, float(metacog_state.temperature) / 1.5))
    prev_anom = max(0.0, min(1.0, float(metacog_state.retro_or_anomaly)))
    return np.array(
        [
            1.0,
            math.tanh(max(0.0, max_nut)),
            math.tanh(max(0.0, max_front)),
            math.tanh(max(0.0, max_tox)),
            scarcity,
            prev_conf,
            prev_temp,
            prev_anom,
        ],
        dtype=np.float64,
    )


def _default_trait_vector() -> np.ndarray:
    return np.array([0.55, 0.48, 0.50, 0.62, 0.50, 0.45, 0.60, 0.50], dtype=np.float64)


@dataclass
class SelfModelState:
    """Auto-modelo generativo comprimido (M_self) con identidad persistente."""

    agent_id: str = "ego_v9_primary"
    n_actions: int = N_ACTIONS
    n_regimes: int = N_REGIMES
    trait_vector: np.ndarray = field(default_factory=_default_trait_vector)
    action_prior_by_regime: np.ndarray = field(
        default_factory=lambda: np.full((N_REGIMES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)
    )
    regime_obs_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(N_REGIMES, dtype=np.float64)
    )
    action_weights: np.ndarray = field(
        default_factory=lambda: np.zeros((N_ACTIONS, FEATURE_DIM), dtype=np.float64)
    )
    conf_weights: np.ndarray = field(
        default_factory=lambda: np.array([0.25, 0.2, 0.1, 0.2, 0.15, 0.6, -0.35, -0.25], dtype=np.float64)
    )
    reward_weights: np.ndarray = field(
        default_factory=lambda: np.zeros((N_ACTIONS, FEATURE_DIM), dtype=np.float64)
    )
    calibration_bias_ema: float = 0.0
    eps_self_ema: float = 0.35
    dissonance_ema: float = 0.15
    self_uncertainty: float = 0.65
    identity_baseline_traits: Optional[np.ndarray] = None
    narrative_anchors: Dict[str, float] = field(
        default_factory=lambda: {
            "dominant_trust": 0.60,
            "hazard_vigilance": 0.55,
            "exploration_identity": 0.48,
            "energy_prudence": 0.50,
            "calibration_integrity": 0.70,
        }
    )
    version_step: int = 0
    total_updates: int = 0

    def clone(self) -> "SelfModelState":
        return SelfModelState(
            agent_id=self.agent_id,
            n_actions=self.n_actions,
            n_regimes=self.n_regimes,
            trait_vector=self.trait_vector.copy(),
            action_prior_by_regime=self.action_prior_by_regime.copy(),
            regime_obs_counts=self.regime_obs_counts.copy(),
            action_weights=self.action_weights.copy(),
            conf_weights=self.conf_weights.copy(),
            reward_weights=self.reward_weights.copy(),
            calibration_bias_ema=float(self.calibration_bias_ema),
            eps_self_ema=float(self.eps_self_ema),
            dissonance_ema=float(self.dissonance_ema),
            self_uncertainty=float(self.self_uncertainty),
            identity_baseline_traits=(
                self.identity_baseline_traits.copy()
                if self.identity_baseline_traits is not None
                else None
            ),
            narrative_anchors=dict(self.narrative_anchors),
            version_step=int(self.version_step),
            total_updates=int(self.total_updates),
        )

    def infer_context_regime(self, context: ContextSignal) -> int:
        return infer_context_regime(context)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "n_actions": int(self.n_actions),
            "n_regimes": int(self.n_regimes),
            "trait_names": list(TRAIT_NAMES),
            "trait_vector": [round(float(x), 10) for x in self.trait_vector],
            "action_prior_by_regime": [
                [round(float(x), 10) for x in row] for row in self.action_prior_by_regime
            ],
            "regime_obs_counts": [round(float(x), 6) for x in self.regime_obs_counts],
            "action_weights": [[round(float(x), 10) for x in row] for row in self.action_weights],
            "conf_weights": [round(float(x), 10) for x in self.conf_weights],
            "reward_weights": [[round(float(x), 10) for x in row] for row in self.reward_weights],
            "calibration_bias_ema": round(float(self.calibration_bias_ema), 10),
            "eps_self_ema": round(float(self.eps_self_ema), 10),
            "dissonance_ema": round(float(self.dissonance_ema), 10),
            "self_uncertainty": round(float(self.self_uncertainty), 10),
            "identity_baseline_traits": (
                [round(float(x), 10) for x in self.identity_baseline_traits]
                if self.identity_baseline_traits is not None
                else None
            ),
            "narrative_anchors": {k: round(float(v), 10) for k, v in sorted(self.narrative_anchors.items())},
            "version_step": int(self.version_step),
            "total_updates": int(self.total_updates),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SelfModelState":
        base_traits = data.get("identity_baseline_traits")
        return cls(
            agent_id=str(data.get("agent_id", "ego_v9_primary")),
            n_actions=int(data.get("n_actions", N_ACTIONS)),
            n_regimes=int(data.get("n_regimes", N_REGIMES)),
            trait_vector=np.asarray(data["trait_vector"], dtype=np.float64),
            action_prior_by_regime=np.asarray(data["action_prior_by_regime"], dtype=np.float64),
            regime_obs_counts=np.asarray(data["regime_obs_counts"], dtype=np.float64),
            action_weights=np.asarray(data["action_weights"], dtype=np.float64),
            conf_weights=np.asarray(data["conf_weights"], dtype=np.float64),
            reward_weights=np.asarray(data["reward_weights"], dtype=np.float64),
            calibration_bias_ema=float(data.get("calibration_bias_ema", 0.0)),
            eps_self_ema=float(data.get("eps_self_ema", 0.35)),
            dissonance_ema=float(data.get("dissonance_ema", 0.15)),
            self_uncertainty=float(data.get("self_uncertainty", 0.65)),
            identity_baseline_traits=(
                np.asarray(base_traits, dtype=np.float64) if base_traits is not None else None
            ),
            narrative_anchors={str(k): float(v) for k, v in data.get("narrative_anchors", {}).items()},
            version_step=int(data.get("version_step", 0)),
            total_updates=int(data.get("total_updates", 0)),
        )

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def predict_own_response(
    self_model: SelfModelState,
    context: ContextSignal,
    metacog_state: MetacogSnapshot,
    *,
    hooks: Optional[PhaseHooks] = None,
    affective_signal: Optional[float] = None,
    modulator_gain: float = 1.0,
) -> SelfPrediction:
    """Predice qué acción, confianza y recompensa emitirá la red base en el tick t."""
    eff_hooks = hooks if hooks is not None else PhaseHooks(
        affective_signal=affective_signal, modulator_gain=modulator_gain
    )
    feats = extract_self_features(context, metacog_state)
    regime_idx = infer_context_regime(context)
    obs_n = float(self_model.regime_obs_counts[regime_idx])
    prior_w = 0.65 + 0.55 * (obs_n / (obs_n + 6.0))
    prior_probs = _normalize_probs(self_model.action_prior_by_regime[regime_idx], self_model.n_actions)

    # Logits lineales + prior autobiográfico régimen→acción + sesgo latente comprimido
    trait_bias = np.array(
        [
            0.12 * (self_model.trait_vector[3] - 0.5),   # nutrientes <- metacog_trust
            0.14 * (self_model.trait_vector[1] - 0.5),   # explorar <- exploration_drive
            0.16 * (self_model.trait_vector[0] - 0.5),   # evitar <- risk_aversion
            0.14 * (self_model.trait_vector[2] - 0.5),   # conservar <- conservation_bias
        ],
        dtype=np.float64,
    )
    lin_logits = self_model.action_weights @ feats
    logits = lin_logits + prior_w * np.log(np.clip(prior_probs, 1e-6, 1.0)) + trait_bias

    # Hook reservado para Fase 2 (valencia afectiva) — neutro cuando es None
    aff = eff_hooks.affective_signal if eff_hooks.affective_signal is not None else affective_signal
    if aff is not None:
        # Valencia negativa favorece cautela; valencia positiva favorece explotación/exploración
        aff_c = max(-1.0, min(1.0, float(aff)))
        logits[2] += 0.08 * max(0.0, -aff_c)
        logits[0] += 0.05 * max(0.0, aff_c)

    # Temperatura del auto-modelo modulada por incertidumbre propia
    pred_temp = max(0.45, min(1.35, 0.72 + 0.45 * self_model.self_uncertainty))
    action_probs = _softmax(logits, temp=pred_temp)
    pred_action = int(np.argmax(action_probs))

    pred_conf = _sigmoid(float(np.dot(self_model.conf_weights, feats)))
    pred_reward = _sigmoid(float(np.dot(self_model.reward_weights[pred_action], feats)))

    return SelfPrediction(
        predicted_action=pred_action,
        action_probs=[float(x) for x in action_probs],
        predicted_confidence=float(max(0.01, min(0.99, pred_conf))),
        predicted_reward=float(max(0.01, min(0.99, pred_reward))),
        regime_idx=regime_idx,
        self_uncertainty=float(self_model.self_uncertainty),
        features=[float(x) for x in feats],
    )


def compute_self_prediction_error(
    pred: SelfPrediction,
    actual_action: int,
    actual_confidence: float,
    actual_policy_probs: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Calcula eps_self(t) = D((a_t, c_t) || (a_hat_t, c_hat_t)) acotado en [0, 1]."""
    p_hat = _normalize_probs(pred.action_probs, N_ACTIONS)
    a_idx = int(max(0, min(N_ACTIONS - 1, actual_action)))
    p_act = float(max(1e-6, min(1.0, p_hat[a_idx])))
    action_hit = 1.0 if a_idx == pred.predicted_action else 0.0
    action_nll = float(-math.log(p_act))

    if actual_policy_probs is not None:
        js_div = js_divergence_norm(actual_policy_probs, p_hat)
        d_act = 0.50 * js_div + 0.50 * (1.0 - p_act)
    else:
        one_hot = [1.0 if i == a_idx else 0.0 for i in range(N_ACTIONS)]
        js_div = js_divergence_norm(one_hot, p_hat)
        d_act = 1.0 - p_act

    conf_err = float(abs(float(actual_confidence) - float(pred.predicted_confidence)))
    eps_self = float(max(0.0, min(1.0, 0.65 * d_act + 0.35 * conf_err)))
    return {
        "eps_self": eps_self,
        "d_act": float(max(0.0, min(1.0, d_act))),
        "action_hit": action_hit,
        "action_nll": action_nll,
        "js_div": float(js_div),
        "conf_err": conf_err,
    }


def compute_causal_ego_modulation(
    self_model: SelfModelState,
    pred: SelfPrediction,
    base_metacog: MetacogSnapshot,
    *,
    hooks: Optional[PhaseHooks] = None,
    affective_signal: Optional[float] = None,
    modulator_gain: float = 1.0,
) -> Dict[str, Any]:
    """Modulación causal del Ego sobre política y confianza base (pre-resultado).

    - Bajo baja disonancia (`dissonance_ema < 0.38`): estabiliza la política base
      con el prior autobiográfico del auto-modelo para resistir perturbaciones ruidosas.
    - Bajo disonancia alta (`dissonance_ema >= 0.38`, cambio real de régimen):
      reduce la rigidez (`eta_ego` baja) y eleva apertura para evitar dogmatismo.
    - Preserva la alerta tóxica cuando la capa base detecta peligro fuerte.
    """
    eff_hooks = hooks if hooks is not None else PhaseHooks(
        affective_signal=affective_signal, modulator_gain=modulator_gain
    )
    base_probs = _normalize_probs(base_metacog.policy_probs, N_ACTIONS)
    ego_probs = _normalize_probs(pred.action_probs, N_ACTIONS)
    gain = eff_hooks.effective_gain(modulator_gain if hooks is None else None)

    maturity = min(1.0, self_model.total_updates / 16.0)
    consistency = float(max(0.1, min(1.0, self_model.trait_vector[6])))
    dissonance = float(self_model.dissonance_ema)

    # Desacuerdo entre política base instantánea y expectativa del auto-modelo
    policy_gap = js_divergence_norm(base_probs, ego_probs)
    strong_hazard = pred.features[3] > 0.55 and base_probs[2] > 0.50

    if self_model.total_updates < 4 or strong_hazard:
        eta_ego = 0.0
        temp_delta = 0.0
    elif dissonance >= 0.38:
        # Shift real detectado: ceder control a la evidencia fresca
        eta_ego = 0.06 * maturity
        temp_delta = min(0.20, 0.25 * (dissonance - 0.30))
    else:
        # Identidad coherente: estabilización proporcional a madurez y consistencia
        eta_ego = (0.14 + 0.16 * consistency) * maturity * (1.0 - 0.55 * policy_gap)
        eta_ego = float(max(0.0, min(0.28, eta_ego * gain)))
        temp_delta = -0.04 * maturity * (1.0 - dissonance)

    if eta_ego > 1e-6:
        log_mix = np.log(np.clip(base_probs, 1e-6, 1.0)) + eta_ego * np.log(np.clip(ego_probs, 1e-6, 1.0))
        modulated_probs = _softmax(log_mix, temp=1.0)
    else:
        modulated_probs = base_probs.copy()

    selected_action = int(np.argmax(modulated_probs)) if eta_ego > 1e-6 else int(base_metacog.action_idx)
    base_exp_rew = float(base_metacog.expected_rewards[int(base_metacog.action_idx) % N_ACTIONS])
    sel_exp_rew = float(base_metacog.expected_rewards[selected_action % N_ACTIONS])

    # Corrección causal del sesgo de calibración propio + cautela ante disonancia
    bias_corr = 0.52 * self_model.calibration_bias_ema * maturity
    diss_shrink = min(0.30, 0.45 * max(0.0, dissonance - 0.22))
    raw_cal = sel_exp_rew - bias_corr
    calibrated_conf = (1.0 - diss_shrink) * raw_cal + diss_shrink * 0.50
    calibrated_conf = float(max(0.01, min(0.99, calibrated_conf)))

    return {
        "modulated_probs": [float(x) for x in modulated_probs],
        "selected_action": selected_action,
        "overrode_action": bool(selected_action != int(base_metacog.action_idx)),
        "eta_ego": float(eta_ego),
        "temp_delta": float(temp_delta),
        "policy_gap": float(policy_gap),
        "base_expected_reward": base_exp_rew,
        "calibrated_confidence": calibrated_conf,
    }


def update_self_model(
    self_model: SelfModelState,
    pred: SelfPrediction,
    actual_action: int,
    actual_confidence: float,
    observed_reward: float,
    actual_policy_probs: Optional[Sequence[float]] = None,
    *,
    social_error: float = 0.0,
    social_target_probs: Optional[Sequence[float]] = None,
    peer_consensus_conf: Optional[float] = None,
    ewc_lambda: float = 0.14,
    lr_scale: float = 1.0,
    hooks: Optional[PhaseHooks] = None,
    affective_signal: Optional[float] = None,
    modulator_gain: float = 1.0,
) -> Dict[str, float]:
    """Actualiza M_self combinando eps_self interno, fricción social y ancla EWC."""
    eff_hooks = hooks if hooks is not None else PhaseHooks(
        affective_signal=affective_signal, modulator_gain=modulator_gain
    )
    gain = eff_hooks.effective_gain(modulator_gain if hooks is None else None)

    err = compute_self_prediction_error(
        pred, actual_action, actual_confidence, actual_policy_probs=actual_policy_probs
    )
    eps_self = err["eps_self"]
    soc_err = float(max(0.0, min(1.0, social_error)))
    dissonance = float(max(0.0, min(1.0, 0.72 * eps_self + 0.28 * soc_err)))

    feats = np.asarray(pred.features, dtype=np.float64)
    p_hat = _normalize_probs(pred.action_probs, N_ACTIONS)
    a_idx = int(max(0, min(N_ACTIONS - 1, actual_action)))

    if actual_policy_probs is not None:
        target_p = 0.60 * _normalize_probs(actual_policy_probs, N_ACTIONS)
        target_p[a_idx] += 0.40
    else:
        target_p = np.zeros(N_ACTIONS, dtype=np.float64)
        target_p[a_idx] = 1.0

    # Fricción social acelera alineación cuando hay presión intersubjetiva
    soc_boost = 1.0 + 0.65 * soc_err
    if social_target_probs is not None and soc_err > 0.0:
        soc_p = _normalize_probs(social_target_probs, N_ACTIONS)
        mix_soc = min(0.25, 0.22 * float(self_model.trait_vector[4]) * (0.5 + soc_err))
        target_p = (1.0 - mix_soc) * target_p + mix_soc * soc_p

    lr_act = float(max(0.04, min(0.45, (0.14 + 0.22 * eps_self) * soc_boost * lr_scale * gain)))
    grad_act = target_p - p_hat  # cross-entropy softmax gradient (ascenso)
    self_model.action_weights += lr_act * np.outer(grad_act, feats)
    self_model.action_weights = np.clip(self_model.action_weights * (1.0 - 0.002), -4.5, 4.5)

    # Prior régimen→acción (EMA rápida al inicio y modulada por disonancia)
    r_idx = int(max(0, min(N_REGIMES - 1, pred.regime_idx)))
    self_model.regime_obs_counts[r_idx] += 1.0
    n_r = float(self_model.regime_obs_counts[r_idx])
    lr_prior = float(max(0.08, min(0.42, (1.0 / min(n_r, 8.0)) + 0.14 * dissonance)))
    self_model.action_prior_by_regime[r_idx] = _normalize_probs(
        (1.0 - lr_prior) * self_model.action_prior_by_regime[r_idx] + lr_prior * target_p,
        N_ACTIONS,
    )

    # Predictor de confianza propia (mezcla con consenso social si existe)
    conf_target = float(max(0.01, min(0.99, actual_confidence)))
    if peer_consensus_conf is not None and soc_err > 0.0:
        w_soc_c = min(0.20, 0.18 * soc_err * float(self_model.trait_vector[4]))
        conf_target = (1.0 - w_soc_c) * conf_target + w_soc_c * float(peer_consensus_conf)
    lr_conf = float(max(0.05, min(0.38, (0.12 + 0.20 * err["conf_err"]) * soc_boost * lr_scale * gain)))
    conf_grad = conf_target - float(pred.predicted_confidence)
    self_model.conf_weights = np.clip(
        self_model.conf_weights * (1.0 - 0.002) + lr_conf * conf_grad * feats,
        -4.5,
        4.5,
    )

    # Predictor de recompensa propia por acción seleccionada
    rew_target = float(max(0.0, min(1.0, observed_reward)))
    rew_grad = rew_target - _sigmoid(float(np.dot(self_model.reward_weights[a_idx], feats)))
    self_model.reward_weights[a_idx] = np.clip(
        self_model.reward_weights[a_idx] * (1.0 - 0.002) + (0.16 * lr_scale * gain) * rew_grad * feats,
        -4.5,
        4.5,
    )

    # Actualización de rasgos latentes comprimidos con anclaje EWC hacia identidad consolidada
    signed_bias = float(actual_confidence) - rew_target
    self_model.calibration_bias_ema = 0.85 * self_model.calibration_bias_ema + 0.15 * signed_bias

    trait_target = self_model.trait_vector.copy()
    if a_idx == 2:
        trait_target[0] = 0.85 * trait_target[0] + 0.15 * (0.55 + 0.45 * rew_target)
    elif a_idx == 1:
        trait_target[1] = 0.85 * trait_target[1] + 0.15 * (0.45 + 0.55 * rew_target)
    elif a_idx == 3:
        trait_target[2] = 0.85 * trait_target[2] + 0.15 * (0.50 + 0.50 * rew_target)
    trait_target[3] = 0.88 * trait_target[3] + 0.12 * (1.0 - abs(signed_bias))
    trait_target[4] = 0.90 * trait_target[4] + 0.10 * (0.50 + 0.35 * (1.0 - soc_err))
    trait_target[5] = 0.88 * trait_target[5] + 0.12 * min(1.0, 0.25 + 1.15 * dissonance)
    trait_target[6] = 0.90 * trait_target[6] + 0.10 * (1.0 - eps_self)
    trait_target[7] = 0.88 * trait_target[7] + 0.12 * max(0.0, min(1.0, 0.5 + 0.5 * signed_bias))

    lr_trait = float(max(0.03, min(0.25, 0.10 * lr_scale * gain)))
    new_traits = (1.0 - lr_trait) * self_model.trait_vector + lr_trait * trait_target
    if self_model.identity_baseline_traits is not None and ewc_lambda > 0.0:
        pull = float(max(0.0, min(0.35, ewc_lambda * lr_trait)))
        new_traits = (1.0 - pull) * new_traits + pull * self_model.identity_baseline_traits
    self_model.trait_vector = np.clip(new_traits, 0.02, 0.98)

    # Actualizar EMAs de estado y anclas narrativas
    self_model.eps_self_ema = 0.84 * self_model.eps_self_ema + 0.16 * eps_self
    self_model.dissonance_ema = 0.80 * self_model.dissonance_ema + 0.20 * dissonance
    self_model.self_uncertainty = float(
        max(0.05, min(0.95, 0.84 * self_model.self_uncertainty + 0.16 * (0.75 * eps_self + 0.25 * soc_err)))
    )
    self_model.narrative_anchors = {
        "dominant_trust": float(self_model.trait_vector[3]),
        "hazard_vigilance": float(self_model.trait_vector[0]),
        "exploration_identity": float(self_model.trait_vector[1]),
        "energy_prudence": float(self_model.trait_vector[2]),
        "calibration_integrity": float(max(0.0, min(1.0, 1.0 - abs(self_model.calibration_bias_ema)))),
    }
    self_model.version_step += 1
    self_model.total_updates += 1

    return {
        **err,
        "eps_social": soc_err,
        "dissonance": dissonance,
        "calibration_bias_ema": float(self_model.calibration_bias_ema),
    }
