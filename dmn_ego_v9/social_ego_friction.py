"""Fricción intersubjetiva multi-agente (construcción social del ego, Fase 1).

Cada agente par (`Peer_Pragmatic`, `Peer_Cautious`, `Peer_Exploratory`) mantiene:
  1. Un modelo ligero de expectativas sobre el agente focal (`M_{peer -> i}^{(j)}`):
     matriz `4 × 4` régimen→acción + confianza esperada por régimen.
  2. El agente focal mantiene un modelo recíproco (`M_other^{(j)}`) para predecir
     cómo reaccionará/evaluará cada par (Teoría de la Mente ligera).

Regla anti-fuga:
    Los pares NUNCA observan `true_rewards` del tick actual antes de la decisión.
    Solo actualizan sus expectativas a partir de las acciones y recompensas ya
    observadas en ticks anteriores (más un ruido sensorial independiente).

Nota epistemológica:
    Esta fricción intersubjetiva modela coordinación y presión normativa funcional
    entre agentes; no implica autoconciencia social subjetiva ni *qualia*.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from .interfaces import N_ACTIONS, N_REGIMES, ContextSignal, PeerFeedback
from .self_model import SelfModelState, _normalize_probs, infer_context_regime, js_divergence_norm


@dataclass
class PeerObserverModel:
    """Modelo de un agente par observador con sesgo conductual propio."""

    peer_id: str
    bias_profile: np.ndarray
    reliability: float = 0.75
    expected_action_by_regime: np.ndarray = field(
        default_factory=lambda: np.full((N_REGIMES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)
    )
    expected_conf_by_regime: np.ndarray = field(
        default_factory=lambda: np.full(N_REGIMES, 0.55, dtype=np.float64)
    )
    # Modelo recíproco del agente focal hacia el par (Teoría de la Mente ligera: M_other^(j))
    tom_predicted_by_regime: np.ndarray = field(
        default_factory=lambda: np.full((N_REGIMES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)
    )
    obs_count: int = 0

    def expected_distribution(self, regime_idx: int) -> np.ndarray:
        r = int(max(0, min(N_REGIMES - 1, regime_idx)))
        mix = 0.72 * self.expected_action_by_regime[r] + 0.28 * self.bias_profile
        return _normalize_probs(mix, N_ACTIONS)

    def tom_distribution(self, regime_idx: int) -> np.ndarray:
        r = int(max(0, min(N_REGIMES - 1, regime_idx)))
        return _normalize_probs(self.tom_predicted_by_regime[r], N_ACTIONS)

    def observe_and_update(
        self,
        regime_idx: int,
        focal_action: int,
        focal_conf: float,
        observed_reward: float,
        rng: np.random.Generator,
    ) -> None:
        """Actualiza expectativas del par y M_other^(j) solo con el resultado ya observado."""
        r = int(max(0, min(N_REGIMES - 1, regime_idx)))
        a = int(max(0, min(N_ACTIONS - 1, focal_action)))
        self.obs_count += 1
        lr = float(max(0.08, min(0.32, 1.0 / min(self.obs_count, 10.0))))

        # El par valora más las acciones que realmente rindieron recompensa (con ruido propio)
        target = np.full(N_ACTIONS, 0.05, dtype=np.float64)
        noisy_rew = float(np.clip(observed_reward + float(rng.normal(0.0, 0.06)), 0.0, 1.0))
        if noisy_rew >= 0.55:
            target[a] = 0.85
        else:
            # Si la acción falló, la expectativa del par se desplaza hacia su sesgo normativo
            target = 0.65 * _normalize_probs(self.bias_profile, N_ACTIONS) + 0.35 * target
        target = _normalize_probs(target, N_ACTIONS)

        prev_exp = self.expected_distribution(r)
        self.expected_action_by_regime[r] = _normalize_probs(
            (1.0 - lr) * self.expected_action_by_regime[r] + lr * target,
            N_ACTIONS,
        )
        self.expected_conf_by_regime[r] = float(
            np.clip(
                (1.0 - lr) * self.expected_conf_by_regime[r] + lr * (0.5 * focal_conf + 0.5 * noisy_rew),
                0.05,
                0.98,
            )
        )
        # Actualización de fiabilidad según precisión predictiva pasada del par
        peer_hit = float(prev_exp[a])
        self.reliability = float(np.clip(0.88 * self.reliability + 0.12 * (0.35 + 0.65 * peer_hit), 0.25, 0.98))

        # Actualizar modelo recíproco M_other^(j) (Teoría de la Mente del agente focal)
        self.tom_predicted_by_regime[r] = _normalize_probs(
            (1.0 - lr * 1.15) * self.tom_predicted_by_regime[r] + (lr * 1.15) * prev_exp,
            N_ACTIONS,
        )


class SocialEgoFrictionEngine:
    """Motor de fricción intersubjetiva multi-agente con 3 pares heterogéneos."""

    def __init__(self, seed: int = 42, n_peers: int = 3) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed ^ 0x50C1_A109)
        templates = [
            ("Peer_Pragmatic", np.array([0.45, 0.20, 0.20, 0.15], dtype=np.float64), 0.80),
            ("Peer_Cautious", np.array([0.15, 0.10, 0.50, 0.25], dtype=np.float64), 0.78),
            ("Peer_Exploratory", np.array([0.20, 0.45, 0.15, 0.20], dtype=np.float64), 0.72),
        ]
        self.peers: List[PeerObserverModel] = []
        for idx in range(max(1, int(n_peers))):
            name, bias, rel = templates[idx % len(templates)]
            if idx >= len(templates):
                name = f"{name}_{idx}"
            self.peers.append(
                PeerObserverModel(
                    peer_id=name,
                    bias_profile=_normalize_probs(bias, N_ACTIONS),
                    reliability=rel,
                )
            )
        self.social_surprise_ema: float = 0.25
        self.total_interactions: int = 0

    def evaluate_social_friction(
        self,
        context: ContextSignal,
        actual_action: int,
        actual_confidence: float,
        actual_policy_probs: Sequence[float],
        observed_reward: float,
        self_model: SelfModelState,
    ) -> PeerFeedback:
        """Calcula eps_social, consenso de pares y error de Teoría de la Mente (sin fuga)."""
        r_idx = infer_context_regime(context)
        p_act = _normalize_probs(actual_policy_probs, N_ACTIONS)
        a_idx = int(max(0, min(N_ACTIONS - 1, actual_action)))

        weights = np.array([p.reliability for p in self.peers], dtype=np.float64)
        weights /= float(np.sum(weights))

        peer_dists: List[np.ndarray] = []
        peer_confs: List[float] = []
        tom_errs: List[float] = []
        per_peer_err: Dict[str, float] = {}
        weighted_eps = 0.0

        for w, peer in zip(weights, self.peers):
            p_exp = peer.expected_distribution(r_idx)
            c_exp = float(peer.expected_conf_by_regime[r_idx])
            tom_p = peer.tom_distribution(r_idx)

            d_act = 0.55 * js_divergence_norm(p_act, p_exp) + 0.45 * (1.0 - float(p_exp[a_idx]))
            d_conf = abs(float(actual_confidence) - c_exp)
            err_j = float(max(0.0, min(1.0, 0.65 * d_act + 0.35 * d_conf)))
            per_peer_err[peer.peer_id] = err_j
            weighted_eps += float(w) * err_j

            tom_errs.append(js_divergence_norm(tom_p, p_exp))
            peer_dists.append(p_exp)
            peer_confs.append(c_exp)

        consensus_probs = np.zeros(N_ACTIONS, dtype=np.float64)
        consensus_conf = 0.0
        for w, pd, pc in zip(weights, peer_dists, peer_confs):
            consensus_probs += float(w) * pd
            consensus_conf += float(w) * pc
        consensus_probs = _normalize_probs(consensus_probs, N_ACTIONS)

        # Desacuerdo entre los propios pares (ambigüedad social)
        dis_terms: List[float] = []
        for i in range(len(peer_dists)):
            for j in range(i + 1, len(peer_dists)):
                dis_terms.append(js_divergence_norm(peer_dists[i], peer_dists[j]))
        peer_disagreement = float(np.mean(dis_terms)) if dis_terms else 0.0
        tom_error = float(np.mean(tom_errs)) if tom_errs else 0.0

        # Afinar sensibilidad social con apertura del propio ego
        openness = float(max(0.1, min(1.0, self_model.trait_vector[4])))
        eps_social = float(max(0.0, min(1.0, weighted_eps * (0.75 + 0.35 * openness))))
        self.social_surprise_ema = 0.82 * self.social_surprise_ema + 0.18 * eps_social
        self.total_interactions += 1

        # Actualizar modelos de pares y M_other^(j) DESPUÉS de medir discrepancia
        for peer in self.peers:
            peer.observe_and_update(
                regime_idx=r_idx,
                focal_action=a_idx,
                focal_conf=actual_confidence,
                observed_reward=observed_reward,
                rng=self.rng,
            )

        return PeerFeedback(
            tick=int(context.tick),
            eps_social=eps_social,
            peer_consensus_probs=[float(x) for x in consensus_probs],
            peer_consensus_conf=float(max(0.01, min(0.99, consensus_conf))),
            social_surprise=float(self.social_surprise_ema),
            tom_prediction_error=tom_error,
            peer_disagreement=peer_disagreement,
            per_peer_errors=per_peer_err,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "total_interactions": self.total_interactions,
            "social_surprise_ema": round(float(self.social_surprise_ema), 6),
            "peers": [
                {
                    "peer_id": p.peer_id,
                    "reliability": round(float(p.reliability), 6),
                    "obs_count": p.obs_count,
                }
                for p in self.peers
            ],
        }

    def save_state_dict(self) -> Dict[str, object]:
        """Serialización completa del motor social y sus modelos ToM para reanudación exacta."""
        return {
            "seed": int(self.seed),
            "total_interactions": int(self.total_interactions),
            "social_surprise_ema": float(self.social_surprise_ema),
            "peers": [
                {
                    "peer_id": p.peer_id,
                    "bias_profile": [float(x) for x in p.bias_profile],
                    "reliability": float(p.reliability),
                    "expected_action_by_regime": [
                        [float(x) for x in row] for row in p.expected_action_by_regime
                    ],
                    "expected_conf_by_regime": [float(x) for x in p.expected_conf_by_regime],
                    "tom_predicted_by_regime": [
                        [float(x) for x in row] for row in p.tom_predicted_by_regime
                    ],
                    "obs_count": int(p.obs_count),
                }
                for p in self.peers
            ],
        }

    @classmethod
    def load_state_dict(cls, data: Dict[str, object]) -> "SocialEgoFrictionEngine":
        """Restaura completamente el motor social y sus pares desde `save_state_dict()`."""
        raw_peers = list(data.get("peers", []))  # type: ignore[arg-type]
        engine = cls(seed=int(data.get("seed", 42)), n_peers=max(1, len(raw_peers)))
        engine.total_interactions = int(data.get("total_interactions", 0))
        engine.social_surprise_ema = float(data.get("social_surprise_ema", 0.25))
        if raw_peers:
            restored_peers: List[PeerObserverModel] = []
            for rp in raw_peers:
                d = dict(rp)  # type: ignore[arg-type]
                restored_peers.append(
                    PeerObserverModel(
                        peer_id=str(d["peer_id"]),
                        bias_profile=np.asarray(d["bias_profile"], dtype=np.float64),
                        reliability=float(d["reliability"]),
                        expected_action_by_regime=np.asarray(
                            d["expected_action_by_regime"], dtype=np.float64
                        ),
                        expected_conf_by_regime=np.asarray(
                            d["expected_conf_by_regime"], dtype=np.float64
                        ),
                        tom_predicted_by_regime=np.asarray(
                            d["tom_predicted_by_regime"], dtype=np.float64
                        ),
                        obs_count=int(d["obs_count"]),
                    )
                )
            engine.peers = restored_peers
        return engine
