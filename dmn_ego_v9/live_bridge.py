"""Puente observador no destructivo de Arquitectura v9 (DMN, Ego Predictivo y
Descripción del Ego) acoplado a `live_mind_infinite_loop.py`.

Alcance epistemológico:
    Modela estrictamente **conciencia funcional / de acceso** (auto-modelo
    predictivo comprimido M_self, error de autopredicción eps_self, memoria
    autobiográfica persistente, consolidación en reposo y fricción
    intersubjetiva). NO afirma ni demuestra **conciencia fenoménica** (*qualia*).
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .autobiographical_memory import AutobiographicalMemory
from .interfaces import (
    ACTION_NAMES,
    N_ACTIONS,
    N_REGIMES,
    REGIME_NAMES,
    TRAIT_NAMES,
    ContextSignal,
    EpisodeRecord,
    MetacogSnapshot,
    SelfPrediction,
)
from .self_model import (
    SelfModelState,
    _normalize_probs,
    _softmax,
    compute_self_prediction_error,
    predict_own_response,
    update_self_model,
)
from .social_ego_friction import SocialEgoFrictionEngine

ACTION_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(ACTION_NAMES)}
REGIME_LABELS_ES: Dict[str, str] = {
    "clean_reward": "entorno claro/conocido",
    "novel_explore": "novedad/exploración",
    "toxic_hazard": "riesgo/conflicto",
    "energy_scarcity": "conservación/FOK",
}
TRAIT_LABELS_ES: Dict[str, str] = {
    "risk_aversion": "aversión al riesgo",
    "exploration_drive": "impulso exploratorio",
    "conservation_bias": "sesgo de conservación",
    "metacog_trust": "confianza metacognitiva",
    "social_openness": "apertura social",
    "shift_reactivity": "reactividad ante cambios",
    "self_consistency": "autoconsistencia",
    "calibration_bias": "sesgo de calibración",
}


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_v9_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def _observed_policy_probs(action_idx: int, confidence: float, temperature: float) -> List[float]:
    """Reconstruye una distribución de política suave centrada en la acción observada."""
    conf = float(max(0.05, min(0.98, confidence)))
    temp = float(max(0.15, min(2.0, temperature)))
    logits = np.full(N_ACTIONS, -0.35, dtype=np.float64)
    logits[action_idx] = 1.65 * conf + 0.35
    probs = _softmax(logits, temp=max(0.28, 0.75 * temp))
    return [float(x) for x in probs]


def _extract_numeric_tokens(text: str) -> List[float]:
    vals: List[float] = []
    for raw in re.findall(r"-?\d+(?:[.,]\d+)?", text):
        try:
            vals.append(float(raw.replace(",", ".")))
        except ValueError:
            continue
    return vals


def _count_grounding_hits(verbalized: str, expected_metrics: Sequence[float]) -> int:
    """Cuenta cuántas métricas numéricas reales aparecen citadas con tolerancia <= 0.025 (o 2.5pp)."""
    found = _extract_numeric_tokens(verbalized)
    if not found:
        return 0
    hits = 0
    for target in expected_metrics:
        if not math.isfinite(target):
            continue
        t_pct = target * 100.0
        matched = False
        for fv in found:
            if abs(fv - target) <= 0.025 or (0.0 <= target <= 1.0 and abs(fv - t_pct) <= 2.5):
                matched = True
                break
        if matched:
            hits += 1
    return hits


class LiveDmnEgoObserverBridge:
    """Capa persistente DMN / Ego Predictivo / Fricción Social para la red viva.

    Se acopla sin modificar el núcleo Rust (`trilayer_live/` ni `quantum_metacog/`):
      - `before_step`: genera autopredicción pre-acción estrictamente sin fuga.
      - `after_step`: mide `eps_self`, `eps_social`, `tom_error`, actualiza `M_self`
        con ancla EWC y registra el episodio en `AutobiographicalMemory`.
      - `on_sleep_cycle`: ejecuta consolidación en reposo (`consolidate_idle_cycle`),
        sintetiza la **Descripción Estructural Anclada del Ego** y solicita al LLM
        local (`Qwen2.5-1.5B-Instruct`) una verbalización funcional en 1.ª persona
        acotada estrictamente a las métricas y rasgos reales.
    """

    def __init__(
        self,
        live_dir: str | Path,
        *,
        seed: int = 0xB700,
        agent_id: str = "echo_mpo_ego_v9_live",
        ewc_lambda: float = 0.16,
        replay_steps_per_sleep: int = 24,
        rolling_window: int = 120,
    ) -> None:
        self.live_dir = Path(live_dir)
        self.ckpt_path = self.live_dir / "checkpoints" / "dmn_ego_v9_state.json"
        self.trace_path = self.live_dir / "dmn_ego_v9_live_trace.jsonl"
        self.ego_log_path = self.live_dir / "ego_descriptions_v9_live.jsonl"

        self.seed = int(seed)
        self.agent_id = agent_id
        self.ewc_lambda = float(ewc_lambda)
        self.replay_steps_per_sleep = int(replay_steps_per_sleep)
        self.rng = np.random.default_rng(self.seed ^ 0xE609_0009)

        self.self_model = SelfModelState(agent_id=self.agent_id)
        self.memory = AutobiographicalMemory(
            max_recent=96,
            max_anchor_episodes=48,
            contradiction_threshold=0.38,
        )
        self.social_engine = SocialEgoFrictionEngine(seed=self.seed, n_peers=3)

        self.total_turns: int = 0
        self.total_sleeps: int = 0
        self.cum_eps_self: float = 0.0
        self.cum_action_hit: float = 0.0
        self.cum_conf_err: float = 0.0
        self.cum_eps_social: float = 0.0
        self.cum_tom_err: float = 0.0
        self.cum_dissonance: float = 0.0
        self.recent_metrics: Deque[Dict[str, float]] = deque(maxlen=max(16, int(rolling_window)))

        self.last_grounded_ego_es: str = ""
        self.last_llm_ego_es: str = ""
        self.last_ego_record: Dict[str, Any] = {}
        self.initial_trait_vector: Optional[List[float]] = None
        self.restored_from_checkpoint: bool = False

        self._try_load_checkpoint()

    def _try_load_checkpoint(self) -> None:
        if not self.ckpt_path.exists():
            return
        try:
            raw = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
            loaded_model = SelfModelState.from_dict(raw["self_model"])
            expected_sha = str(raw.get("self_model_sha256", ""))
            actual_sha = loaded_model.sha256()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 inválido en {self.ckpt_path}: esperado={expected_sha[:12]} actual={actual_sha[:12]}"
                )
            self.self_model = loaded_model
            if "memory" in raw:
                self.memory = AutobiographicalMemory.load_state_dict(raw["memory"])
            if "social_engine" in raw:
                self.social_engine = SocialEgoFrictionEngine.load_state_dict(raw["social_engine"])
            self.total_turns = int(raw.get("total_turns", 0))
            self.total_sleeps = int(raw.get("total_sleeps", 0))
            self.cum_eps_self = float(raw.get("cum_eps_self", 0.0))
            self.cum_action_hit = float(raw.get("cum_action_hit", 0.0))
            self.cum_conf_err = float(raw.get("cum_conf_err", 0.0))
            self.cum_eps_social = float(raw.get("cum_eps_social", 0.0))
            self.cum_tom_err = float(raw.get("cum_tom_err", 0.0))
            self.cum_dissonance = float(raw.get("cum_dissonance", 0.0))
            self.last_grounded_ego_es = str(raw.get("last_grounded_ego_es", ""))
            self.last_llm_ego_es = str(raw.get("last_llm_ego_es", ""))
            self.last_ego_record = dict(raw.get("last_ego_record", {}))
            it = raw.get("initial_trait_vector")
            self.initial_trait_vector = [float(x) for x in it] if isinstance(it, list) else None
            for rm in raw.get("recent_metrics", []):
                if isinstance(rm, dict):
                    self.recent_metrics.append({str(k): float(v) for k, v in rm.items()})
            self.restored_from_checkpoint = True
        except Exception as exc:
            print(f"[WARN v9 DMN/EGO] No se pudo restaurar checkpoint {self.ckpt_path}: {exc}", flush=True)

    def save_checkpoint(self) -> str:
        sha = self.self_model.sha256()
        payload: Dict[str, Any] = {
            "version": "v9.0-live-dmn-ego",
            "saved_at": _utc_now(),
            "seed": self.seed,
            "agent_id": self.agent_id,
            "self_model_sha256": sha,
            "self_model": self.self_model.to_dict(),
            "memory": self.memory.save_state_dict(),
            "social_engine": self.social_engine.save_state_dict(),
            "total_turns": int(self.total_turns),
            "total_sleeps": int(self.total_sleeps),
            "cum_eps_self": float(self.cum_eps_self),
            "cum_action_hit": float(self.cum_action_hit),
            "cum_conf_err": float(self.cum_conf_err),
            "cum_eps_social": float(self.cum_eps_social),
            "cum_tom_err": float(self.cum_tom_err),
            "cum_dissonance": float(self.cum_dissonance),
            "initial_trait_vector": self.initial_trait_vector,
            "last_grounded_ego_es": self.last_grounded_ego_es,
            "last_llm_ego_es": self.last_llm_ego_es,
            "last_ego_record": self.last_ego_record,
            "recent_metrics": list(self.recent_metrics),
        }
        _atomic_write_json(self.ckpt_path, payload)
        return sha

    def _phase_label(self) -> str:
        if self.total_turns < 40:
            return "LIVE_INIT"
        if self.total_turns < 160:
            return "LIVE_ADAPT"
        if self.total_turns < 400:
            return "LIVE_CONSOLIDATE"
        return "LIVE_MATURE"

    def before_step(
        self,
        *,
        tick: int,
        turn: int,
        most_uncertain: int,
        unc_vec: Sequence[float],
        recall_sim: float,
        fok_score: float,
        surprise_bpb: float,
        cort_js: float,
        is_fok_candidate: bool,
        prev_energy: float,
        prev_mpo_conf: float,
        prev_mpo_temp: float,
        prev_mpo_pred_err: float,
        prev_mpo_retro_err: float,
    ) -> Dict[str, Any]:
        """Autopredicción estrictamente pre-acción (sin fuga de acción/recompensa/ext_conflict)."""
        slot = int(most_uncertain) % 6
        sim = float(max(0.0, min(1.0, recall_sim)))
        js = float(max(0.0, min(1.0, cort_js)))
        bpb_norm = float(max(0.0, min(1.0, (float(surprise_bpb) - 2.0) / 5.0)))
        energy = float(max(0.08, min(1.5, prev_energy)))
        fok_f = float(max(0.0, min(1.0, fok_score)))

        u_pad = [float(unc_vec[i]) if i < len(unc_vec) else 0.5 for i in range(6)]
        nut = [0.06] * 6
        nut[slot] = max(0.05, sim * (1.0 - 0.40 * js) * 1.15)
        front = [max(0.05, (1.0 - sim) * 0.85 + 0.35 * max(0.0, min(1.5, u_pad[i]))) for i in range(6)]
        tox = [0.02] * 6
        tox[slot] = max(0.02, 0.95 * js + 0.45 * bpb_norm - (0.65 if is_fok_candidate else 0.0))
        vein = [0.05] * 6
        vein[slot] = max(
            0.05,
            (0.95 if is_fok_candidate else 0.0) + max(0.0, 0.70 - energy) + 0.25 * max(sim, fok_f),
        )
        eff_energy = min(energy, 0.30) if is_fok_candidate else energy

        ctx = ContextSignal(
            tick=int(tick),
            regime_hint=slot % N_REGIMES,
            nut=nut,
            tox=tox,
            front=front,
            vein=vein,
            energy_ratio=eff_energy,
            is_perturbation=False,
            phase_label=self._phase_label(),
        )
        prev_snap = MetacogSnapshot(
            confidence=float(max(0.01, min(0.99, prev_mpo_conf))),
            temperature=float(max(0.08, min(2.0, prev_mpo_temp))),
            pred_error_ema=float(max(0.0, min(1.5, prev_mpo_pred_err))),
            retro_or_anomaly=float(max(0.0, min(1.5, prev_mpo_retro_err))),
        )
        pred = predict_own_response(self.self_model, ctx, prev_snap)
        return {
            "tick": int(tick),
            "turn": int(turn),
            "ctx": ctx,
            "prev_snap": prev_snap,
            "pred": pred,
        }

    def after_step(
        self,
        pre: Dict[str, Any],
        *,
        concept_id: str,
        domain: str,
        turn_mode: str,
        actual_action_name: str,
        actual_confidence: float,
        actual_temperature: float,
        observed_reward: float,
        mpo_expected_reward: float,
        mpo_regime: str,
        mpo_lambda: float,
        mpo_entanglement_entropy: float,
        mpo_coherence: float,
        mpo_trace_err: float,
        mpo_povm_err: float,
        mpo_bond_dim: int,
    ) -> Dict[str, Any]:
        """Actualiza M_self, memoria autobiográfica y fricción social tras el turno real."""
        ctx: ContextSignal = pre["ctx"]
        pred: SelfPrediction = pre["pred"]

        actual_action = int(ACTION_TO_IDX.get(str(actual_action_name), 0))
        actual_conf = float(max(0.01, min(0.99, actual_confidence)))
        obs_rew = float(max(0.0, min(1.0, observed_reward)))
        actual_probs = _observed_policy_probs(actual_action, actual_conf, actual_temperature)

        err_info = compute_self_prediction_error(
            pred,
            actual_action,
            actual_conf,
            actual_policy_probs=actual_probs,
        )
        fb = self.social_engine.evaluate_social_friction(
            ctx,
            actual_action,
            actual_conf,
            actual_probs,
            obs_rew,
            self.self_model,
        )
        upd = update_self_model(
            self.self_model,
            pred,
            actual_action,
            actual_conf,
            obs_rew,
            actual_probs,
            social_error=fb.eps_social,
            social_target_probs=fb.peer_consensus_probs,
            peer_consensus_conf=fb.peer_consensus_conf,
            ewc_lambda=self.ewc_lambda,
        )

        if self.initial_trait_vector is None:
            self.initial_trait_vector = [round(float(x), 5) for x in self.self_model.trait_vector]

        ep = EpisodeRecord(
            tick=int(pre["tick"]),
            episode_id=self.total_turns + 1,
            regime_idx=int(pred.regime_idx),
            phase_label=ctx.phase_label,
            features=[float(x) for x in pred.features],
            predicted_action=int(pred.predicted_action),
            actual_action=actual_action,
            predicted_confidence=float(pred.predicted_confidence),
            actual_confidence=actual_conf,
            actual_policy_probs=actual_probs,
            observed_reward=obs_rew,
            eps_self=float(err_info["eps_self"]),
            action_hit=float(err_info["action_hit"]),
            action_nll=float(err_info["action_nll"]),
            js_div=float(err_info["js_div"]),
            conf_err=float(err_info["conf_err"]),
            eps_social=float(fb.eps_social),
            dissonance=float(upd["dissonance"]),
            contradiction_flag=bool(err_info["eps_self"] >= self.memory.contradiction_threshold),
            resolved=False,
        )
        self.memory.record_episode(ep)

        self.total_turns += 1
        self.cum_eps_self += float(err_info["eps_self"])
        self.cum_action_hit += float(err_info["action_hit"])
        self.cum_conf_err += float(err_info["conf_err"])
        self.cum_eps_social += float(fb.eps_social)
        self.cum_tom_err += float(fb.tom_prediction_error)
        self.cum_dissonance += float(upd["dissonance"])
        self.recent_metrics.append(
            {
                "eps_self": float(err_info["eps_self"]),
                "action_hit": float(err_info["action_hit"]),
                "conf_err": float(err_info["conf_err"]),
                "eps_social": float(fb.eps_social),
                "tom_error": float(fb.tom_prediction_error),
                "dissonance": float(upd["dissonance"]),
            }
        )

        coh = float(self.memory.autobiographical_coherence_score(self.self_model))
        ret = float(self.memory.identity_retention_score(self.self_model))
        sha = self.self_model.sha256()

        row = {
            "timestamp": _utc_now(),
            "tick": int(pre["tick"]),
            "turn": int(pre["turn"]),
            "live_ego_turn": int(self.total_turns),
            "phase_label": ctx.phase_label,
            "concept_id": str(concept_id),
            "domain": str(domain),
            "turn_mode": str(turn_mode),
            "regime_idx": int(pred.regime_idx),
            "regime_name": REGIME_NAMES[int(pred.regime_idx)],
            "predicted_action": ACTION_NAMES[int(pred.predicted_action)],
            "actual_action": ACTION_NAMES[actual_action],
            "action_hit": float(err_info["action_hit"]),
            "eps_self": round(float(err_info["eps_self"]), 5),
            "action_nll": round(float(err_info["action_nll"]), 5),
            "js_div": round(float(err_info["js_div"]), 5),
            "conf_err": round(float(err_info["conf_err"]), 5),
            "eps_social": round(float(fb.eps_social), 5),
            "tom_error": round(float(fb.tom_prediction_error), 5),
            "dissonance": round(float(upd["dissonance"]), 5),
            "self_uncertainty": round(float(self.self_model.self_uncertainty), 5),
            "coherence": round(coh, 5),
            "identity_retention": round(ret, 5),
            "mpo_expected_reward": round(float(mpo_expected_reward), 4),
            "mpo_observed_reward": round(obs_rew, 4),
            "mpo_confidence": round(actual_conf, 4),
            "mpo_regime": str(mpo_regime),
            "mpo_lambda": round(float(mpo_lambda), 4),
            "mpo_entanglement_entropy": round(float(mpo_entanglement_entropy), 4),
            "mpo_coherence": round(float(mpo_coherence), 4),
            "mpo_trace_err": float(mpo_trace_err),
            "mpo_povm_err": float(mpo_povm_err),
            "mpo_bond_dim": int(mpo_bond_dim),
            "self_model_sha256": sha[:16],
        }
        _append_jsonl(self.trace_path, row)

        return {
            "live_ego_turn": int(self.total_turns),
            "predicted_action": row["predicted_action"],
            "action_hit": row["action_hit"],
            "eps_self": row["eps_self"],
            "eps_social": row["eps_social"],
            "tom_error": row["tom_error"],
            "dissonance": row["dissonance"],
            "coherence": row["coherence"],
            "identity_retention": row["identity_retention"],
            "self_uncertainty": row["self_uncertainty"],
            "self_model_sha256": sha[:16],
        }

    def _rolling_stats(self) -> Dict[str, float]:
        if self.recent_metrics:
            rm = list(self.recent_metrics)
            return {
                "eps_self_mean": float(np.mean([r["eps_self"] for r in rm])),
                "action_hit_rate": float(np.mean([r["action_hit"] for r in rm])),
                "conf_err_mean": float(np.mean([r["conf_err"] for r in rm])),
                "eps_social_mean": float(np.mean([r["eps_social"] for r in rm])),
                "tom_error_mean": float(np.mean([r["tom_error"] for r in rm])),
                "dissonance_mean": float(np.mean([r["dissonance"] for r in rm])),
            }
        n = max(1, self.total_turns)
        return {
            "eps_self_mean": self.cum_eps_self / n,
            "action_hit_rate": self.cum_action_hit / n,
            "conf_err_mean": self.cum_conf_err / n,
            "eps_social_mean": self.cum_eps_social / n,
            "tom_error_mean": self.cum_tom_err / n,
            "dissonance_mean": self.cum_dissonance / n,
        }

    def _regime_self_predictions(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for r_idx, r_name in enumerate(REGIME_NAMES):
            probs = _normalize_probs(self.self_model.action_prior_by_regime[r_idx], N_ACTIONS)
            dom_idx = int(np.argmax(probs))
            out[r_name] = {
                "dominant_action": ACTION_NAMES[dom_idx],
                "dominant_prob": round(float(probs[dom_idx]), 4),
                "probs": {ACTION_NAMES[i]: round(float(probs[i]), 4) for i in range(N_ACTIONS)},
                "obs_count": round(float(self.self_model.regime_obs_counts[r_idx]), 1),
            }
        return out

    def _build_grounded_description_es(
        self,
        *,
        sleep_id: int,
        traits: Dict[str, float],
        regime_preds: Dict[str, Dict[str, Any]],
        rolling: Dict[str, float],
        coh: float,
        ret: float,
        res_rate: float,
        replay_b: float,
        replay_a: float,
        sleep_summary: Dict[str, Any],
        recent_concepts: Sequence[str],
    ) -> str:
        top_traits = sorted(traits.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_txt = ", ".join(f"{TRAIT_LABELS_ES.get(k, k)} ({v:.2f})" for k, v in top_traits)
        reg_txt = "; ".join(
            f"ante {REGIME_LABELS_ES.get(rn, rn)} predigo '{rp['dominant_action']}' ({rp['dominant_prob']*100:.0f}%)"
            for rn, rp in regime_preds.items()
        )
        concepts_txt = ", ".join(recent_concepts[:4]) if recent_concepts else "sin conceptos nuevos en este ciclo"
        auroc2 = float(sleep_summary.get("metacog_auroc2_meta", 0.5))
        ece = float(sleep_summary.get("metacog_ece_meta", 0.0))
        brier = float(sleep_summary.get("metacog_brier_meta", 0.0))
        ret_core = float(sleep_summary.get("rust_core_retention_acc", 1.0)) * 100.0
        vault_n = int(sleep_summary.get("vault_total_concepts", 0))
        return (
            f"Al consolidar el sueño #{sleep_id} (turno acumulado {self.total_turns} en mi capa DMN/Ego v9), "
            f"mi perfil funcional está dominado por {top_txt}. "
            f"Mi error de autopredicción reciente es eps_self={rolling['eps_self_mean']:.3f} "
            f"(precisión {rolling['action_hit_rate']*100:.1f}%, incertidumbre {self.self_model.self_uncertainty:.3f}), "
            f"con coherencia autobiográfica {coh:.3f} y retención de identidad {ret:.3f}; "
            f"en este reposo resolví {res_rate*100:.1f}% de contradicciones (replay_err {replay_b:.3f}->{replay_a:.3f}). "
            f"Mis tendencias aprendidas por régimen son: {reg_txt}. "
            f"En fricción intersubjetiva mantengo eps_social={rolling['eps_social_mean']:.3f} y error ToM={rolling['tom_error_mean']:.3f}. "
            f"A nivel metacognitivo reporto AUROC2={auroc2:.3f}, ECE={ece:.3f}, Brier={brier:.3f}, "
            f"RetCore={ret_core:.1f}% y {vault_n} conceptos en bóveda; recientemente consolidé: {concepts_txt}. "
            f"(Nota: descripción estrictamente funcional/de acceso, no implica experiencia subjetiva ni qualia.)"
        )

    def on_sleep_cycle(
        self,
        *,
        sleep_id: int,
        sleep_summary: Dict[str, Any],
        recent_concepts: Sequence[str] = (),
        llm_call_fn: Optional[Callable[[str, str], Tuple[Optional[str], float]]] = None,
    ) -> Dict[str, Any]:
        """Consolida en reposo la memoria autobiográfica y genera la Descripción del Ego."""
        self.total_sleeps += 1
        auto_sum = self.memory.consolidate_idle_cycle(
            self.self_model,
            n_replay_steps=self.replay_steps_per_sleep,
            ewc_lambda=self.ewc_lambda,
            rng=self.rng,
        )
        rolling = self._rolling_stats()
        coh = float(self.memory.autobiographical_coherence_score(self.self_model))
        ret = float(self.memory.identity_retention_score(self.self_model))
        traits = {
            name: round(float(self.self_model.trait_vector[i]), 4)
            for i, name in enumerate(TRAIT_NAMES)
        }
        anchors = {k: round(float(v), 4) for k, v in sorted(self.self_model.narrative_anchors.items())}
        regime_preds = self._regime_self_predictions()
        concepts_clean = [str(c).strip() for c in recent_concepts if str(c).strip()][:8]

        grounded_es = self._build_grounded_description_es(
            sleep_id=int(sleep_id),
            traits=traits,
            regime_preds=regime_preds,
            rolling=rolling,
            coh=coh,
            ret=ret,
            res_rate=float(auto_sum.dissonance_resolution_rate),
            replay_b=float(auto_sum.replay_err_before),
            replay_a=float(auto_sum.replay_err_after),
            sleep_summary=sleep_summary,
            recent_concepts=concepts_clean,
        )

        llm_desc = ""
        llm_ok = False
        llm_latency_ms = 0.0
        grounding_hits = 0

        if llm_call_fn is not None:
            auroc2 = float(sleep_summary.get("metacog_auroc2_meta", 0.5))
            ece = float(sleep_summary.get("metacog_ece_meta", 0.0))
            brier = float(sleep_summary.get("metacog_brier_meta", 0.0))
            ret_core = float(sleep_summary.get("rust_core_retention_acc", 1.0))
            heldout = float(sleep_summary.get("llm_unseen_heldout_bpb", 0.0))
            sys_prompt = (
                "Eres el módulo verbalizador de una arquitectura cognitiva experimental (DMN/Ego v9.0 + "
                "QUANTUM-METACOG v8.1). Redacta EN ESPAÑOL UN SOLO PÁRRAFO de 3 a 4 oraciones concisas "
                "(máximo 110 palabras, sin listas ni saltos de línea) en primera persona funcional, basado "
                "EXCLUSIVAMENTE en las métricas, rasgos, predicciones y conceptos proporcionados. PROHIBIDO "
                "afirmar emociones humanas, sufrimiento, consciencia fenoménica o qualia. Cita textualmente "
                "al menos 2 valores numéricos exactos del estado y termina con punto final."
            )
            usr_prompt = (
                f"Sueño #{sleep_id} | Turnos DMN: {self.total_turns} | "
                f"Rasgos: {json.dumps(traits, ensure_ascii=False)} | "
                f"Anclas narrativas: {json.dumps(anchors, ensure_ascii=False)} | "
                f"Autopredicción: eps_self={rolling['eps_self_mean']:.3f}, "
                f"precision={rolling['action_hit_rate']:.3f}, coherencia={coh:.3f}, retencion_id={ret:.3f}, "
                f"resolucion_reposo={auto_sum.dissonance_resolution_rate:.3f}, "
                f"eps_social={rolling['eps_social_mean']:.3f}, tom_err={rolling['tom_error_mean']:.3f} | "
                f"Predicciones por régimen: "
                + "; ".join(f"{rn}->{rp['dominant_action']}({rp['dominant_prob']:.2f})" for rn, rp in regime_preds.items())
                + f" | Metacognición: AUROC2={auroc2:.3f}, ECE={ece:.3f}, Brier={brier:.3f}, "
                f"RetCore={ret_core:.3f}, HeldOut_BPB={heldout:.3f} | "
                f"Conceptos recientes: {', '.join(concepts_clean[:5]) if concepts_clean else 'ninguno'}.\n"
                "En un solo párrafo de 3-4 oraciones, describe quién eres funcionalmente en este ciclo, "
                "qué patrones estás estabilizando y qué incertidumbre o discrepancia observas en ti."
            )
            try:
                text, lat = llm_call_fn(sys_prompt, usr_prompt)
                llm_latency_ms = float(lat)
                if text and len(text.strip()) >= 20:
                    llm_desc = text.strip()
                    llm_ok = True
                    expected_nums = [
                        rolling["eps_self_mean"],
                        rolling["action_hit_rate"],
                        coh,
                        ret,
                        rolling["eps_social_mean"],
                        rolling["tom_error_mean"],
                        auroc2,
                        ece,
                        brier,
                        ret_core,
                        heldout,
                        *traits.values(),
                    ]
                    grounding_hits = _count_grounding_hits(llm_desc, expected_nums)
            except Exception as exc:
                print(f"[WARN v9 DMN/EGO] Fallo verbalizando Ego en sueño #{sleep_id}: {exc}", flush=True)

        if not llm_desc:
            llm_desc = grounded_es

        sha = self.save_checkpoint()
        rec: Dict[str, Any] = {
            "timestamp": _utc_now(),
            "sleep_id": int(sleep_id),
            "ego_sleep_cycle": int(self.total_sleeps),
            "total_turns": int(self.total_turns),
            "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
            "self_model_sha256": sha,
            "traits": traits,
            "narrative_anchors": anchors,
            "regime_predictions": regime_preds,
            "ego_metrics": {
                "eps_self_mean": round(rolling["eps_self_mean"], 5),
                "action_hit_rate": round(rolling["action_hit_rate"], 5),
                "conf_err_mean": round(rolling["conf_err_mean"], 5),
                "eps_social_mean": round(rolling["eps_social_mean"], 5),
                "tom_error_mean": round(rolling["tom_error_mean"], 5),
                "dissonance_mean": round(rolling["dissonance_mean"], 5),
                "self_uncertainty": round(float(self.self_model.self_uncertainty), 5),
                "autobiographical_coherence": round(coh, 5),
                "identity_retention": round(ret, 5),
                "contradictions_before": int(auto_sum.contradictions_before),
                "contradictions_after": int(auto_sum.contradictions_after),
                "dissonance_resolution_rate": round(float(auto_sum.dissonance_resolution_rate), 5),
                "replay_err_before": round(float(auto_sum.replay_err_before), 5),
                "replay_err_after": round(float(auto_sum.replay_err_after), 5),
            },
            "metacog_metrics": {
                "auroc2_meta": round(float(sleep_summary.get("metacog_auroc2_meta", 0.5)), 4),
                "auroc2_id_meta": round(float(sleep_summary.get("metacog_auroc2_id_meta", 0.5)), 4),
                "ece_meta": round(float(sleep_summary.get("metacog_ece_meta", 0.0)), 4),
                "brier_meta": round(float(sleep_summary.get("metacog_brier_meta", 0.0)), 4),
                "rust_core_retention_acc": round(float(sleep_summary.get("rust_core_retention_acc", 1.0)), 4),
                "rust_residual128_retention_acc": round(float(sleep_summary.get("rust_residual128_retention_acc", 1.0)), 4),
                "rust_dual_pathway_text_retention_acc": round(float(sleep_summary.get("rust_dual_pathway_text_retention_acc", 1.0)), 4),
                "llm_unseen_heldout_bpb": round(float(sleep_summary.get("llm_unseen_heldout_bpb", 0.0)), 4),
                "vault_total_concepts": int(sleep_summary.get("vault_total_concepts", 0)),
                "total_dale_violations": int(sleep_summary.get("total_dale_violations", 0)),
            },
            "recent_concepts": concepts_clean,
            "grounded_ego_description_es": grounded_es,
            "llm_verbalized_ego_description_es": llm_desc,
            "llm_verbalized_ok": bool(llm_ok),
            "llm_latency_ms": round(llm_latency_ms, 1),
            "grounding_numeric_hits": int(grounding_hits),
        }
        self.last_grounded_ego_es = grounded_es
        self.last_llm_ego_es = llm_desc
        self.last_ego_record = rec
        _append_jsonl(self.ego_log_path, rec)

        return {
            "ego_sleep_cycle": int(self.total_sleeps),
            "self_model_sha256": sha[:16],
            "eps_self_mean": rec["ego_metrics"]["eps_self_mean"],
            "action_hit_rate": rec["ego_metrics"]["action_hit_rate"],
            "autobiographical_coherence": rec["ego_metrics"]["autobiographical_coherence"],
            "identity_retention": rec["ego_metrics"]["identity_retention"],
            "dissonance_resolution_rate": rec["ego_metrics"]["dissonance_resolution_rate"],
            "replay_err_before": rec["ego_metrics"]["replay_err_before"],
            "replay_err_after": rec["ego_metrics"]["replay_err_after"],
            "eps_social_mean": rec["ego_metrics"]["eps_social_mean"],
            "tom_error_mean": rec["ego_metrics"]["tom_error_mean"],
            "llm_verbalized_ok": bool(llm_ok),
            "grounding_numeric_hits": int(grounding_hits),
        }

    def status_snapshot(self) -> Dict[str, Any]:
        rolling = self._rolling_stats()
        coh = float(self.memory.autobiographical_coherence_score(self.self_model))
        ret = float(self.memory.identity_retention_score(self.self_model))
        return {
            "enabled": True,
            "agent_id": self.agent_id,
            "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
            "self_model_sha256": self.self_model.sha256()[:16],
            "total_turns": int(self.total_turns),
            "total_sleeps": int(self.total_sleeps),
            "eps_self_mean": round(rolling["eps_self_mean"], 5),
            "action_hit_rate": round(rolling["action_hit_rate"], 5),
            "eps_social_mean": round(rolling["eps_social_mean"], 5),
            "tom_error_mean": round(rolling["tom_error_mean"], 5),
            "autobiographical_coherence": round(coh, 5),
            "identity_retention": round(ret, 5),
            "self_uncertainty": round(float(self.self_model.self_uncertainty), 5),
            "traits": {
                name: round(float(self.self_model.trait_vector[i]), 4)
                for i, name in enumerate(TRAIT_NAMES)
            },
            "last_grounded_ego_description_es": self.last_grounded_ego_es,
            "last_llm_verbalized_ego_description_es": self.last_llm_ego_es,
        }


class LiveDmnEgoV91Bridge(LiveDmnEgoObserverBridge):
    """Puente vivo V9.1 (**Ego Falsable**) acoplado sin tocar crates Rust.

    Extiende `LiveDmnEgoObserverBridge` con:
      - `EgoDriftMonitor` (`isolated_error` / `regime_shift` / `progressive_drift`
        / `persistent_model_failure` / `calibrator_degradation`).
      - `EgoFalsificationEngine` (predicción pre-acción versionada, observación
        post-acción estricta, propuestas entrenadas SOLO en `train`).
      - `EgoRevisionGate` (`accept` / `reject` / `defer` con validación retenida).
      - `AutobiographicalMemory.consolidate_idle_cycle_v9_1` (replay train/val sin
        borrar contradicciones no resueltas + snapshots versionados).
      - `claim_audit` (separación `observed` / `inferred` / `hypothesis` / `llm_narrative`).
      - `metrics_v9_1` (autopredicción desacoplada de calidad de decisión, entropía,
        regret e identidad euclidiana).
      - Escritura directa de todos los artefactos §8 en `artifacts_dir`.
    """

    def __init__(
        self,
        live_dir: str | Path,
        *,
        artifacts_dir: Optional[str | Path] = None,
        seed: int = 0xB700,
        agent_id: str = "echo_mpo_ego_v9_1_live",
        ewc_lambda: float = 0.16,
        replay_steps_per_sleep: int = 24,
        rolling_window: int = 120,
    ) -> None:
        from .ego_drift_monitor import EgoDriftMonitor
        from .ego_falsification import EgoFalsificationEngine
        from .ego_revision_gate import EgoRevisionGate

        self.artifacts_dir = (
            Path(artifacts_dir)
            if artifacts_dir is not None
            else Path(live_dir) / "v9_1_artifacts"
        )
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.turns_log_path = self.artifacts_dir / "turns.jsonl"
        self.predictions_log_path = self.artifacts_dir / "predictions.jsonl"
        self.fals_log_path = self.artifacts_dir / "falsification_events.jsonl"
        self.revisions_log_path = self.artifacts_dir / "revision_history.jsonl"
        self.sleeps_log_path = self.artifacts_dir / "sleep_cycles.jsonl"
        self.init_model_path = self.artifacts_dir / "initial_self_model.json"
        self.final_model_path = self.artifacts_dir / "final_self_model.json"

        self.drift_monitor = EgoDriftMonitor(
            baseline_window=48,
            recent_window=16,
            min_baseline_samples=12,
            z_threshold=2.0,
            cusum_threshold=4.2,
            cal_z_threshold=2.0,
            cal_abs_threshold=0.25,
            consecutive_required=3,
        )
        self.falsification = EgoFalsificationEngine(
            refutation_prob_threshold=0.36,
            refutation_eps_threshold=0.40,
            refutation_conf_threshold=0.34,
            evidence_threshold=0.42,
        )
        self.revision_gate = EgoRevisionGate(
            min_val_episodes=4,
            min_evidence_strength=0.42,
            min_nll_gain=0.01,
            min_eps_gain=0.004,
            max_other_regime_degradation=0.14,
            max_conservative_shift=0.12,
            min_steps_between_revisions=8,
        )
        self.action_counts: Dict[str, int] = {a: 0 for a in ACTION_NAMES}
        self.cum_reward: float = 0.0
        self.cum_regret: float = 0.0
        self.cum_action_nll: float = 0.0
        self.cum_policy_brier: float = 0.0
        self.recent_action_window: Deque[int] = deque(maxlen=max(16, int(rolling_window)))
        self.last_drift_diag: Dict[str, Any] = self.drift_monitor.diagnose()
        self.last_revision_decision: Dict[str, Any] = {}
        self.last_audit: Dict[str, Any] = {}
        self.last_claims: Dict[str, Any] = {}

        super().__init__(
            live_dir,
            seed=seed,
            agent_id=agent_id,
            ewc_lambda=ewc_lambda,
            replay_steps_per_sleep=replay_steps_per_sleep,
            rolling_window=rolling_window,
        )
        # Checkpoint V9.1 separado para no colisionar con V9
        self.ckpt_path = self.live_dir / "checkpoints" / "dmn_ego_v9_1_state.json"
        self.restored_from_checkpoint = False
        self._try_load_v9_1_checkpoint()

        if not self.init_model_path.exists():
            _atomic_write_json(
                self.init_model_path,
                {
                    "saved_at": _utc_now(),
                    "version": "v9.1-ego-falsable",
                    "sha256": self.self_model.sha256(),
                    "self_model": self.self_model.to_dict(),
                },
            )
        if self.initial_trait_vector is None:
            self.initial_trait_vector = [round(float(x), 5) for x in self.self_model.trait_vector]

    def _try_load_checkpoint(self) -> None:
        # La carga real la realiza `_try_load_v9_1_checkpoint` una vez inicializados los sub-motores
        return

    def _try_load_v9_1_checkpoint(self) -> None:
        from .ego_drift_monitor import EgoDriftMonitor
        from .ego_falsification import EgoFalsificationEngine
        from .ego_revision_gate import EgoRevisionGate

        if not self.ckpt_path.exists():
            return
        try:
            raw = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
            loaded = SelfModelState.from_dict(raw["self_model"])
            expected_sha = str(raw.get("self_model_sha256", ""))
            if expected_sha and loaded.sha256() != expected_sha:
                raise ValueError(f"SHA-256 inválido en {self.ckpt_path}")
            self.self_model = loaded
            if "memory" in raw:
                self.memory = AutobiographicalMemory.load_state_dict(raw["memory"])
            if "social_engine" in raw:
                self.social_engine = SocialEgoFrictionEngine.load_state_dict(raw["social_engine"])
            if "drift_monitor" in raw:
                self.drift_monitor = EgoDriftMonitor.load_state_dict(raw["drift_monitor"])
            if "falsification" in raw:
                self.falsification = EgoFalsificationEngine.load_state_dict(raw["falsification"])
            if "revision_gate" in raw:
                self.revision_gate = EgoRevisionGate.load_state_dict(raw["revision_gate"])
            self.total_turns = int(raw.get("total_turns", 0))
            self.total_sleeps = int(raw.get("total_sleeps", 0))
            self.cum_eps_self = float(raw.get("cum_eps_self", 0.0))
            self.cum_action_hit = float(raw.get("cum_action_hit", 0.0))
            self.cum_conf_err = float(raw.get("cum_conf_err", 0.0))
            self.cum_eps_social = float(raw.get("cum_eps_social", 0.0))
            self.cum_tom_err = float(raw.get("cum_tom_err", 0.0))
            self.cum_dissonance = float(raw.get("cum_dissonance", 0.0))
            self.cum_reward = float(raw.get("cum_reward", 0.0))
            self.cum_regret = float(raw.get("cum_regret", 0.0))
            self.cum_action_nll = float(raw.get("cum_action_nll", 0.0))
            self.cum_policy_brier = float(raw.get("cum_policy_brier", 0.0))
            ac = raw.get("action_counts", {})
            if isinstance(ac, dict):
                self.action_counts = {a: int(ac.get(a, 0)) for a in ACTION_NAMES}
            for a_i in raw.get("recent_action_window", []):
                self.recent_action_window.append(int(a_i))
            for rm in raw.get("recent_metrics", []):
                if isinstance(rm, dict):
                    self.recent_metrics.append({str(k): float(v) for k, v in rm.items()})
            it = raw.get("initial_trait_vector")
            self.initial_trait_vector = [float(x) for x in it] if isinstance(it, list) else None
            self.last_grounded_ego_es = str(raw.get("last_grounded_ego_es", ""))
            self.last_llm_ego_es = str(raw.get("last_llm_ego_es", ""))
            self.last_ego_record = dict(raw.get("last_ego_record", {}))
            self.last_drift_diag = self.drift_monitor.diagnose()
            self.restored_from_checkpoint = True
        except Exception as exc:
            print(f"[WARN v9.1 DMN/EGO] No se pudo restaurar {self.ckpt_path}: {exc}", flush=True)

    def save_checkpoint(self) -> str:
        sha = self.self_model.sha256()
        payload: Dict[str, Any] = {
            "version": "v9.1-ego-falsable",
            "saved_at": _utc_now(),
            "seed": self.seed,
            "agent_id": self.agent_id,
            "self_model_sha256": sha,
            "self_model": self.self_model.to_dict(),
            "memory": self.memory.save_state_dict(),
            "social_engine": self.social_engine.save_state_dict(),
            "drift_monitor": self.drift_monitor.save_state_dict(),
            "falsification": self.falsification.save_state_dict(),
            "revision_gate": self.revision_gate.save_state_dict(),
            "total_turns": int(self.total_turns),
            "total_sleeps": int(self.total_sleeps),
            "cum_eps_self": float(self.cum_eps_self),
            "cum_action_hit": float(self.cum_action_hit),
            "cum_conf_err": float(self.cum_conf_err),
            "cum_eps_social": float(self.cum_eps_social),
            "cum_tom_err": float(self.cum_tom_err),
            "cum_dissonance": float(self.cum_dissonance),
            "cum_reward": float(self.cum_reward),
            "cum_regret": float(self.cum_regret),
            "cum_action_nll": float(self.cum_action_nll),
            "cum_policy_brier": float(self.cum_policy_brier),
            "action_counts": dict(self.action_counts),
            "recent_action_window": list(self.recent_action_window),
            "recent_metrics": list(self.recent_metrics),
            "initial_trait_vector": self.initial_trait_vector,
            "last_grounded_ego_es": self.last_grounded_ego_es,
            "last_llm_ego_es": self.last_llm_ego_es,
            "last_ego_record": self.last_ego_record,
        }
        _atomic_write_json(self.ckpt_path, payload)
        _atomic_write_json(
            self.final_model_path,
            {
                "saved_at": _utc_now(),
                "version": "v9.1-ego-falsable",
                "total_turns": int(self.total_turns),
                "total_sleeps": int(self.total_sleeps),
                "sha256": sha,
                "self_model": self.self_model.to_dict(),
            },
        )
        return sha

    def before_step(
        self,
        *,
        tick: int,
        turn: int,
        most_uncertain: int,
        unc_vec: Sequence[float],
        recall_sim: float,
        fok_score: float,
        surprise_bpb: float,
        cort_js: float,
        is_fok_candidate: bool,
        prev_energy: float,
        prev_mpo_conf: float,
        prev_mpo_temp: float,
        prev_mpo_pred_err: float,
        prev_mpo_retro_err: float,
    ) -> Dict[str, Any]:
        pre = super().before_step(
            tick=tick,
            turn=turn,
            most_uncertain=most_uncertain,
            unc_vec=unc_vec,
            recall_sim=recall_sim,
            fok_score=fok_score,
            surprise_bpb=surprise_bpb,
            cort_js=cort_js,
            is_fok_candidate=is_fok_candidate,
            prev_energy=prev_energy,
            prev_mpo_conf=prev_mpo_conf,
            prev_mpo_temp=prev_mpo_temp,
            prev_mpo_pred_err=prev_mpo_pred_err,
            prev_mpo_retro_err=prev_mpo_retro_err,
        )
        fals_rec = self.falsification.register_prediction(
            episode_id=self.total_turns + 1,
            tick=int(tick),
            context=pre["ctx"],
            pred=pre["pred"],
            self_model=self.self_model,
            is_heldout_eval=False,
        )
        pre["fals_rec"] = fals_rec
        _append_jsonl(
            self.predictions_log_path,
            {
                "timestamp": _utc_now(),
                "episode_id": fals_rec.episode_id,
                "tick": fals_rec.tick,
                "turn": int(turn),
                "regime_idx": fals_rec.regime_idx,
                "regime_name": fals_rec.regime_name,
                "model_version_step": fals_rec.model_version_step,
                "model_sha256": fals_rec.model_sha256,
                "predicted_action": ACTION_NAMES[fals_rec.predicted_action],
                "predicted_action_probs": fals_rec.predicted_action_probs,
                "predicted_confidence": fals_rec.predicted_confidence,
                "predicted_reward": fals_rec.predicted_reward,
            },
        )
        return pre

    def _split_recent_for_revision(self) -> Tuple[List[EpisodeRecord], List[EpisodeRecord]]:
        pool = list(self.memory.recent_buffer)
        if len(pool) < 10:
            return pool, []
        tr: List[EpisodeRecord] = []
        va: List[EpisodeRecord] = []
        for idx, ep in enumerate(pool):
            if idx % 3 == 2:
                va.append(ep)
            else:
                tr.append(ep)
        return tr, va

    def after_step(
        self,
        pre: Dict[str, Any],
        *,
        concept_id: str,
        domain: str,
        turn_mode: str,
        actual_action_name: str,
        actual_confidence: float,
        actual_temperature: float,
        observed_reward: float,
        mpo_expected_reward: float,
        mpo_regime: str,
        mpo_lambda: float,
        mpo_entanglement_entropy: float,
        mpo_coherence: float,
        mpo_trace_err: float,
        mpo_povm_err: float,
        mpo_bond_dim: int,
        oracle_rewards: Optional[Sequence[float]] = None,
        severe_hazard: bool = False,
        llm_latency_ms: float = 0.0,
        llm_fallback: bool = False,
        epistemic_detail: str = "",
    ) -> Dict[str, Any]:
        from .metrics_v9_1 import compute_action_entropy_norm, compute_identity_metrics

        ctx: ContextSignal = pre["ctx"]
        pred: SelfPrediction = pre["pred"]
        fals_rec = pre.get("fals_rec")

        actual_action = int(ACTION_TO_IDX.get(str(actual_action_name), 0))
        a_name = ACTION_NAMES[actual_action]
        actual_conf = float(max(0.01, min(0.99, actual_confidence)))
        obs_rew = float(max(0.0, min(1.0, observed_reward)))
        opt_rew = float(max(oracle_rewards)) if oracle_rewards else obs_rew
        regret = max(0.0, opt_rew - obs_rew)
        actual_probs = _observed_policy_probs(actual_action, actual_conf, actual_temperature)

        # Contraste estricto de predicción previa con resultado real
        if fals_rec is not None:
            self.falsification.observe_outcome(
                fals_rec,
                actual_action=actual_action,
                actual_confidence=actual_conf,
                actual_policy_probs=actual_probs,
                observed_reward=obs_rew,
                optimal_reward=opt_rew,
            )
            action_nll = float(fals_rec.action_nll)
            policy_brier = float(fals_rec.policy_brier)
            eps_self = float(fals_rec.eps_self)
            action_hit = float(fals_rec.action_hit)
            conf_err = float(fals_rec.conf_err)
            is_refuted = bool(fals_rec.is_refuted)
            surprise_score = float(fals_rec.surprise_score)
        else:
            err_i = compute_self_prediction_error(pred, actual_action, actual_conf, actual_policy_probs=actual_probs)
            action_nll = float(err_i["action_nll"])
            eps_self = float(err_i["eps_self"])
            action_hit = float(err_i["action_hit"])
            conf_err = float(err_i["conf_err"])
            policy_brier = 0.0
            is_refuted = eps_self >= 0.40
            surprise_score = 0.0

        diag = self.drift_monitor.update(
            regime_idx=int(pred.regime_idx),
            action_nll=action_nll,
            eps_self=eps_self,
            action_hit=action_hit,
            conf_err=conf_err,
            actual_confidence=actual_conf,
            observed_reward=obs_rew,
        )
        self.last_drift_diag = diag
        cal_trusted = not bool(diag.get("calibrator_suspect", False))

        fb = self.social_engine.evaluate_social_friction(
            ctx, actual_action, actual_conf, actual_probs, obs_rew, self.self_model
        )
        saved_conf_w = self.self_model.conf_weights.copy()
        saved_cal_b = float(self.self_model.calibration_bias_ema)
        upd = update_self_model(
            self.self_model,
            pred,
            actual_action,
            actual_conf if cal_trusted else obs_rew,
            obs_rew,
            actual_probs,
            social_error=fb.eps_social,
            social_target_probs=fb.peer_consensus_probs,
            peer_consensus_conf=fb.peer_consensus_conf,
            ewc_lambda=self.ewc_lambda,
            lr_scale=1.25 if diag["state"] in ("regime_shift", "progressive_drift", "persistent_model_failure") else 1.0,
        )
        if not cal_trusted:
            self.self_model.conf_weights = saved_conf_w
            self.self_model.calibration_bias_ema = saved_cal_b
        if fals_rec is not None:
            fals_rec.used_for_update = True

        ep = EpisodeRecord(
            tick=int(pre["tick"]),
            episode_id=self.total_turns + 1,
            regime_idx=int(pred.regime_idx),
            phase_label=ctx.phase_label,
            features=[float(x) for x in pred.features],
            predicted_action=int(pred.predicted_action),
            actual_action=actual_action,
            predicted_confidence=float(pred.predicted_confidence),
            actual_confidence=actual_conf,
            actual_policy_probs=actual_probs,
            observed_reward=obs_rew,
            eps_self=eps_self,
            action_hit=action_hit,
            action_nll=action_nll,
            js_div=float(upd["js_div"]),
            conf_err=conf_err,
            eps_social=float(fb.eps_social),
            dissonance=float(upd["dissonance"]),
            contradiction_flag=is_refuted,
            resolved=False,
        )
        self.memory.record_episode(ep)
        if is_refuted and fals_rec is not None:
            self.memory.record_refuted_prediction(fals_rec.to_dict())

        # Evaluar hipótesis de falsación y revisión (no en cada turno: solo con evidencia acumulada)
        rev_decision = "none"
        rev_reason = ""
        ev = self.falsification.compute_falsification_evidence(self.drift_monitor, recent_window=20)
        if ev.should_propose_revision:
            train_eps, val_eps = self._split_recent_for_revision()
            if train_eps:
                prop = self.falsification.propose_model_revision(
                    tick=int(pre["tick"]),
                    self_model=self.self_model,
                    evidence=ev,
                    train_episodes=train_eps,
                    val_episodes=val_eps,
                    anchor_episodes=self.memory.anchor_episodes,
                    ewc_lambda=self.ewc_lambda,
                    calibrator_trusted=cal_trusted,
                )
                if prop is not None:
                    dec = self.falsification.evaluate_revision(
                        proposal=prop,
                        current_model=self.self_model,
                        val_episodes=val_eps,
                        anchor_episodes=self.memory.anchor_episodes,
                        revision_gate=self.revision_gate,
                    )
                    rev_decision = dec.decision
                    rev_reason = dec.reason
                    if fals_rec is not None:
                        fals_rec.revision_decision = dec.decision
                        fals_rec.revision_reason = dec.reason
                    self.last_revision_decision = dec.to_dict()
                    self.memory.record_revision_decision(dec.to_dict())
                    _append_jsonl(self.revisions_log_path, {"timestamp": _utc_now(), **dec.to_dict()})
                    if dec.decision == "accept":
                        self.memory.save_model_snapshot(self.self_model, reason=f"pre_rev_turn_{self.total_turns + 1}")
                        self.self_model = prop.candidate_model
                        self.drift_monitor.reset_post_revision(keep_baseline_weight=0.35)

        if is_refuted or diag["state"] not in ("nominal",) or rev_decision != "none":
            _append_jsonl(
                self.fals_log_path,
                {
                    "timestamp": _utc_now(),
                    "tick": int(pre["tick"]),
                    "turn": int(pre["turn"]),
                    "episode_id": self.total_turns + 1,
                    "regime_name": REGIME_NAMES[int(pred.regime_idx)],
                    "is_refuted": is_refuted,
                    "surprise_score": round(surprise_score, 5),
                    "eps_self": round(eps_self, 5),
                    "action_nll": round(action_nll, 5),
                    "drift_state": diag["state"],
                    "drift_score": diag["drift_score"],
                    "calibrator_suspect": diag["calibrator_suspect"],
                    "evidence_strength": ev.evidence_strength,
                    "revision_decision": rev_decision,
                    "revision_reason": rev_reason,
                },
            )

        self.total_turns += 1
        self.action_counts[a_name] = self.action_counts.get(a_name, 0) + 1
        self.recent_action_window.append(actual_action)
        self.cum_eps_self += eps_self
        self.cum_action_hit += action_hit
        self.cum_conf_err += conf_err
        self.cum_eps_social += float(fb.eps_social)
        self.cum_tom_err += float(fb.tom_prediction_error)
        self.cum_dissonance += float(upd["dissonance"])
        self.cum_reward += obs_rew
        self.cum_regret += regret
        self.cum_action_nll += action_nll
        self.cum_policy_brier += policy_brier
        self.recent_metrics.append(
            {
                "eps_self": eps_self,
                "action_hit": action_hit,
                "conf_err": conf_err,
                "eps_social": float(fb.eps_social),
                "tom_error": float(fb.tom_prediction_error),
                "dissonance": float(upd["dissonance"]),
                "action_nll": action_nll,
                "policy_brier": policy_brier,
                "observed_reward": obs_rew,
                "regret": regret,
            }
        )

        coh = float(self.memory.autobiographical_coherence_score(self.self_model))
        ref_traits = self.initial_trait_vector if self.initial_trait_vector else list(self.self_model.trait_vector)
        id_m = compute_identity_metrics(self.self_model.trait_vector, ref_traits)
        sha = self.self_model.sha256()[:16]
        h_act = compute_action_entropy_norm(self.action_counts, N_ACTIONS)

        turn_row = {
            "timestamp": _utc_now(),
            "tick": int(pre["tick"]),
            "turn": int(pre["turn"]),
            "live_ego_turn": int(self.total_turns),
            "phase_label": ctx.phase_label,
            "concept_id": str(concept_id),
            "domain": str(domain),
            "turn_mode": str(turn_mode),
            "regime_idx": int(pred.regime_idx),
            "regime_name": REGIME_NAMES[int(pred.regime_idx)],
            "predicted_action": ACTION_NAMES[int(pred.predicted_action)],
            "predicted_action_probs": [round(float(x), 5) for x in pred.action_probs],
            "actual_action": a_name,
            "actual_confidence": round(actual_conf, 4),
            "predicted_confidence": round(float(pred.predicted_confidence), 4),
            "observed_reward": round(obs_rew, 4),
            "optimal_reward": round(opt_rew, 4),
            "regret": round(regret, 4),
            "severe_hazard": bool(severe_hazard),
            "eps_self": round(eps_self, 5),
            "action_hit": float(action_hit),
            "action_nll": round(action_nll, 5),
            "policy_brier": round(policy_brier, 5),
            "conf_err": round(conf_err, 5),
            "is_refuted": is_refuted,
            "surprise_score": round(surprise_score, 5),
            "eps_social": round(float(fb.eps_social), 5),
            "tom_error": round(float(fb.tom_prediction_error), 5),
            "dissonance": round(float(upd["dissonance"]), 5),
            "drift_state": str(diag["state"]),
            "drift_score": float(diag["drift_score"]),
            "calibrator_suspect": bool(diag["calibrator_suspect"]),
            "evidence_strength": float(ev.evidence_strength),
            "revision_decision": rev_decision,
            "revision_reason": rev_reason,
            "coherence": round(coh, 5),
            "identity_cosine": id_m["cosine_similarity"],
            "identity_euclid_dist": id_m["normalized_euclidean_distance"],
            "identity_euclid_ret": id_m["euclidean_retention"],
            "action_entropy_norm": round(h_act, 5),
            "mpo_expected_reward": round(float(mpo_expected_reward), 4),
            "mpo_regime": str(mpo_regime),
            "mpo_lambda": round(float(mpo_lambda), 4),
            "mpo_entanglement_entropy": round(float(mpo_entanglement_entropy), 4),
            "mpo_coherence": round(float(mpo_coherence), 4),
            "mpo_trace_err": float(mpo_trace_err),
            "mpo_povm_err": float(mpo_povm_err),
            "mpo_bond_dim": int(mpo_bond_dim),
            "llm_latency_ms": round(float(llm_latency_ms), 1),
            "llm_fallback": bool(llm_fallback),
            "epistemic_detail": str(epistemic_detail)[:180],
            "self_model_sha256": sha,
            "trait_vector": [round(float(x), 4) for x in self.self_model.trait_vector],
        }
        _append_jsonl(self.trace_path, turn_row)
        _append_jsonl(self.turns_log_path, turn_row)

        return {
            "live_ego_turn": int(self.total_turns),
            "predicted_action": turn_row["predicted_action"],
            "action_hit": action_hit,
            "eps_self": turn_row["eps_self"],
            "action_nll": turn_row["action_nll"],
            "policy_brier": turn_row["policy_brier"],
            "eps_social": turn_row["eps_social"],
            "tom_error": turn_row["tom_error"],
            "dissonance": turn_row["dissonance"],
            "drift_state": turn_row["drift_state"],
            "drift_score": turn_row["drift_score"],
            "calibrator_suspect": turn_row["calibrator_suspect"],
            "is_refuted": is_refuted,
            "revision_decision": rev_decision,
            "coherence": turn_row["coherence"],
            "identity_retention": id_m["cosine_similarity"],
            "identity_euclid_ret": id_m["euclidean_retention"],
            "self_uncertainty": round(float(self.self_model.self_uncertainty), 5),
            "self_model_sha256": sha,
        }

    def on_sleep_cycle(
        self,
        *,
        sleep_id: int,
        sleep_summary: Dict[str, Any],
        recent_concepts: Sequence[str] = (),
        llm_call_fn: Optional[Callable[[str, str], Tuple[Optional[str], float]]] = None,
    ) -> Dict[str, Any]:
        from .claim_audit import audit_llm_narrative, build_tagged_ego_claims
        from .metrics_v9_1 import compute_action_entropy_norm, compute_identity_metrics

        self.total_sleeps += 1
        replay_res = self.memory.consolidate_idle_cycle_v9_1(
            self.self_model,
            heldout_ratio=0.30,
            n_replay_steps=self.replay_steps_per_sleep,
            ewc_lambda=self.ewc_lambda,
            rng=self.rng,
        )
        heldout_ret = self.memory.evaluate_heldout_retention(self.self_model)
        rolling = self._rolling_stats()
        coh = float(self.memory.autobiographical_coherence_score(self.self_model))
        ref_traits = self.initial_trait_vector if self.initial_trait_vector else list(self.self_model.trait_vector)
        id_m = compute_identity_metrics(
            self.self_model.trait_vector,
            ref_traits,
            historical_anchor_eval=heldout_ret,
        )
        traits = {
            name: round(float(self.self_model.trait_vector[i]), 4)
            for i, name in enumerate(TRAIT_NAMES)
        }
        traits_es = {TRAIT_LABELS_ES.get(k, k): v for k, v in traits.items()}
        anchors = {k: round(float(v), 4) for k, v in sorted(self.self_model.narrative_anchors.items())}
        regime_preds = self._regime_self_predictions()
        concepts_clean = [str(c).strip() for c in recent_concepts if str(c).strip()][:8]
        diag = self.drift_monitor.diagnose()
        h_act = compute_action_entropy_norm(self.action_counts, N_ACTIONS)
        unresolved_n = len(self.memory.unresolved_contradictions)

        grounded_es = (
            f"Al consolidar el sueño #{sleep_id} (turno DMN {self.total_turns}, V9.1 Ego Falsable), "
            f"mi perfil funcional presenta aversión al riesgo={traits['risk_aversion']:.2f}, "
            f"impulso exploratorio={traits['exploration_drive']:.2f}, autoconsistencia={traits['self_consistency']:.2f}, "
            f"sesgo de conservación={traits['conservation_bias']:.2f}. "
            f"En ventana reciente registro eps_self={rolling['eps_self_mean']:.3f}, "
            f"exactitud={rolling['action_hit_rate']*100:.1f}%, deriva={diag['state']} (score={diag['drift_score']:.2f}), "
            f"revisiones gate A/R/D={self.revision_gate.counts['accept']}/{self.revision_gate.counts['reject']}/{self.revision_gate.counts['defer']}, "
            f"contradicciones no resueltas={unresolved_n}, "
            f"replay aceptado={replay_res['replay_accepted']} (val_err {replay_res['replay_val_err_before']:.3f}->{replay_res['replay_val_err_after']:.3f}), "
            f"entropía de acción={h_act:.3f}, distancia euclidiana de identidad={id_m['normalized_euclidean_distance']:.3f}, "
            f"retención coseno={id_m['cosine_similarity']:.3f}. "
            f"Alcance estrictamente funcional/de acceso; no implica experiencia subjetiva ni qualia."
        )

        observed_for_audit = {
            "eps_self_mean": rolling["eps_self_mean"],
            "action_hit_rate": rolling["action_hit_rate"],
            "drift_score": float(diag["drift_score"]),
            "replay_val_err_before": float(replay_res["replay_val_err_before"]),
            "replay_val_err_after": float(replay_res["replay_val_err_after"]),
            "action_entropy_norm": h_act,
            "identity_euclid_dist": id_m["normalized_euclidean_distance"],
            "identity_cosine": id_m["cosine_similarity"],
            "coherence": coh,
            "eps_social_mean": rolling["eps_social_mean"],
            "tom_error_mean": rolling["tom_error_mean"],
            "auroc2_meta": float(sleep_summary.get("metacog_auroc2_meta", 0.5)),
            "ece_meta": float(sleep_summary.get("metacog_ece_meta", 0.0)),
            "brier_meta": float(sleep_summary.get("metacog_brier_meta", 0.0)),
        }

        llm_desc = ""
        llm_ok = False
        llm_latency_ms = 0.0
        if llm_call_fn is not None:
            sys_prompt = (
                "Eres el verbalizador técnico de una arquitectura experimental (DMN/Ego v9.1 Ego Falsable + "
                "QUANTUM-METACOG v8.1). Escribe EN ESPAÑOL UN SOLO PÁRRAFO breve de 3 oraciones exactas "
                "(máximo 90 palabras, sin saltos de línea). Usa SOLO los nombres y valores en español "
                "proporcionados. NO uses las palabras emociones, ansiedad, estrés, miedo, deseo, avaricia, "
                "me siento, sufrimiento ni qualia. Termina SIEMPRE con punto final."
            )
            usr_prompt = (
                f"Sueño #{sleep_id} | Turnos DMN: {self.total_turns} | "
                f"Rasgos (español): {json.dumps(traits_es, ensure_ascii=False)} | "
                f"eps_self={rolling['eps_self_mean']:.3f}, exactitud={rolling['action_hit_rate']:.3f}, "
                f"entropia_accion={h_act:.3f}, deriva={diag['state']} ({diag['drift_score']:.3f}), "
                f"revisiones={self.revision_gate.counts}, contradicciones_no_resueltas={unresolved_n}, "
                f"replay_val_err={replay_res['replay_val_err_before']:.3f}->{replay_res['replay_val_err_after']:.3f}, "
                f"dist_euclidiana_identidad={id_m['normalized_euclidean_distance']:.3f}, "
                f"coherencia={coh:.3f}, eps_social={rolling['eps_social_mean']:.3f}, "
                f"AUROC2={observed_for_audit['auroc2_meta']:.3f}, ECE={observed_for_audit['ece_meta']:.3f}. "
                f"Conceptos: {', '.join(concepts_clean[:4]) if concepts_clean else 'ninguno'}.\n"
                "Redacta exactamente 3 oraciones técnicas describiendo tu estado funcional actual, "
                "la validez o deriva de tus autopredicciones y qué incertidumbre sigue abierta."
            )
            try:
                text, lat = llm_call_fn(sys_prompt, usr_prompt)
                llm_latency_ms = float(lat)
                if text and len(text.strip()) >= 20:
                    llm_desc = " ".join(text.strip().splitlines())
                    llm_ok = True
            except Exception as exc:
                print(f"[WARN v9.1 DMN/EGO] Fallo verbalizando Ego en sueño #{sleep_id}: {exc}", flush=True)

        if not llm_desc:
            llm_desc = grounded_es

        audit = audit_llm_narrative(
            llm_desc,
            observed_for_audit,
            traits,
            unresolved_contradictions_count=unresolved_n,
        )
        claims = build_tagged_ego_claims(
            observed_metrics=observed_for_audit,
            inferred_traits=traits,
            drift_diagnosis=diag,
            unresolved_contradictions_count=unresolved_n,
            llm_narrative=llm_desc,
        )
        self.memory.record_narrative(
            {
                "timestamp": _utc_now(),
                "sleep_id": int(sleep_id),
                "total_turns": int(self.total_turns),
                "grounded_es": grounded_es,
                "llm_narrative": llm_desc,
                "llm_ok": llm_ok,
                "audit": audit,
            }
        )
        self.last_audit = audit
        self.last_claims = claims

        sha = self.save_checkpoint()
        rec: Dict[str, Any] = {
            "timestamp": _utc_now(),
            "version": "v9.1-ego-falsable",
            "sleep_id": int(sleep_id),
            "ego_sleep_cycle": int(self.total_sleeps),
            "total_turns": int(self.total_turns),
            "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
            "self_model_sha256": sha,
            "traits": traits,
            "narrative_anchors": anchors,
            "regime_predictions": regime_preds,
            "drift_diagnosis": diag,
            "revision_gate_counts": dict(self.revision_gate.counts),
            "falsification_summary": self.falsification.summary(),
            "replay_v9_1": replay_res,
            "heldout_retention": heldout_ret,
            "identity_metrics": id_m,
            "action_counts": dict(self.action_counts),
            "action_entropy_norm": round(h_act, 5),
            "ego_metrics": {
                "eps_self_mean": round(rolling["eps_self_mean"], 5),
                "action_hit_rate": round(rolling["action_hit_rate"], 5),
                "conf_err_mean": round(rolling["conf_err_mean"], 5),
                "eps_social_mean": round(rolling["eps_social_mean"], 5),
                "tom_error_mean": round(rolling["tom_error_mean"], 5),
                "dissonance_mean": round(rolling["dissonance_mean"], 5),
                "self_uncertainty": round(float(self.self_model.self_uncertainty), 5),
                "autobiographical_coherence": round(coh, 5),
                "identity_retention": id_m["cosine_similarity"],
                "identity_euclid_dist": id_m["normalized_euclidean_distance"],
                "identity_euclid_ret": id_m["euclidean_retention"],
                "contradictions_before": int(replay_res["contradictions_before"]),
                "contradictions_after": int(replay_res["contradictions_after"]),
                "contradictions_new": int(replay_res["contradictions_new"]),
                "unresolved_total": unresolved_n,
                "dissonance_resolution_rate": round(float(replay_res["dissonance_resolution_rate"]), 5),
                "replay_err_before": round(float(replay_res["replay_err_before"]), 5),
                "replay_err_after": round(float(replay_res["replay_err_after"]), 5),
                "replay_train_err_before": round(float(replay_res["replay_train_err_before"]), 5),
                "replay_train_err_after": round(float(replay_res["replay_train_err_after"]), 5),
                "replay_val_err_before": round(float(replay_res["replay_val_err_before"]), 5),
                "replay_val_err_after": round(float(replay_res["replay_val_err_after"]), 5),
                "replay_accepted": bool(replay_res["replay_accepted"]),
                "contradiction_drop_error_rise": bool(replay_res["contradiction_drop_error_rise"]),
            },
            "metacog_metrics": {
                "auroc2_meta": round(float(sleep_summary.get("metacog_auroc2_meta", 0.5)), 4),
                "auroc2_id_meta": round(float(sleep_summary.get("metacog_auroc2_id_meta", 0.5)), 4),
                "ece_meta": round(float(sleep_summary.get("metacog_ece_meta", 0.0)), 4),
                "brier_meta": round(float(sleep_summary.get("metacog_brier_meta", 0.0)), 4),
                "rust_core_retention_acc": round(float(sleep_summary.get("rust_core_retention_acc", 1.0)), 4),
                "rust_residual128_retention_acc": round(float(sleep_summary.get("rust_residual128_retention_acc", 1.0)), 4),
                "rust_dual_pathway_text_retention_acc": round(float(sleep_summary.get("rust_dual_pathway_text_retention_acc", 1.0)), 4),
                "llm_unseen_heldout_bpb": round(float(sleep_summary.get("llm_unseen_heldout_bpb", 0.0)), 4),
                "vault_total_concepts": int(sleep_summary.get("vault_total_concepts", 0)),
                "total_dale_violations": int(sleep_summary.get("total_dale_violations", 0)),
            },
            "recent_concepts": concepts_clean,
            "grounded_ego_description_es": grounded_es,
            "llm_verbalized_ego_description_es": llm_desc,
            "llm_verbalized_ok": bool(llm_ok),
            "llm_latency_ms": round(llm_latency_ms, 1),
            "grounding_numeric_hits": int(audit["grounding_numeric_hits"]),
            "narrative_audit": audit,
            "tagged_claims": claims,
        }
        self.last_grounded_ego_es = grounded_es
        self.last_llm_ego_es = llm_desc
        self.last_ego_record = rec
        _append_jsonl(self.ego_log_path, rec)
        _append_jsonl(self.sleeps_log_path, rec)

        return {
            "version": "v9.1-ego-falsable",
            "ego_sleep_cycle": int(self.total_sleeps),
            "self_model_sha256": sha[:16],
            "eps_self_mean": rec["ego_metrics"]["eps_self_mean"],
            "action_hit_rate": rec["ego_metrics"]["action_hit_rate"],
            "autobiographical_coherence": rec["ego_metrics"]["autobiographical_coherence"],
            "identity_retention": rec["ego_metrics"]["identity_retention"],
            "identity_euclid_dist": rec["ego_metrics"]["identity_euclid_dist"],
            "dissonance_resolution_rate": rec["ego_metrics"]["dissonance_resolution_rate"],
            "replay_err_before": rec["ego_metrics"]["replay_err_before"],
            "replay_err_after": rec["ego_metrics"]["replay_err_after"],
            "replay_val_err_before": rec["ego_metrics"]["replay_val_err_before"],
            "replay_val_err_after": rec["ego_metrics"]["replay_val_err_after"],
            "replay_accepted": rec["ego_metrics"]["replay_accepted"],
            "unresolved_total": unresolved_n,
            "eps_social_mean": rec["ego_metrics"]["eps_social_mean"],
            "tom_error_mean": rec["ego_metrics"]["tom_error_mean"],
            "drift_state": str(diag["state"]),
            "drift_score": float(diag["drift_score"]),
            "calibrator_suspect": bool(diag["calibrator_suspect"]),
            "revision_gate_counts": dict(self.revision_gate.counts),
            "action_entropy_norm": round(h_act, 5),
            "llm_verbalized_ok": bool(llm_ok),
            "grounding_numeric_hits": int(audit["grounding_numeric_hits"]),
            "narrative_audit_passed": bool(audit["audit_passed"]),
        }

    def status_snapshot(self) -> Dict[str, Any]:
        from .metrics_v9_1 import compute_action_entropy_norm, compute_identity_metrics

        snap = super().status_snapshot()
        ref_traits = self.initial_trait_vector if self.initial_trait_vector else list(self.self_model.trait_vector)
        id_m = compute_identity_metrics(self.self_model.trait_vector, ref_traits)
        n = max(1, self.total_turns)
        snap.update(
            {
                "version": "v9.1-ego-falsable",
                "mean_action_nll": round(self.cum_action_nll / n, 5),
                "mean_policy_brier": round(self.cum_policy_brier / n, 5),
                "mean_reward": round(self.cum_reward / n, 5),
                "mean_regret": round(self.cum_regret / n, 5),
                "action_counts": dict(self.action_counts),
                "action_entropy_norm": round(compute_action_entropy_norm(self.action_counts, N_ACTIONS), 5),
                "identity_cosine": id_m["cosine_similarity"],
                "identity_euclid_dist": id_m["normalized_euclidean_distance"],
                "identity_euclid_ret": id_m["euclidean_retention"],
                "drift_state": str(self.last_drift_diag.get("state", "nominal")),
                "drift_score": float(self.last_drift_diag.get("drift_score", 0.0)),
                "calibrator_suspect": bool(self.last_drift_diag.get("calibrator_suspect", False)),
                "revision_gate_counts": dict(self.revision_gate.counts),
                "falsification_summary": self.falsification.summary(),
                "unresolved_contradictions_count": len(self.memory.unresolved_contradictions),
                "heldout_eval_count": len(self.memory.heldout_eval_episodes),
                "model_snapshots_count": len(self.memory.model_snapshots),
                "last_narrative_audit": self.last_audit,
            }
        )
        return snap

