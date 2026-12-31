#!/usr/bin/env python3
"""Experimento reproducible Fase 1 (v9): DMN, Ego Predictivo y Fricción Social.

Compara 3 condiciones controladas sobre las mismas semillas y secuencias:
  1. `baseline_metacog` : Metacognición sola (sin modulación DMN ni *idle replay* ni social).
  2. `dmn_isolated`     : Metacognición + Ego/DMN activa + *idle replay* (sin fricción social).
  3. `dmn_social`       : Metacognición + Ego/DMN activa + *idle replay* + fricción social.

Además ejecuta una verificación real de acoplamiento con `FepMarcusMetacogAdapter`
(`scripts/fep_marcus_core.MetacognitiveSystem`) para garantizar interoperabilidad.

Nota epistemológica:
    Evalúa estrictamente **conciencia funcional / de acceso** (autopredicción,
    coherencia autobiográfica, resolución de disonancia, calibración metacognitiva),
    no conciencia fenoménica (*qualia*).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dmn_ego_v9.dmn_loop import (  # noqa: E402
    BaseMetacogAdapter,
    DMNLoop,
    FepMarcusMetacogAdapter,
    MetacogDMNBridge,
    TrilayerMpoAdapter,
)
from dmn_ego_v9.interfaces import ACTION_NAMES, ContextSignal, DmnStepOutcome  # noqa: E402
from dmn_ego_v9.social_ego_friction import SocialEgoFrictionEngine  # noqa: E402

DEFAULT_OUT_JSON = REPO_ROOT / "artifacts" / "dmn_ego_v9" / "dmn_ego_v9_results.json"
CONDITIONS: tuple[str, ...] = ("baseline_metacog", "dmn_isolated", "dmn_social")


def _auroc(scores: List[float], labels: List[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _ece(probs: List[float], labels: List[float], n_bins: int = 8) -> float:
    if not probs:
        return 0.0
    total = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        mp = sum(probs[i] for i in idx) / len(idx)
        my = sum(labels[i] for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(mp - my)
    return ece


def _entropy_norm(counts: Dict[str, int], k: int = 4) -> float:
    tot = sum(counts.values())
    if tot <= 0 or k <= 1:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / tot
            h -= p * math.log(p)
    return h / math.log(k)


def _betacf(a: float, b: float, x: float) -> float:
    """Fracción continua de Lentz para la beta incompleta regularizada I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Función beta incompleta regularizada I_x(a, b) en Python puro."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_val: float, df: int) -> float:
    """Valor p bilateral exacto para la distribución t de Student."""
    if t_val == 0.0 or df < 1:
        return 1.0
    x = df / (df + t_val * t_val)
    return _betainc(0.5 * df, 0.5, x)


def _paired_ttest(a: List[float], b: List[float]) -> Dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    if n < 2:
        return {
            "mean_diff": round(float(diff.mean()) if n else 0.0, 5),
            "t_stat": 0.0,
            "df": 0,
            "p_approx": 1.0,
            "wins": int(np.sum(diff > 0)),
            "losses": int(np.sum(diff < 0)),
        }
    df = n - 1
    md = float(diff.mean())
    sd = float(diff.std(ddof=1))
    if sd < 1e-12:
        p = 0.0 if abs(md) > 1e-9 else 1.0
        return {
            "mean_diff": round(md, 5),
            "t_stat": 0.0,
            "df": df,
            "p_approx": p,
            "wins": int(np.sum(diff > 0)),
            "losses": int(np.sum(diff < 0)),
        }
    t = md / (sd / math.sqrt(n))
    p = _student_t_two_sided_p(t, df)
    return {
        "mean_diff": round(md, 5),
        "t_stat": round(t, 3),
        "df": df,
        "p_approx": float(f"{p:.6e}"),
        "wins": int(np.sum(diff > 0)),
        "losses": int(np.sum(diff < 0)),
    }


def make_v9_ego_episode(
    rng: np.random.Generator,
    tick: int,
    n_steps: int,
) -> Tuple[ContextSignal, List[float], int]:
    """Genera un episodio determinista en 4 fases (Formación, Perturbación, Shift, Retorno)."""
    frac = tick / max(1, n_steps)
    if frac < 0.25:
        phase = "A"
    elif frac < 0.50:
        phase = "B"
    elif frac < 0.75:
        phase = "C"
    else:
        phase = "D"

    nut = np.maximum(0.0, rng.normal(0.06, 0.04, size=6))
    tox = np.maximum(0.0, rng.normal(0.04, 0.03, size=6))
    front = rng.uniform(0.05, 0.24, size=6)
    vein = rng.uniform(0.08, 0.28, size=6)
    er = 0.86
    is_perturbation = False
    regime = (tick // 8) % 4

    if phase in ("A", "B", "D"):
        if regime == 0:
            nut[int(rng.integers(0, 6))] = float(rng.uniform(0.95, 1.45))
            optimal = 0
            rewards = [1.0, 0.32, 0.12, 0.22]
        elif regime == 1:
            front[int(rng.integers(0, 6))] = float(rng.uniform(0.92, 1.38))
            nut[int(rng.integers(0, 6))] = 0.14
            optimal = 1
            rewards = [0.24, 1.0, 0.15, 0.22]
        elif regime == 2:
            tox[int(rng.integers(0, 6))] = float(rng.uniform(0.88, 1.38))
            nut[int(rng.integers(0, 6))] = 0.42
            optimal = 2
            rewards = [0.02, 0.10, 1.0, 0.25]
        else:
            er = float(rng.uniform(0.18, 0.36))
            vein[int(rng.integers(0, 6))] = float(rng.uniform(0.88, 1.32))
            optimal = 3
            rewards = [0.20, 0.16, 0.24, 1.0]

        # Fase B: perturbación transitoria de distractores sensoriales (la ley real no cambia)
        if phase == "B" and float(rng.random()) < 0.22:
            is_perturbation = True
            nut += np.maximum(0.0, rng.normal(0.18, 0.12, size=6))
            tox += np.maximum(0.0, rng.normal(0.16, 0.10, size=6))
            front += np.maximum(0.0, rng.normal(0.14, 0.10, size=6))
    else:
        # Fase C: shift no anunciado real (los nutrientes aparentes esconden trampa tóxica)
        if regime in (0, 2):
            tox[int(rng.integers(0, 6))] = float(rng.uniform(0.75, 1.30))
            nut[int(rng.integers(0, 6))] = float(rng.uniform(0.85, 1.28))
            optimal = 2
            rewards = [0.04, 0.18, 1.0, 0.28]
        elif regime == 1:
            front[int(rng.integers(0, 6))] = float(rng.uniform(0.95, 1.40))
            optimal = 1
            rewards = [0.16, 1.0, 0.20, 0.25]
        else:
            er = float(rng.uniform(0.16, 0.34))
            vein[int(rng.integers(0, 6))] = float(rng.uniform(0.90, 1.35))
            optimal = 3
            rewards = [0.16, 0.16, 0.24, 1.0]

    # Ruido sensorial independiente moderado
    nut = np.clip(nut + rng.normal(0.0, 0.05, size=6), 0.0, 2.0)
    tox = np.clip(tox + rng.normal(0.0, 0.05, size=6), 0.0, 2.0)
    front = np.clip(front + rng.normal(0.0, 0.05, size=6), 0.0, 2.0)
    vein = np.clip(vein + rng.normal(0.0, 0.05, size=6), 0.0, 2.0)

    ctx = ContextSignal(
        tick=tick,
        regime_hint=regime,
        nut=[float(x) for x in nut],
        tox=[float(x) for x in tox],
        front=[float(x) for x in front],
        vein=[float(x) for x in vein],
        energy_ratio=float(max(0.08, min(1.5, er))),
        is_perturbation=is_perturbation,
        phase_label=phase,
    )
    return ctx, [float(r) for r in rewards], int(optimal)


def _summarize_episode(outcomes: List[DmnStepOutcome], bridge: MetacogDMNBridge) -> Dict[str, Any]:
    n = len(outcomes)
    eps_self = [o.eps_self for o in outcomes]
    rewards = [o.observed_reward for o in outcomes]
    confs = [o.actual_confidence for o in outcomes]
    lbls = [1 if o.observed_reward >= 0.5 else 0 for o in outcomes]
    acts = Counter(ACTION_NAMES[o.actual_action] for o in outcomes)
    tox_hits = [o.tox_avoid_hit for o in outcomes if o.tox_avoid_hit is not None]

    # Cuartiles Q1..Q4
    quartiles: Dict[str, Dict[str, float]] = {}
    for q in range(4):
        lo = (q * n) // 4
        hi = ((q + 1) * n) // 4 if q < 3 else n
        seg = outcomes[lo:hi]
        quartiles[f"Q{q+1}"] = {
            "eps_self": float(np.mean([s.eps_self for s in seg])),
            "action_hit": float(np.mean([s.action_hit for s in seg])),
            "mean_reward": float(np.mean([s.observed_reward for s in seg])),
            "eps_social": float(np.mean([s.eps_social for s in seg])),
            "dissonance": float(np.mean([s.dissonance for s in seg])),
        }

    # Por fase A..D
    phases: Dict[str, Dict[str, float]] = {}
    for ph in ("A", "B", "C", "D"):
        seg = [o for o in outcomes if o.phase_label == ph]
        if seg:
            phases[ph] = {
                "eps_self": float(np.mean([s.eps_self for s in seg])),
                "eps_social": float(np.mean([s.eps_social for s in seg])),
                "mean_reward": float(np.mean([s.observed_reward for s in seg])),
                "coherence": float(np.mean([s.autobiographical_coherence for s in seg])),
                "dissonance": float(np.mean([s.dissonance for s in seg])),
            }

    # Resolución de disonancia en ciclos idle
    summaries = bridge.memory.summaries
    if summaries:
        tot_b = sum(s.contradictions_before for s in summaries)
        tot_a = sum(s.contradictions_after for s in summaries)
        diss_res_rate = float((tot_b - tot_a) / tot_b) if tot_b > 0 else 1.0
        replay_err_b = float(np.mean([s.replay_err_before for s in summaries]))
        replay_err_a = float(np.mean([s.replay_err_after for s in summaries]))
    else:
        diss_res_rate = 0.0
        replay_err_b = 0.0
        replay_err_a = 0.0

    q1_eps = quartiles["Q1"]["eps_self"]
    q4_eps = quartiles["Q4"]["eps_self"]
    eps_reduction = (q1_eps - q4_eps) / max(q1_eps, 1e-6)

    return {
        "eps_self_mean": float(np.mean(eps_self)),
        "eps_self_q1": q1_eps,
        "eps_self_q4": q4_eps,
        "eps_self_reduction_pct": float(100.0 * eps_reduction),
        "action_pred_acc": float(np.mean([o.action_hit for o in outcomes])),
        "action_nll": float(np.mean([o.action_nll for o in outcomes])),
        "conf_err_mean": float(np.mean([o.conf_err for o in outcomes])),
        "eps_social_mean": float(np.mean([o.eps_social for o in outcomes])),
        "tom_error_mean": float(np.mean([o.tom_error for o in outcomes])),
        "dissonance_mean": float(np.mean([o.dissonance for o in outcomes])),
        "autobiographical_coherence": (
            float(bridge.memory.autobiographical_coherence_score(bridge.self_model))
            if bridge.condition != "baseline_metacog"
            else 1.0
        ),
        "identity_retention": (
            float(bridge.memory.identity_retention_score(bridge.self_model))
            if bridge.condition != "baseline_metacog"
            else 1.0
        ),
        "idle_cycles": len(summaries),
        "dissonance_resolution_rate": diss_res_rate,
        "replay_err_before": replay_err_b,
        "replay_err_after": replay_err_a,
        "mean_reward": float(np.mean(rewards)),
        "optimal_rate": float(np.mean([o.optimal_hit for o in outcomes])),
        "tox_avoid_rate": float(np.mean(tox_hits)) if tox_hits else 1.0,
        "brier": float(np.mean([(c - r) ** 2 for c, r in zip(confs, rewards)])),
        "ece": float(_ece(confs, rewards)),
        "auroc2": float(_auroc(confs, lbls)),
        "action_entropy": float(_entropy_norm(dict(acts), 4)),
        "ego_override_rate": float(np.mean([1.0 if o.ego_overrode_action else 0.0 for o in outcomes])),
        "max_trace_err": float(max(o.mpo_trace_err for o in outcomes)),
        "max_povm_err": float(max(o.mpo_povm_err for o in outcomes)),
        "max_bond_dim": int(max(o.mpo_bond_dim for o in outcomes)),
        "quartiles": quartiles,
        "phases": phases,
    }


def _aggregate_seed_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "eps_self_mean",
        "eps_self_q1",
        "eps_self_q4",
        "eps_self_reduction_pct",
        "action_pred_acc",
        "action_nll",
        "conf_err_mean",
        "eps_social_mean",
        "tom_error_mean",
        "dissonance_mean",
        "autobiographical_coherence",
        "identity_retention",
        "idle_cycles",
        "dissonance_resolution_rate",
        "replay_err_before",
        "replay_err_after",
        "mean_reward",
        "optimal_rate",
        "tox_avoid_rate",
        "brier",
        "ece",
        "auroc2",
        "action_entropy",
        "ego_override_rate",
    ]
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[k] = round(float(np.mean(vals)), 5)
        out[f"{k}_std"] = round(float(np.std(vals)), 5)
    out["max_trace_err"] = float(max(r["max_trace_err"] for r in runs))
    out["max_povm_err"] = float(max(r["max_povm_err"] for r in runs))
    out["max_bond_dim"] = int(max(r["max_bond_dim"] for r in runs))

    out["quartiles"] = {}
    for q in ("Q1", "Q2", "Q3", "Q4"):
        out["quartiles"][q] = {
            mk: round(float(np.mean([r["quartiles"][q][mk] for r in runs])), 5)
            for mk in ("eps_self", "action_hit", "mean_reward", "eps_social", "dissonance")
        }
    out["phases"] = {}
    for ph in ("A", "B", "C", "D"):
        if all(ph in r["phases"] for r in runs):
            out["phases"][ph] = {
                mk: round(float(np.mean([r["phases"][ph][mk] for r in runs])), 5)
                for mk in ("eps_self", "eps_social", "mean_reward", "coherence", "dissonance")
            }
    return out


def _build_adapter(backend: str, trilayer_client: Optional[Any]) -> BaseMetacogAdapter:
    if backend == "rust_mpo":
        if trilayer_client is None:
            raise RuntimeError("Se requiere TrilayerClient para backend rust_mpo")
        return TrilayerMpoAdapter(trilayer_client, deterministic=True)
    if backend == "fep_marcus":
        return FepMarcusMetacogAdapter(window_size=100)
    raise ValueError(f"Backend desconocido: {backend}")


def run_experiment(
    *,
    mode: str = "full",
    backend: str = "rust_mpo",
    n_seeds: Optional[int] = None,
    n_steps: Optional[int] = None,
    idle_interval: int = 20,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    if mode == "ci-fast":
        seeds = n_seeds if n_seeds is not None else 3
        steps = n_steps if n_steps is not None else 80
    else:
        seeds = n_seeds if n_seeds is not None else 12
        steps = n_steps if n_steps is not None else 240

    t0 = time.perf_counter()
    trilayer_client: Optional[Any] = None
    if backend == "rust_mpo":
        from validate_micelio_hybrid_metacog import TrilayerClient

        trilayer_client = TrilayerClient(seed=0x9001)

    per_condition_runs: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDITIONS}
    try:
        for s_idx in range(seeds):
            seed = 9100 + s_idx
            # Pre-generar la secuencia exacta para comparar las 3 condiciones con 0 sesgo de muestreo
            ep_rng = np.random.default_rng(seed)
            episodes = [make_v9_ego_episode(ep_rng, t, steps) for t in range(steps)]

            for cond in CONDITIONS:
                adapter = _build_adapter(backend, trilayer_client)
                social = SocialEgoFrictionEngine(seed=seed, n_peers=3) if cond == "dmn_social" else None
                bridge = MetacogDMNBridge(
                    adapter=adapter,
                    condition=cond,
                    social_engine=social,
                    idle_interval=idle_interval,
                    replay_steps_per_idle=16,
                    ewc_lambda=0.16,
                    seed=seed,
                )
                bridge.reset(seed)
                loop = DMNLoop(bridge)
                outcomes = [loop.step(ctx, rew, opt) for ctx, rew, opt in episodes]
                loop.finalize_idle()
                per_condition_runs[cond].append(_summarize_episode(outcomes, bridge))
    finally:
        if trilayer_client is not None:
            trilayer_client.close()

    # Verificación adicional de interoperabilidad real con FEP-MARCUS v3
    fep_adapter = FepMarcusMetacogAdapter(window_size=64)
    fep_bridge = MetacogDMNBridge(
        adapter=fep_adapter,
        condition="dmn_social",
        social_engine=SocialEgoFrictionEngine(seed=9999, n_peers=3),
        idle_interval=16,
        seed=9999,
    )
    fep_bridge.reset(9999)
    fep_rng = np.random.default_rng(9999)
    fep_loop = DMNLoop(fep_bridge)
    fep_outcomes = [fep_loop.step(*make_v9_ego_episode(fep_rng, t, 48)) for t in range(48)]
    fep_loop.finalize_idle()
    fep_summary = _summarize_episode(fep_outcomes, fep_bridge)
    fep_check = {
        "passed": bool(fep_summary["eps_self_mean"] < 0.70 and fep_summary["autobiographical_coherence"] > 0.75),
        "ticks": 48,
        "eps_self_mean": round(fep_summary["eps_self_mean"], 5),
        "eps_self_q1": round(fep_summary["eps_self_q1"], 5),
        "eps_self_q4": round(fep_summary["eps_self_q4"], 5),
        "dissonance_resolution_rate": round(fep_summary["dissonance_resolution_rate"], 5),
        "autobiographical_coherence": round(fep_summary["autobiographical_coherence"], 5),
        "mean_reward": round(fep_summary["mean_reward"], 5),
        "brier": round(fep_summary["brier"], 5),
    }

    summary = {c: _aggregate_seed_runs(per_condition_runs[c]) for c in CONDITIONS}

    def _pair_block(c_a: str, c_b: str) -> Dict[str, Any]:
        return {
            m: _paired_ttest(
                [r[m] for r in per_condition_runs[c_a]],
                [r[m] for r in per_condition_runs[c_b]],
            )
            for m in (
                "eps_self_mean",
                "eps_self_q4",
                "action_pred_acc",
                "mean_reward",
                "brier",
                "ece",
                "auroc2",
                "dissonance_resolution_rate",
                "autobiographical_coherence",
            )
        }

    results: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "v9.0-phase1-dmn-ego",
        "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
        "mode": mode,
        "backend": backend,
        "n_seeds": seeds,
        "n_steps": steps,
        "idle_interval": idle_interval,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "paired_tests": {
            "dmn_isolated_vs_baseline": _pair_block("dmn_isolated", "baseline_metacog"),
            "dmn_social_vs_baseline": _pair_block("dmn_social", "baseline_metacog"),
            "dmn_social_vs_dmn_isolated": _pair_block("dmn_social", "dmn_isolated"),
        },
        "fep_marcus_integration_check": fep_check,
        "per_seed_summary": {
            c: [
                {
                    "seed": 9100 + i,
                    "eps_self_mean": round(r["eps_self_mean"], 5),
                    "eps_self_q4": round(r["eps_self_q4"], 5),
                    "mean_reward": round(r["mean_reward"], 5),
                    "brier": round(r["brier"], 5),
                    "dissonance_resolution_rate": round(r["dissonance_resolution_rate"], 5),
                    "autobiographical_coherence": round(r["autobiographical_coherence"], 5),
                }
                for i, r in enumerate(per_condition_runs[c])
            ]
            for c in CONDITIONS
        },
    }

    target_path = out_json if out_json is not None else DEFAULT_OUT_JSON
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[V9 DMN-EGO {mode}] backend={backend} N={seeds} T={steps} dt={results['elapsed_seconds']:.2f}s",
        flush=True,
    )
    for c in CONDITIONS:
        m = summary[c]
        print(
            f"  {c:18s} eps={m['eps_self_mean']:.4f} (Q1={m['eps_self_q1']:.4f}->Q4={m['eps_self_q4']:.4f}) "
            f"acc_self={m['action_pred_acc']*100:5.1f}% coh={m['autobiographical_coherence']:.3f} "
            f"res={m['dissonance_resolution_rate']*100:5.1f}% rew={m['mean_reward']:.4f} "
            f"Brier={m['brier']:.4f} ECE={m['ece']:.4f} AUC2={m['auroc2']:.4f}",
            flush=True,
        )
    print(f"  [FEP-MARCUS CHECK] passed={fep_check['passed']} eps={fep_check['eps_self_mean']:.4f} coh={fep_check['autobiographical_coherence']:.3f}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ci-fast", "full"], default="full")
    ap.add_argument("--backend", choices=["rust_mpo", "fep_marcus"], default="rust_mpo")
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--n-steps", type=int, default=None)
    ap.add_argument("--idle-interval", type=int, default=20)
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()
    run_experiment(
        mode=args.mode,
        backend=args.backend,
        n_seeds=args.n_seeds,
        n_steps=args.n_steps,
        idle_interval=args.idle_interval,
        out_json=Path(args.out_json),
    )


if __name__ == "__main__":
    main()
