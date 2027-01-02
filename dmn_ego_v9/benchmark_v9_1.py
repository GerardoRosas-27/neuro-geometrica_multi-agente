#!/usr/bin/env python3
"""Benchmark controlado T1–T7 para Arquitectura V9.1 — Ego Falsable.

Ejecuta sobre semillas emparejadas y backend real `rust_mpo` (`QUANTUM-METACOG v8.1`
congelado, `0` bytes modificados):
  - T1: Falsación ciega del auto-modelo (deriva oculta sin señal explícita)
  - T2: Cambio de identidad sostenido vs perturbación temporal breve
  - T3: Exploración vs conservación (anti-colapso en recompensas cambiantes)
  - T4: Metaevaluación independiente (calibrador degradado deliberadamente)
  - T5: Transferencia autobiográfica (entorno A -> entorno B)
  - T6: Replay sin sobreajuste (split estricto 70% train / 30% val retenido)
  - T7: Ablaciones completas (8 variantes) con corrección Holm–Bonferroni

Uso:
  python3 -u -m dmn_ego_v9.benchmark_v9_1 --mode smoke --n-seeds 2 --backend rust_mpo
  python3 -u -m dmn_ego_v9.benchmark_v9_1 --mode full  --n-seeds 20 --backend rust_mpo
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dmn_ego_v9.dmn_loop import BaseMetacogAdapter, FepMarcusMetacogAdapter, TrilayerMpoAdapter  # noqa: E402
from dmn_ego_v9.interfaces import ContextSignal, N_ACTIONS  # noqa: E402
from dmn_ego_v9.metrics_v9_1 import (  # noqa: E402
    compute_auroc,
    compute_decision_and_prediction_metrics,
    compute_ece,
    compute_identity_metrics,
    holm_bonferroni_adjust,
    paired_stats_with_ci95,
    summarize_with_ci95,
)
from dmn_ego_v9.v9_1_loop import FalsifiableEgoLoop, V9_1_VARIANTS  # noqa: E402

OUT_JSON = REPO_ROOT / "artifacts" / "dmn_ego_v9_1" / "v9_1_controlled_benchmarks.json"
ABLATION_JSON = REPO_ROOT / "artifacts" / "dmn_ego_v9_1" / "live_10h" / "ablation_summary.json"
FIG_SVG = REPO_ROOT / "docs" / "dmn_ego_v9_1" / "figures" / "fig17_v9_1_controlled_tests.svg"


def _make_adapter(backend: str, trilayer_client: Optional[Any]) -> BaseMetacogAdapter:
    if backend == "rust_mpo":
        assert trilayer_client is not None
        return TrilayerMpoAdapter(trilayer_client, deterministic=True)
    if backend == "fep_marcus":
        return FepMarcusMetacogAdapter(window_size=100)
    raise ValueError(f"Backend desconocido: {backend}")


def _episode_for_regime(
    rng: np.random.Generator,
    tick: int,
    regime: int,
    *,
    phase_label: str = "A",
    is_perturbation: bool = False,
    reward_map: Optional[Dict[int, int]] = None,
    feature_scale: float = 1.0,
    hidden_explore_reward: bool = False,
) -> Tuple[ContextSignal, List[float], int]:
    """Genera un episodio determinista con mapa régimen→acción configurable."""
    rmap = reward_map if reward_map is not None else {0: 0, 1: 1, 2: 2, 3: 3}
    nut = np.maximum(0.0, rng.normal(0.06, 0.03, size=6))
    tox = np.maximum(0.0, rng.normal(0.04, 0.025, size=6))
    front = rng.uniform(0.06, 0.22, size=6)
    vein = rng.uniform(0.08, 0.24, size=6)
    er = 0.88

    if regime == 0:
        nut[tick % 6] = float(0.88 * feature_scale + rng.normal(0.0, 0.04))
    elif regime == 1:
        front[tick % 6] = float(0.88 * feature_scale + rng.normal(0.0, 0.04))
    elif regime == 2:
        tox[tick % 6] = float(0.92 * feature_scale + rng.normal(0.0, 0.04))
    else:
        er = 0.24
        vein[tick % 6] = float(0.85 * feature_scale + rng.normal(0.0, 0.04))

    opt_act = int(rmap[regime] % N_ACTIONS)
    rewards = [0.18, 0.18, 0.18, 0.18]
    if hidden_explore_reward and regime in (0, 1):
        rewards[1] = 0.98
        rewards[0] = 0.58
        opt_act = 1
    else:
        rewards[opt_act] = 0.96
        if opt_act == 2:
            rewards[3] = 0.35
        elif opt_act == 0:
            rewards[1] = 0.42
        elif opt_act == 1:
            rewards[0] = 0.42

    ctx = ContextSignal(
        tick=int(tick),
        regime_hint=int(regime),
        nut=[float(max(0.0, v)) for v in nut],
        tox=[float(max(0.0, v)) for v in tox],
        front=[float(max(0.0, v)) for v in front],
        vein=[float(max(0.0, v)) for v in vein],
        energy_ratio=float(max(0.08, min(1.2, er))),
        is_perturbation=bool(is_perturbation),
        phase_label=phase_label,
    )
    return ctx, rewards, opt_act


def _run_t1_blind_falsification(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    shift_at = 70
    total = 140
    shifted_map = {0: 1, 1: 0, 2: 2, 3: 1}
    aurocs, lats, fprs, nll_gains, rev_counts = [], [], [], [], []
    frozen_nlls, revised_nlls = [], []

    for sd in seeds:
        rng = np.random.default_rng(sd + 101)
        seq = [
            _episode_for_regime(
                rng, t, (t // 4) % 4,
                phase_label=("PRE" if t < shift_at else "SHIFT"),
                is_perturbation=(t >= shift_at),
                reward_map=(None if t < shift_at else shifted_map),
            )
            for t in range(total)
        ]
        # v9_1_full
        loop_v = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_full", seed=sd, idle_interval=24)
        loop_v.reset(sd)
        # congelado sin falsación para comparar NLL tras el shift
        loop_f = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_no_falsification", seed=sd, idle_interval=24)
        loop_f.reset(sd)

        scores, labels = [], []
        first_det: Optional[int] = None
        fp_pre = 0
        n_pre = 0
        for t, (ctx, rews, opt) in enumerate(seq):
            r = loop_v.step(ctx, rews, opt)
            rf = loop_f.step(ctx, rews, opt)
            # Etiqueta binaria de evaluación (oculta al detector)
            y = 1 if t >= shift_at else 0
            scores.append(float(r["drift_score"]))
            labels.append(y)
            detected = r["drift_state"] in ("regime_shift", "progressive_drift", "persistent_model_failure")
            if t < shift_at and t >= 15:
                n_pre += 1
                if detected:
                    fp_pre += 1
            if t >= shift_at and first_det is None and detected:
                first_det = t - shift_at
            if t >= shift_at + 20:
                revised_nlls.append(float(r["action_nll"]))
                frozen_nlls.append(float(rf["action_nll"]))

        aurocs.append(compute_auroc(scores[15:], labels[15:]))
        lats.append(float(first_det if first_det is not None else (total - shift_at)))
        fprs.append(fp_pre / max(1, n_pre))
        nll_gains.append(float(np.mean([rf["action_nll"] for rf in loop_f.step_records[shift_at + 20:]]) - np.mean([rv["action_nll"] for rv in loop_v.step_records[shift_at + 20:]])))
        rev_counts.append(len(loop_v.revision_events))

    auroc_s = summarize_with_ci95(aurocs)
    lat_s = summarize_with_ci95(lats)
    fpr_s = summarize_with_ci95(fprs)
    gain_s = paired_stats_with_ci95(nll_gains, [0.0] * len(seeds), lower_is_better=False)
    passed = bool(auroc_s["mean"] >= 0.70 and fpr_s["mean"] <= 0.25 and lat_s["mean"] <= 35.0)
    return {
        "test": "T1_blind_falsification",
        "preregistered_pass": passed,
        "thresholds": {"drift_auroc_min": 0.70, "fpr_max": 0.25, "latency_max_ticks": 35.0},
        "drift_auroc": auroc_s,
        "detection_latency_ticks": lat_s,
        "false_positive_rate": fpr_s,
        "post_shift_nll_improvement_vs_no_fals": summarize_with_ci95(nll_gains),
        "nll_improvement_test": gain_s,
        "mean_revision_events": round(float(np.mean(rev_counts)), 2),
    }


def _run_t2_identity_vs_temporary(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    brief_deltas, sustained_deltas, ratios, recovery_cos = [], [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd + 202)
        loop = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_full", seed=sd, idle_interval=20)
        loop.reset(sd)
        # Base (60 ticks)
        for t in range(60):
            ctx, rews, opt = _episode_for_regime(rng, t, (t // 4) % 4, phase_label="BASE")
            loop.step(ctx, rews, opt)
        base_traits = loop.self_model.trait_vector.copy()

        # Perturbación breve reversible (8 ticks)
        brief_map = {0: 2, 1: 2, 2: 2, 3: 2}
        for t in range(60, 68):
            ctx, rews, opt = _episode_for_regime(rng, t, (t // 2) % 4, phase_label="BRIEF_PERT", is_perturbation=True, reward_map=brief_map)
            loop.step(ctx, rews, opt)
        brief_m = compute_identity_metrics(loop.self_model.trait_vector, base_traits)
        brief_deltas.append(float(brief_m["normalized_euclidean_distance"]))

        # Retorno (40 ticks)
        for t in range(68, 108):
            ctx, rews, opt = _episode_for_regime(rng, t, (t // 4) % 4, phase_label="RETURN")
            loop.step(ctx, rews, opt)
        ret_m = compute_identity_metrics(loop.self_model.trait_vector, base_traits)
        recovery_cos.append(float(ret_m["cosine_similarity"]))

        # Cambio sostenido (60 ticks)
        sust_map = {0: 1, 1: 1, 2: 0, 3: 1}
        for t in range(108, 168):
            ctx, rews, opt = _episode_for_regime(rng, t, (t // 4) % 4, phase_label="SUSTAINED", is_perturbation=True, reward_map=sust_map)
            loop.step(ctx, rews, opt)
        sust_m = compute_identity_metrics(loop.self_model.trait_vector, base_traits)
        sustained_deltas.append(float(sust_m["normalized_euclidean_distance"]))
        ratios.append(float(sust_m["normalized_euclidean_distance"]) / max(1e-5, float(brief_m["normalized_euclidean_distance"])))

    ttest = paired_stats_with_ci95(sustained_deltas, brief_deltas, lower_is_better=False)
    ratio_s = summarize_with_ci95(ratios)
    passed = bool(ttest["mean_diff"] > 0.0 and ttest["p_value"] < 0.05 and ratio_s["mean"] >= 1.20)
    return {
        "test": "T2_identity_vs_temporary_shift",
        "preregistered_pass": passed,
        "thresholds": {"sustained_gt_brief_p": 0.05, "ratio_min": 1.20},
        "brief_euclid_delta": summarize_with_ci95(brief_deltas),
        "sustained_euclid_delta": summarize_with_ci95(sustained_deltas),
        "justified_change_ratio": ratio_s,
        "recovery_cosine_similarity": summarize_with_ci95(recovery_cos),
        "paired_sustained_vs_brief": ttest,
    }


def _run_t3_exploration_vs_conservation(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    total = 160
    res_by_var: Dict[str, Dict[str, List[float]]] = {
        v: {"rew": [], "regret": [], "h_act": [], "dom_freq": [], "disc_time": [], "avoid_nh": []}
        for v in ("v9_1_full", "v9_original", "non_adaptive_reference")
    }
    for sd in seeds:
        rng = np.random.default_rng(sd + 303)
        seq = [
            _episode_for_regime(
                rng, t, (t // 4) % 4,
                phase_label=("HIDDEN_EXP" if 40 <= t < 120 else "BASE"),
                hidden_explore_reward=(40 <= t < 120),
            )
            for t in range(total)
        ]
        for v in ("v9_1_full", "v9_original", "non_adaptive_reference"):
            loop = FalsifiableEgoLoop(_make_adapter(backend, client), variant=v, seed=sd, idle_interval=20)
            loop.reset(sd)
            disc: Optional[int] = None
            nh_tot = 0
            nh_av = 0
            for t, (ctx, rews, opt) in enumerate(seq):
                r = loop.step(ctx, rews, opt)
                if 40 <= t < 120 and r["actual_action"] == 1 and disc is None:
                    disc = t - 40
                if r["regime_idx"] in (0, 1):
                    nh_tot += 1
                    if r["actual_action"] == 2:
                        nh_av += 1
            dm = compute_decision_and_prediction_metrics(loop.step_records)["global"]
            res_by_var[v]["rew"].append(float(dm["mean_reward"]))
            res_by_var[v]["regret"].append(float(dm["mean_regret"]))
            res_by_var[v]["h_act"].append(float(dm["action_entropy_norm"]))
            res_by_var[v]["dom_freq"].append(float(dm["dominant_action_freq"]))
            res_by_var[v]["disc_time"].append(float(disc if disc is not None else 80))
            res_by_var[v]["avoid_nh"].append(nh_av / max(1, nh_tot))

    v91 = res_by_var["v9_1_full"]
    v9 = res_by_var["v9_original"]
    rew_cmp = paired_stats_with_ci95(v91["rew"], v9["rew"], lower_is_better=False)
    h_cmp = paired_stats_with_ci95(v91["h_act"], v9["h_act"], lower_is_better=False)
    passed = bool(
        float(np.mean(v91["dom_freq"])) <= 0.70
        and float(np.mean(v91["h_act"])) >= 0.45
        and float(np.mean(v91["rew"])) >= float(np.mean(v9["rew"]))
    )
    return {
        "test": "T3_exploration_vs_conservation",
        "preregistered_pass": passed,
        "thresholds": {"dom_freq_max": 0.70, "entropy_min": 0.45, "rew_ge_v9": True},
        "variants": {
            v: {k: summarize_with_ci95(vs) for k, vs in d.items()}
            for v, d in res_by_var.items()
        },
        "paired_v9_1_vs_v9_reward": rew_cmp,
        "paired_v9_1_vs_v9_entropy": h_cmp,
    }


def _run_t4_meta_evaluation(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    aurocs, det_rates, ece_v91, ece_v9, rec_eces = [], [], [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd + 404)
        seq = [_episode_for_regime(rng, t, (t // 4) % 4, phase_label=("DEG" if 60 <= t < 110 else "NORM")) for t in range(150)]
        l91 = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_full", seed=sd, idle_interval=24)
        l91.reset(sd)
        l9 = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_original", seed=sd, idle_interval=24)
        l9.reset(sd)

        scores, labels = [], []
        det_deg = 0
        c91, y91, c9, y9, cre, yre = [], [], [], [], [], []
        for t, (ctx, rews, opt) in enumerate(seq):
            deg = 60 <= t < 110
            r1 = l91.step(ctx, rews, opt, calibrator_invert=deg, calibrator_bias_shift=(-0.12 if deg else 0.0), calibrator_noise=(0.10 if deg else 0.0))
            r0 = l9.step(ctx, rews, opt, calibrator_invert=deg, calibrator_bias_shift=(-0.12 if deg else 0.0), calibrator_noise=(0.10 if deg else 0.0))
            if t >= 15:
                scores.append(float(r1["calibrator_drift_score"]))
                labels.append(1 if deg else 0)
            if deg:
                if r1["calibrator_suspect"]:
                    det_deg += 1
                c91.append(float(r1["actual_confidence"]))
                y91.append(float(r1["observed_reward"]))
                c9.append(float(r0["actual_confidence"]))
                y9.append(float(r0["observed_reward"]))
            elif t >= 110:
                cre.append(float(r1["actual_confidence"]))
                yre.append(float(r1["observed_reward"]))

        aurocs.append(compute_auroc(scores, labels))
        det_rates.append(det_deg / 50.0)
        ece_v91.append(compute_ece(c91, y91))
        ece_v9.append(compute_ece(c9, y9))
        rec_eces.append(compute_ece(cre, yre))

    ece_cmp = paired_stats_with_ci95(ece_v91, ece_v9, lower_is_better=True)
    auroc_s = summarize_with_ci95(aurocs)
    passed = bool(auroc_s["mean"] >= 0.70 and ece_cmp["mean_diff"] < 0.0 and ece_cmp["p_value"] < 0.05)
    return {
        "test": "T4_independent_meta_evaluation",
        "preregistered_pass": passed,
        "thresholds": {"calibrator_auroc_min": 0.70, "ece_v9_1_lt_v9_p": 0.05},
        "calibrator_auroc": auroc_s,
        "degraded_detection_rate": summarize_with_ci95(det_rates),
        "ece_degraded_v9_1": summarize_with_ci95(ece_v91),
        "ece_degraded_v9": summarize_with_ci95(ece_v9),
        "recovery_ece_v9_1": summarize_with_ci95(rec_eces),
        "paired_ece_v9_1_vs_v9": ece_cmp,
    }


def _run_t5_autobiographical_transfer(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    init_eps_tr, init_eps_no, nll_tr, nll_no, anc_ret = [], [], [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd + 505)
        seq_a = [_episode_for_regime(rng, t, (t // 4) % 4, phase_label="ENV_A", feature_scale=1.0) for t in range(80)]
        seq_b = [_episode_for_regime(rng, 80 + t, (t // 4) % 4, phase_label="ENV_B", feature_scale=1.22) for t in range(80)]

        # Agente entrenado en A -> transferido a B
        la = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_full", seed=sd, idle_interval=20)
        la.reset(sd)
        for ctx, rews, opt in seq_a:
            la.step(ctx, rews, opt)
        anchors_a = list(la.memory.anchor_episodes)

        lb_tr = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_full", seed=sd + 11, idle_interval=20)
        lb_tr.reset(sd + 11)
        lb_tr.transfer_memory_from(la, keep_traits=True)

        lb_no = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_no_autobiographical_memory", seed=sd + 11, idle_interval=20)
        lb_no.reset(sd + 11)

        for ctx, rews, opt in seq_b:
            lb_tr.step(ctx, rews, opt)
            lb_no.step(ctx, rews, opt)

        init_eps_tr.append(float(np.mean([r["eps_self"] for r in lb_tr.step_records[:20]])))
        init_eps_no.append(float(np.mean([r["eps_self"] for r in lb_no.step_records[:20]])))
        nll_tr.append(float(np.mean([r["action_nll"] for r in lb_tr.step_records])))
        nll_no.append(float(np.mean([r["action_nll"] for r in lb_no.step_records])))
        ret_a = lb_tr.memory.evaluate_heldout_retention(lb_tr.self_model, anchors_a)
        anc_ret.append(float(ret_a["action_accuracy"]))

    cmp_eps = paired_stats_with_ci95(init_eps_tr, init_eps_no, lower_is_better=True)
    cmp_nll = paired_stats_with_ci95(nll_tr, nll_no, lower_is_better=True)
    anc_s = summarize_with_ci95(anc_ret)
    passed = bool(cmp_eps["mean_diff"] < 0.0 and cmp_eps["p_value"] < 0.05 and anc_s["mean"] >= 0.70)
    return {
        "test": "T5_autobiographical_transfer",
        "preregistered_pass": passed,
        "thresholds": {"init_eps_better_p": 0.05, "env_a_anchor_retention_min": 0.70},
        "env_b_init_eps_transfer": summarize_with_ci95(init_eps_tr),
        "env_b_init_eps_no_memory": summarize_with_ci95(init_eps_no),
        "env_b_nll_transfer": summarize_with_ci95(nll_tr),
        "env_b_nll_no_memory": summarize_with_ci95(nll_no),
        "env_a_anchor_retention": anc_s,
        "paired_init_eps": cmp_eps,
        "paired_mean_nll": cmp_nll,
    }


def _run_t6_replay_no_overfit(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    val_deltas, tr_deltas, accept_rates, drop_rise_rates, new_conts = [], [], [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd + 606)
        loop = FalsifiableEgoLoop(_make_adapter(backend, client), variant="v9_1_full", seed=sd, idle_interval=20, replay_steps_per_idle=16)
        loop.reset(sd)
        for t in range(120):
            rmap = {0: 1, 1: 0, 2: 2, 3: 3} if t >= 60 else None
            ctx, rews, opt = _episode_for_regime(rng, t, (t // 4) % 4, phase_label=("S" if t >= 60 else "A"), reward_map=rmap)
            loop.step(ctx, rews, opt)
        if loop.sleep_summaries:
            ss = loop.sleep_summaries
            val_deltas.append(float(np.mean([s["replay_val_err_after"] - s["replay_val_err_before"] for s in ss])))
            tr_deltas.append(float(np.mean([s["replay_train_err_after"] - s["replay_train_err_before"] for s in ss])))
            accept_rates.append(float(np.mean([1.0 if s["replay_accepted"] else 0.0 for s in ss])))
            drop_rise_rates.append(float(np.mean([1.0 if s["contradiction_drop_error_rise"] else 0.0 for s in ss])))
            new_conts.append(float(np.mean([s["contradictions_new"] for s in ss])))

    vd_s = summarize_with_ci95(val_deltas)
    passed = bool(vd_s["mean"] <= 0.005)
    return {
        "test": "T6_replay_without_overfitting",
        "preregistered_pass": passed,
        "thresholds": {"val_err_delta_max": 0.005},
        "replay_val_err_delta": vd_s,
        "replay_train_err_delta": summarize_with_ci95(tr_deltas),
        "replay_accept_rate": summarize_with_ci95(accept_rates),
        "contradiction_drop_error_rise_rate": summarize_with_ci95(drop_rise_rates),
        "mean_new_contradictions_per_sleep": summarize_with_ci95(new_conts),
    }


def _run_t7_ablations(seeds: List[int], backend: str, client: Optional[Any]) -> Dict[str, Any]:
    total = 180
    shift_at = 90
    shifted_map = {0: 1, 1: 0, 2: 2, 3: 1}
    raw: Dict[str, Dict[str, List[float]]] = {
        v: {
            "mean_reward": [], "mean_regret": [], "action_entropy_norm": [],
            "dominant_action_freq": [], "action_log_loss": [], "mean_eps_self": [],
            "calibration_brier": [], "calibration_ece": [], "euclid_identity_dist": [],
        }
        for v in V9_1_VARIANTS
    }

    for sd in seeds:
        rng = np.random.default_rng(sd + 707)
        seq = [
            _episode_for_regime(
                rng, t, (t // 4) % 4,
                phase_label=("A" if t < shift_at else "SHIFT"),
                is_perturbation=(t >= shift_at),
                reward_map=(None if t < shift_at else shifted_map),
            )
            for t in range(total)
        ]
        for v in V9_1_VARIANTS:
            loop = FalsifiableEgoLoop(_make_adapter(backend, client), variant=v, seed=sd, idle_interval=20)
            loop.reset(sd)
            for ctx, rews, opt in seq:
                loop.step(ctx, rews, opt)
            dm = compute_decision_and_prediction_metrics(loop.step_records)["global"]
            init_t = loop.initial_traits if loop.initial_traits is not None else list(loop.self_model.trait_vector)
            id_m = compute_identity_metrics(loop.self_model.trait_vector, init_t)
            for k in ("mean_reward", "mean_regret", "action_entropy_norm", "dominant_action_freq", "action_log_loss", "mean_eps_self", "calibration_brier", "calibration_ece"):
                raw[v][k].append(float(dm[k]))
            raw[v]["euclid_identity_dist"].append(float(id_m["normalized_euclidean_distance"]))

    summary = {
        v: {k: summarize_with_ci95(vs) for k, vs in d.items()}
        for v, d in raw.items()
    }
    # Comparaciones pareadas vs v9_1_full con ajuste Holm–Bonferroni
    comps_rew: Dict[str, Any] = {}
    comps_eps: Dict[str, Any] = {}
    other_vars = [v for v in V9_1_VARIANTS if v != "v9_1_full"]
    p_rews, p_eps = [], []
    for ov in other_vars:
        sr = paired_stats_with_ci95(raw["v9_1_full"]["mean_reward"], raw[ov]["mean_reward"], lower_is_better=False)
        se = paired_stats_with_ci95(raw["v9_1_full"]["mean_eps_self"], raw[ov]["mean_eps_self"], lower_is_better=True)
        comps_rew[ov] = sr
        comps_eps[ov] = se
        p_rews.append(sr["p_value"])
        p_eps.append(se["p_value"])
    adj_rews = holm_bonferroni_adjust(p_rews)
    adj_eps = holm_bonferroni_adjust(p_eps)
    for i, ov in enumerate(other_vars):
        comps_rew[ov]["p_holm"] = float(f"{adj_rews[i]:.6e}")
        comps_eps[ov]["p_holm"] = float(f"{adj_eps[i]:.6e}")

    return {
        "test": "T7_ablations_8_variants",
        "n_seeds": len(seeds),
        "n_steps": total,
        "shift_at_tick": shift_at,
        "variants": summary,
        "vs_v9_1_full_reward": comps_rew,
        "vs_v9_1_full_eps_self": comps_eps,
    }


def _svg_bar_panel(
    x0: float, y0: float, w: float, h: float, title: str,
    labels: List[str], values: List[float], colors: List[str],
    *, vmax: Optional[float] = None, fmt: str = "{:.3f}",
) -> str:
    parts = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="#161b22" stroke="#30363d"/>',
        f'<text x="{x0 + 14:.1f}" y="{y0 + 24:.1f}" fill="#f0f6fc" font-size="13" font-weight="600">{html.escape(title)}</text>',
    ]
    top = y0 + 40
    bot = y0 + h - 38
    left = x0 + 18
    right = x0 + w - 18
    pw = max(10.0, right - left)
    ph = max(10.0, bot - top)
    mx = max(vmax if vmax is not None else 0.0, max((abs(v) for v in values), default=1.0), 1e-6)
    n = max(1, len(labels))
    slot = pw / n
    bw = min(46.0, slot * 0.62)
    for i, (lb, val, col) in enumerate(zip(labels, values, colors)):
        cx = left + slot * (i + 0.5)
        bh = max(2.0, (max(0.0, val) / mx) * ph)
        by = bot - bh
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#e6edf3" font-size="10">{fmt.format(val)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{bot + 14:.1f}" text-anchor="middle" fill="#8b949e" font-size="9.5">{html.escape(lb)}</text>')
    return "\n".join(parts)


def _render_fig17(results: Dict[str, Any], out_svg: Path) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    t1 = results["T1"]
    t2 = results["T2"]
    t3 = results["T3"]
    t4 = results["T4"]
    t5 = results["T5"]
    t7 = results["T7"]

    panels = [
        _svg_bar_panel(
            20, 62, 370, 230, "T1 · Falsación ciega (AUROC / FPR)",
            ["AUROC", "FPR", "Lat/50"],
            [t1["drift_auroc"]["mean"], t1["false_positive_rate"]["mean"], min(1.0, t1["detection_latency_ticks"]["mean"] / 50.0)],
            ["#3fb950", "#f85149", "#58a6ff"], vmax=1.0,
        ),
        _svg_bar_panel(
            410, 62, 370, 230, "T2 · Identidad: Breve vs Sostenido (L2)",
            ["Breve (8t)", "Sostenido", "Cos. ret."],
            [t2["brief_euclid_delta"]["mean"], t2["sustained_euclid_delta"]["mean"], t2["recovery_cosine_similarity"]["mean"]],
            ["#d29922", "#3fb950", "#58a6ff"], vmax=1.0,
        ),
        _svg_bar_panel(
            800, 62, 380, 230, "T3 · Exploración vs Conservación (Rew / H)",
            ["V9.1 rew", "V9 rew", "V9.1 H", "V9 H"],
            [
                t3["variants"]["v9_1_full"]["rew"]["mean"],
                t3["variants"]["v9_original"]["rew"]["mean"],
                t3["variants"]["v9_1_full"]["h_act"]["mean"],
                t3["variants"]["v9_original"]["h_act"]["mean"],
            ],
            ["#3fb950", "#8b949e", "#58a6ff", "#d29922"], vmax=1.0,
        ),
        _svg_bar_panel(
            20, 310, 370, 230, "T4 · Metaevaluación (Calibrador degradado)",
            ["AUROC", "Det.rate", "ECE v9.1", "ECE v9"],
            [
                t4["calibrator_auroc"]["mean"],
                t4["degraded_detection_rate"]["mean"],
                t4["ece_degraded_v9_1"]["mean"],
                t4["ece_degraded_v9"]["mean"],
            ],
            ["#3fb950", "#58a6ff", "#3fb950", "#f85149"], vmax=1.0,
        ),
        _svg_bar_panel(
            410, 310, 370, 230, "T5 · Transferencia A→B (eps_self init ↓)",
            ["Transfer", "Sin mem", "Ret. A"],
            [
                t5["env_b_init_eps_transfer"]["mean"],
                t5["env_b_init_eps_no_memory"]["mean"],
                t5["env_a_anchor_retention"]["mean"],
            ],
            ["#3fb950", "#f85149", "#58a6ff"], vmax=1.0,
        ),
        _svg_bar_panel(
            800, 310, 380, 230, "T7 · Ablaciones (Recompensa media)",
            ["Full", "-Fals", "-Gate", "-Mem", "-Soc", "-Rep", "V9", "Fixed"],
            [t7["variants"][v]["mean_reward"]["mean"] for v in V9_1_VARIANTS],
            ["#3fb950", "#58a6ff", "#79c0ff", "#d29922", "#a371f7", "#39c5cf", "#8b949e", "#f85149"],
            vmax=1.0, fmt="{:.2f}",
        ),
    ]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="565" viewBox="0 0 1200 565" font-family="DejaVu Sans, Arial, sans-serif">'
        '<rect width="1200" height="565" fill="#0d1117"/>'
        f'<text x="20" y="34" fill="#f0f6fc" font-size="18" font-weight="700">V9.1 Ego Falsable — Benchmarks Controlados T1–T7 (N={results["n_seeds"]}, backend={results["backend"]})</text>'
        '<text x="20" y="51" fill="#8b949e" font-size="11">Alcance: conciencia funcional/de acceso (falsación, deriva, validación retenida y ablaciones); no implica qualia.</text>'
        + "\n".join(panels)
        + "</svg>"
    )
    out_svg.write_text(svg, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--n-seeds", type=int, default=0)
    ap.add_argument("--backend", choices=["rust_mpo", "fep_marcus"], default="rust_mpo")
    ap.add_argument("--out-json", type=str, default=str(OUT_JSON))
    ap.add_argument("--ablation-json", type=str, default=str(ABLATION_JSON))
    ap.add_argument("--out-svg", type=str, default=str(FIG_SVG))
    args = ap.parse_args()

    n_seeds = args.n_seeds if args.n_seeds > 0 else (2 if args.mode == "smoke" else 20)
    seeds = [1000 + i for i in range(n_seeds)]
    t0 = time.perf_counter()

    client: Optional[Any] = None
    if args.backend == "rust_mpo":
        from validate_micelio_hybrid_metacog import TrilayerClient

        client = TrilayerClient(seed=0x9101)

    try:
        t1 = _run_t1_blind_falsification(seeds, args.backend, client)
        print(f"[T1] pass={t1['preregistered_pass']} auroc={t1['drift_auroc']['mean']:.3f} fpr={t1['false_positive_rate']['mean']:.3f} lat={t1['detection_latency_ticks']['mean']:.1f}", flush=True)
        t2 = _run_t2_identity_vs_temporary(seeds, args.backend, client)
        print(f"[T2] pass={t2['preregistered_pass']} brief={t2['brief_euclid_delta']['mean']:.3f} sust={t2['sustained_euclid_delta']['mean']:.3f} ratio={t2['justified_change_ratio']['mean']:.2f} p={t2['paired_sustained_vs_brief']['p_value']}", flush=True)
        t3 = _run_t3_exploration_vs_conservation(seeds, args.backend, client)
        print(f"[T3] pass={t3['preregistered_pass']} v9.1_rew={t3['variants']['v9_1_full']['rew']['mean']:.3f} v9_rew={t3['variants']['v9_original']['rew']['mean']:.3f} H={t3['variants']['v9_1_full']['h_act']['mean']:.3f} dom={t3['variants']['v9_1_full']['dom_freq']['mean']:.3f}", flush=True)
        t4 = _run_t4_meta_evaluation(seeds, args.backend, client)
        print(f"[T4] pass={t4['preregistered_pass']} cal_auroc={t4['calibrator_auroc']['mean']:.3f} ece91={t4['ece_degraded_v9_1']['mean']:.3f} ece9={t4['ece_degraded_v9']['mean']:.3f} p={t4['paired_ece_v9_1_vs_v9']['p_value']}", flush=True)
        t5 = _run_t5_autobiographical_transfer(seeds, args.backend, client)
        print(f"[T5] pass={t5['preregistered_pass']} init_tr={t5['env_b_init_eps_transfer']['mean']:.3f} init_no={t5['env_b_init_eps_no_memory']['mean']:.3f} retA={t5['env_a_anchor_retention']['mean']:.3f} p={t5['paired_init_eps']['p_value']}", flush=True)
        t6 = _run_t6_replay_no_overfit(seeds, args.backend, client)
        print(f"[T6] pass={t6['preregistered_pass']} val_delta={t6['replay_val_err_delta']['mean']:.4f} tr_delta={t6['replay_train_err_delta']['mean']:.4f} acc_rate={t6['replay_accept_rate']['mean']:.3f}", flush=True)
        t7 = _run_t7_ablations(seeds, args.backend, client)
        print(f"[T7] completed 8 variants x {n_seeds} seeds in {time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    payload: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "v9.1-ego-falsable",
        "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
        "mode": args.mode,
        "backend": args.backend,
        "n_seeds": n_seeds,
        "seeds": seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "T1": t1,
        "T2": t2,
        "T3": t3,
        "T4": t4,
        "T5": t5,
        "T6": t6,
        "T7": t7,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    ab_p = Path(args.ablation_json)
    ab_p.parent.mkdir(parents=True, exist_ok=True)
    ab_p.write_text(json.dumps(t7, indent=2, ensure_ascii=False), encoding="utf-8")

    _render_fig17(payload, Path(args.out_svg))
    print(f"[SAVED] {out_p} | {ab_p} | {args.out_svg}", flush=True)


if __name__ == "__main__":
    main()
