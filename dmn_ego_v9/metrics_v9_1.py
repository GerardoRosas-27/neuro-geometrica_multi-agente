"""Métricas desacopladas y utilidades estadísticas exactas para V9.1 (Ego Falsable).

Separa explícitamente:
  - Calidad de **autopredicción** (`action_accuracy`, `action_log_loss`,
    `policy_brier_score`, `mean_eps_self`, `mean_conf_err`).
  - Calidad de **decisión** (`action_entropy_norm`, `action_frequencies`,
    `mean_reward`, `cumulative_reward`, `mean_regret`, `cumulative_regret`,
    `calibration_brier`, `calibration_ece`).
  - Métricas de **identidad** más allá del coseno (`normalized_euclidean_distance`,
    `euclidean_retention`, `per_trait_abs_distance`, `anchor_retention_acc`,
    `episode_retrieval_rate`, `justified_change_ratio`).
  - Inferencia estadística pareada exacta (t de Student bilateral, IC95 %,
    corrección Holm–Bonferroni para comparaciones múltiples y AUROC exacto).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .interfaces import ACTION_NAMES, N_ACTIONS, REGIME_NAMES, TRAIT_NAMES
from .self_model import _normalize_probs, cosine_similarity

# Tabla de cuantiles críticos bilaterales t_{0.975, df} para df = 1..30
_T_CRIT_95: Dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539,
    26: 2.055529, 27: 2.051831, 28: 2.048407, 29: 2.045230, 30: 2.042272,
}


def _betacf(a: float, b: float, x: float) -> float:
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


def student_t_two_sided_p(t_val: float, df: int) -> float:
    """Valor p bilateral exacto para la distribución t de Student."""
    if not math.isfinite(t_val):
        return 0.0
    if t_val == 0.0 or df < 1:
        return 1.0
    x = df / (df + t_val * t_val)
    return float(max(0.0, min(1.0, _betainc(0.5 * df, 0.5, x))))


def t_critical_95(df: int) -> float:
    """Valor crítico bilateral t_{0.975, df} (exacto hasta df=30, bisección si >30)."""
    if df < 1:
        return 1.959964
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    lo, hi = 1.95, 2.10
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """AUROC exacto (equivalente a estadístico U de Mann-Whitney)."""
    pos = [float(s) for s, y in zip(scores, labels) if int(y) == 1]
    neg = [float(s) for s, y in zip(scores, labels) if int(y) == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def compute_ece(probs: Sequence[float], labels: Sequence[float], n_bins: int = 8) -> float:
    """Error de calibración esperado (ECE) en bins uniformes."""
    if not probs:
        return 0.0
    total = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [
            i for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p >= 1.0)
        ]
        if not idx:
            continue
        mp = sum(float(probs[i]) for i in idx) / len(idx)
        my = sum(float(labels[i]) for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(mp - my)
    return float(ece)


def compute_brier(probs: Sequence[float], labels: Sequence[float]) -> float:
    """Puntuación Brier media."""
    if not probs:
        return 0.0
    return float(
        sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)
    )


def compute_action_entropy_norm(counts: Mapping[str, int], k: int = N_ACTIONS) -> float:
    """Entropía de Shannon normalizada a [0, 1] sobre las k acciones."""
    tot = sum(int(v) for v in counts.values() if int(v) > 0)
    if tot <= 0 or k <= 1:
        return 0.0
    h = 0.0
    for v in counts.values():
        c = int(v)
        if c > 0:
            p = c / tot
            h -= p * math.log(p)
    return float(max(0.0, min(1.0, h / math.log(k))))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Ajuste de valores p por Holm-Bonferroni (step-down, control FWER)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(max(0.0, min(1.0, p))) for p in p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        scaled = min(1.0, p * (m - rank))
        running_max = max(running_max, scaled)
        adj[orig_idx] = running_max
    return adj


def summarize_with_ci95(values: Sequence[float]) -> Dict[str, float]:
    """Resumen con media, desviación estándar muestral e IC95 % (t de Student)."""
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    mean = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "std": 0.0, "ci95_lo": round(mean, 6), "ci95_hi": round(mean, 6)}
    sd = float(np.std(arr, ddof=1))
    half = t_critical_95(n - 1) * sd / math.sqrt(n)
    return {
        "n": int(n),
        "mean": round(mean, 6),
        "std": round(sd, 6),
        "ci95_lo": round(mean - half, 6),
        "ci95_hi": round(mean + half, 6),
    }


def paired_stats_with_ci95(
    a: Sequence[float],
    b: Sequence[float],
    *,
    lower_is_better: bool = False,
) -> Dict[str, Any]:
    """Prueba t pareada bilateral exacta con IC95 % para (a - b)."""
    va = np.asarray(list(a), dtype=np.float64)
    vb = np.asarray(list(b), dtype=np.float64)
    if len(va) != len(vb):
        raise ValueError(f"Longitudes desiguales para prueba pareada: {len(va)} vs {len(vb)}")
    diff = va - vb
    n = len(diff)
    if n < 2:
        md = float(np.mean(diff)) if n else 0.0
        better = int(np.sum(diff < 0)) if lower_is_better else int(np.sum(diff > 0))
        return {
            "n": n,
            "df": 0,
            "mean_a": round(float(np.mean(va)) if n else 0.0, 6),
            "mean_b": round(float(np.mean(vb)) if n else 0.0, 6),
            "mean_diff": round(md, 6),
            "std_diff": 0.0,
            "ci95_lo": round(md, 6),
            "ci95_hi": round(md, 6),
            "t_stat": 0.0,
            "p_value": 1.0,
            "better_count": better,
            "lower_is_better": bool(lower_is_better),
        }
    df = n - 1
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    t_crit = t_critical_95(df)
    se = sd / math.sqrt(n)
    half = t_crit * se
    if sd < 1e-12:
        t_stat = 0.0 if abs(md) < 1e-12 else math.copysign(1e6, md)
        p_val = 1.0 if abs(md) < 1e-12 else 0.0
    else:
        t_stat = md / se
        p_val = student_t_two_sided_p(t_stat, df)
    better = int(np.sum(diff < 0)) if lower_is_better else int(np.sum(diff > 0))
    return {
        "n": int(n),
        "df": int(df),
        "mean_a": round(float(np.mean(va)), 6),
        "mean_b": round(float(np.mean(vb)), 6),
        "mean_diff": round(md, 6),
        "std_diff": round(sd, 6),
        "ci95_lo": round(md - half, 6),
        "ci95_hi": round(md + half, 6),
        "t_stat": round(t_stat, 4),
        "p_value": float(f"{p_val:.6e}"),
        "better_count": better,
        "lower_is_better": bool(lower_is_better),
    }


def _policy_brier_single(pred_probs: Sequence[float], actual_action: int) -> float:
    p = _normalize_probs(pred_probs, N_ACTIONS)
    y = np.zeros(N_ACTIONS, dtype=np.float64)
    y[int(max(0, min(N_ACTIONS - 1, actual_action)))] = 1.0
    return float(np.sum((p - y) ** 2))


def _bucket_summary(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "action_accuracy": 0.0,
            "action_log_loss": 0.0,
            "policy_brier_score": 0.0,
            "mean_eps_self": 0.0,
            "mean_conf_err": 0.0,
            "action_entropy_norm": 0.0,
            "action_counts": {a: 0 for a in ACTION_NAMES},
            "action_frequencies": {a: 0.0 for a in ACTION_NAMES},
            "dominant_action": ACTION_NAMES[0],
            "dominant_action_freq": 0.0,
            "mean_reward": 0.0,
            "cumulative_reward": 0.0,
            "mean_regret": 0.0,
            "cumulative_regret": 0.0,
            "calibration_brier": 0.0,
            "calibration_ece": 0.0,
            "conservative_rate": 0.0,
        }

    hits = []
    nlls = []
    pbriers = []
    eps_list = []
    cerrs = []
    rewards = []
    regrets = []
    confs = []
    rew_labels = []
    counts: Dict[str, int] = {a: 0 for a in ACTION_NAMES}

    for r in records:
        raw_act = r.get("actual_action", 0)
        if isinstance(raw_act, str):
            a_idx = ACTION_NAMES.index(raw_act) if raw_act in ACTION_NAMES else 0
            a_name = ACTION_NAMES[a_idx]
        else:
            a_idx = int(max(0, min(N_ACTIONS - 1, int(raw_act))))
            a_name = ACTION_NAMES[a_idx]
        counts[a_name] += 1

        raw_pred = r.get("predicted_action", a_idx)
        if isinstance(raw_pred, str):
            p_idx = ACTION_NAMES.index(raw_pred) if raw_pred in ACTION_NAMES else 0
        else:
            p_idx = int(max(0, min(N_ACTIONS - 1, int(raw_pred))))
        hits.append(float(r.get("action_hit", 1.0 if p_idx == a_idx else 0.0)))

        if "pred_action_probs" in r and r["pred_action_probs"] is not None:
            p_hat = _normalize_probs(r["pred_action_probs"], N_ACTIONS)
            p_act = float(max(1e-6, min(1.0, p_hat[a_idx])))
            nlls.append(float(r.get("action_nll", -math.log(p_act))))
            pbriers.append(float(r.get("policy_brier", _policy_brier_single(p_hat, a_idx))))
        else:
            nlls.append(float(r.get("action_nll", 0.0)))
            pbriers.append(float(r.get("policy_brier", 0.0)))

        eps_list.append(float(r.get("eps_self", 0.0)))
        cerrs.append(float(r.get("conf_err", 0.0)))

        rew = r.get("observed_reward")
        if rew is not None:
            rf = float(max(0.0, min(1.0, float(rew))))
            rewards.append(rf)
            opt_r = r.get("optimal_reward")
            if opt_r is not None:
                regrets.append(max(0.0, float(opt_r) - rf))
            conf = r.get("actual_confidence", r.get("confidence"))
            if conf is not None:
                confs.append(float(max(0.0, min(1.0, float(conf)))))
                rew_labels.append(rf)

    freqs = {a: round(counts[a] / n, 5) for a in ACTION_NAMES}
    dom_act, dom_cnt = max(counts.items(), key=lambda kv: kv[1])
    cons_rate = (counts["evitar"] + counts["conservar"]) / n
    return {
        "n": int(n),
        # Autopredicción
        "action_accuracy": round(float(np.mean(hits)), 5),
        "action_log_loss": round(float(np.mean(nlls)), 5),
        "policy_brier_score": round(float(np.mean(pbriers)), 5),
        "mean_eps_self": round(float(np.mean(eps_list)), 5),
        "mean_conf_err": round(float(np.mean(cerrs)), 5),
        # Calidad de decisión
        "action_entropy_norm": round(compute_action_entropy_norm(counts, N_ACTIONS), 5),
        "action_counts": counts,
        "action_frequencies": freqs,
        "dominant_action": dom_act,
        "dominant_action_freq": round(dom_cnt / n, 5),
        "conservative_rate": round(cons_rate, 5),
        "mean_reward": round(float(np.mean(rewards)) if rewards else 0.0, 5),
        "cumulative_reward": round(float(np.sum(rewards)) if rewards else 0.0, 4),
        "mean_regret": round(float(np.mean(regrets)) if regrets else 0.0, 5),
        "cumulative_regret": round(float(np.sum(regrets)) if regrets else 0.0, 4),
        "calibration_brier": round(compute_brier(confs, rew_labels), 5),
        "calibration_ece": round(compute_ece(confs, rew_labels), 5),
    }


def compute_decision_and_prediction_metrics(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Calcula métricas desacopladas globales, por régimen y por cuartil temporal."""
    overall = _bucket_summary(records)
    by_regime: Dict[str, Any] = {}
    for r_idx, r_name in enumerate(REGIME_NAMES):
        sub = [r for r in records if int(r.get("regime_idx", -1)) == r_idx]
        by_regime[r_name] = _bucket_summary(sub)

    by_phase: Dict[str, Any] = {}
    phases = sorted({str(r.get("phase_label", "unknown")) for r in records})
    for ph in phases:
        sub = [r for r in records if str(r.get("phase_label", "unknown")) == ph]
        by_phase[ph] = _bucket_summary(sub)

    by_quartile: Dict[str, Any] = {}
    n = len(records)
    if n >= 4:
        q = n // 4
        slices = [
            ("Q1", records[:q]),
            ("Q2", records[q : 2 * q]),
            ("Q3", records[2 * q : 3 * q]),
            ("Q4", records[3 * q :]),
        ]
        for label, sub in slices:
            by_quartile[label] = _bucket_summary(sub)

    return {
        "global": overall,
        "by_regime": by_regime,
        "by_phase": by_phase,
        "by_quartile": by_quartile,
    }


def compute_identity_metrics(
    current_traits: Sequence[float],
    reference_traits: Sequence[float],
    *,
    historical_anchor_eval: Optional[Mapping[str, float]] = None,
    episode_retrieval_rate: Optional[float] = None,
    brief_drift: Optional[float] = None,
    sustained_drift: Optional[float] = None,
) -> Dict[str, Any]:
    """Métricas de identidad más allá del coseno (distancias L2, L1 por rasgo y retención)."""
    va = np.asarray(list(current_traits), dtype=np.float64)
    vr = np.asarray(list(reference_traits), dtype=np.float64)
    dim = min(len(va), len(vr))
    if dim == 0:
        return {
            "cosine_similarity": 1.0,
            "normalized_euclidean_distance": 0.0,
            "euclidean_retention": 1.0,
            "per_trait_abs_distance": {},
            "mean_abs_trait_delta": 0.0,
            "max_abs_trait_delta": 0.0,
        }
    va = va[:dim]
    vr = vr[:dim]
    diff = np.abs(va - vr)
    euclid_norm = float(np.linalg.norm(va - vr) / math.sqrt(dim))
    cos = cosine_similarity(va, vr)
    per_trait = {
        (TRAIT_NAMES[i] if i < len(TRAIT_NAMES) else f"trait_{i}"): round(float(diff[i]), 5)
        for i in range(dim)
    }
    out: Dict[str, Any] = {
        "cosine_similarity": round(max(0.0, min(1.0, cos)), 5),
        "normalized_euclidean_distance": round(euclid_norm, 5),
        "euclidean_retention": round(max(0.0, min(1.0, 1.0 - euclid_norm)), 5),
        "per_trait_abs_distance": per_trait,
        "mean_abs_trait_delta": round(float(np.mean(diff)), 5),
        "max_abs_trait_delta": round(float(np.max(diff)), 5),
    }
    if historical_anchor_eval is not None:
        out["anchor_retention_acc"] = round(float(historical_anchor_eval.get("action_accuracy", 0.0)), 5)
        out["anchor_mean_eps_self"] = round(float(historical_anchor_eval.get("mean_eps_self", 0.0)), 5)
        out["anchor_mean_nll"] = round(float(historical_anchor_eval.get("action_log_loss", 0.0)), 5)
    if episode_retrieval_rate is not None:
        out["episode_retrieval_rate"] = round(float(max(0.0, min(1.0, episode_retrieval_rate))), 5)
    if brief_drift is not None and sustained_drift is not None:
        out["brief_drift"] = round(float(brief_drift), 5)
        out["sustained_drift"] = round(float(sustained_drift), 5)
        denom = max(1e-6, float(brief_drift))
        out["justified_change_ratio"] = round(float(sustained_drift) / denom, 4)
    return out
