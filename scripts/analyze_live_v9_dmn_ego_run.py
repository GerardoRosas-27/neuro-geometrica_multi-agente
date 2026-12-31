#!/usr/bin/env python3
"""Analizador longitudinal para corridas largas de `QUANTUM-METACOG-DMN-EGO v9.0`
(`MPO-POVM-Zenón v8.1` + `DMN/Ego Predictivo v9.0` + `Qwen2.5-1.5B-Instruct`).

Genera 4 artefactos:
  1. artifacts/dmn_ego_v9/live_v9_dmn_ego_{tag}_results.json
  2. docs/dmn_ego_v9/figures/fig16_live_v9_dmn_ego_{tag}.svg
  3. docs/dmn_ego_v9/LIVE_V9_DMN_EGO_{TAG}_REPORT.md
  4. docs/dmn_ego_v9/EGO_AUTOBIOGRAFIA_V9_{TAG}.md
"""
from __future__ import annotations

import argparse
import html
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ART_DIR = REPO_ROOT / "artifacts" / "dmn_ego_v9"
DOC_DIR = REPO_ROOT / "docs" / "dmn_ego_v9"
FIG_DIR = DOC_DIR / "figures"

TRAIT_KEYS = (
    "risk_aversion",
    "exploration_drive",
    "conservation_bias",
    "metacog_trust",
    "social_openness",
    "shift_reactivity",
    "self_consistency",
    "calibration_bias",
)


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


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}


def _metacog_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "n_turns": 0,
            "mean_reward": 0.0,
            "live_auroc2": 0.5,
            "live_brier": 0.0,
            "live_ece": 0.0,
            "action_counts": {},
            "action_entropy": 0.0,
            "evitar_pct": 0.0,
            "fok_pct": 0.0,
            "semantic_conflict_pct": 0.0,
            "mean_ent": 0.0,
            "mean_lambda": 0.0,
            "mean_coherence": 0.0,
            "mean_retro_err": 0.0,
            "regimes": {},
            "max_trace_err": 0.0,
            "max_povm_err": 0.0,
            "max_bond_dim": 0,
        }
    acts = Counter(str(r.get("mpo_action", "")) for r in rows if r.get("mpo_action"))
    exps = [float(r.get("mpo_expected_reward", 0.5)) for r in rows]
    obss = [float(r.get("mpo_observed_reward", 0.5)) for r in rows]
    lbls = [1 if o >= 0.5 else 0 for o in obss]
    fok_n = sum(1 for r in rows if r.get("turn_mode") == "FOK_SELF_MEMORY_RECALL")
    confl_n = sum(1 for r in rows if r.get("semantic_conflict"))
    return {
        "n_turns": len(rows),
        "mean_reward": round(float(np.mean(obss)), 4),
        "live_auroc2": round(_auroc(exps, lbls), 4),
        "live_brier": round(float(np.mean([(e - o) ** 2 for e, o in zip(exps, obss)])), 4),
        "live_ece": round(_ece(exps, obss), 4),
        "action_counts": dict(acts),
        "action_entropy": round(_entropy_norm(dict(acts), 4), 4),
        "evitar_pct": round(100.0 * acts.get("evitar", 0) / max(1, len(rows)), 1),
        "fok_pct": round(100.0 * fok_n / max(1, len(rows)), 1),
        "semantic_conflict_pct": round(100.0 * confl_n / max(1, len(rows)), 1),
        "mean_ent": round(float(np.mean([float(r.get("mpo_entanglement_entropy", 0.0)) for r in rows])), 4),
        "mean_lambda": round(float(np.mean([float(r.get("mpo_lambda", 0.44)) for r in rows])), 4),
        "mean_coherence": round(float(np.mean([float(r.get("mpo_coherence", 0.5)) for r in rows])), 4),
        "mean_retro_err": round(float(np.mean([float(r.get("mpo_retro_error", 0.0)) for r in rows])), 4),
        "regimes": dict(Counter(str(r.get("mpo_regime", "")) for r in rows if r.get("mpo_regime"))),
        "max_trace_err": float(max(float(r.get("mpo_trace_err", 0.0)) for r in rows)),
        "max_povm_err": float(max(float(r.get("mpo_povm_completeness_err", 0.0)) for r in rows)),
        "max_bond_dim": int(max(int(r.get("mpo_bond_dim", 0)) for r in rows)),
    }


def _ego_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "n_turns": 0,
            "eps_self_mean": 0.0,
            "action_pred_acc": 0.0,
            "conf_err_mean": 0.0,
            "eps_social_mean": 0.0,
            "tom_error_mean": 0.0,
            "dissonance_mean": 0.0,
            "autobiographical_coherence": 1.0,
            "identity_retention": 1.0,
            "self_uncertainty": 0.65,
        }
    return {
        "n_turns": len(rows),
        "eps_self_mean": round(float(np.mean([float(r.get("eps_self", 0.0)) for r in rows])), 4),
        "action_pred_acc": round(float(np.mean([float(r.get("action_hit", 0.0)) for r in rows])), 4),
        "conf_err_mean": round(float(np.mean([float(r.get("conf_err", 0.0)) for r in rows])), 4),
        "eps_social_mean": round(float(np.mean([float(r.get("eps_social", 0.0)) for r in rows])), 4),
        "tom_error_mean": round(float(np.mean([float(r.get("tom_error", 0.0)) for r in rows])), 4),
        "dissonance_mean": round(float(np.mean([float(r.get("dissonance", 0.0)) for r in rows])), 4),
        "autobiographical_coherence": round(float(rows[-1].get("coherence", 1.0)), 4),
        "identity_retention": round(float(rows[-1].get("identity_retention", 1.0)), 4),
        "self_uncertainty": round(float(rows[-1].get("self_uncertainty", 0.65)), 4),
    }


def _quartiles(rows: List[Dict[str, Any]], fn: Any) -> Dict[str, Dict[str, Any]]:
    n = len(rows)
    if n < 4:
        return {"Q1": fn(rows)}
    out: Dict[str, Dict[str, Any]] = {}
    for q in range(4):
        lo = (q * n) // 4
        hi = ((q + 1) * n) // 4 if q < 3 else n
        out[f"Q{q+1}"] = fn(rows[lo:hi])
    return out


def _polyline(vals: List[float], x0: float, y0: float, pw: float, ph: float, vmin: float, vmax: float) -> str:
    if not vals:
        return ""
    span = max(vmax - vmin, 1e-6)
    pts = []
    n = len(vals)
    for i, v in enumerate(vals):
        px = x0 + (pw * i / max(1, n - 1))
        py = y0 + ph - ph * max(0.0, min(1.0, (v - vmin) / span))
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_svg(res: Dict[str, Any], fig_path: Path) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 820
    hrs = res["active_hours"]
    meta_q = res["metacog_quartiles"]
    ego_q = res["ego_quartiles"]
    q_keys = [k for k in ("Q1", "Q2", "Q3", "Q4") if k in meta_q and k in ego_q]
    sleeps = res.get("sleep_series", [])
    t_init = res["ego_global"].get("initial_traits", {})
    t_fin = res["ego_global"].get("final_traits", {})

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="640" y="34" fill="#f8fafc" font-family="sans-serif" font-size="20" font-weight="bold" text-anchor="middle">QUANTUM-METACOG-DMN-EGO v9.0 ({res["tag"].upper()}) — Evolución en Vivo (Qwen2.5-1.5B)</text>',
        f'<text x="640" y="55" fill="#94a3b8" font-family="sans-serif" font-size="12" text-anchor="middle">Cómputo activo: {hrs:.2f} h | Sueños: #{res["baseline_sleeps"]}→#{res["final_sleeps"]} (+{res["new_sleeps"]}) | Turnos: {res["session_turns"]} | Ego desc: {res["ego_global"]["ego_descriptions_count"]} (LLM OK={res["ego_global"]["llm_verbalized_ok_count"]})</text>',
    ]

    def panel(px: int, py: int, pw: int, ph: int, title: str) -> None:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#1e293b" stroke="#334155"/>')
        lines.append(f'<text x="{px + 14}" y="{py + 22}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">{html.escape(title)}</text>')

    # Panel 1: Metacognición Q1..Q4
    panel(24, 78, 396, 330, "1. Metacognición MPO v8.1 (Q1→Q4)")
    for idx, qk in enumerate(q_keys):
        bx = 64 + idx * 82
        rew = float(meta_q[qk].get("mean_reward", 0.0))
        auc = float(meta_q[qk].get("live_auroc2", 0.5))
        br = float(meta_q[qk].get("live_brier", 0.0))
        rh = 210 * max(0.0, min(1.0, rew))
        ah = 210 * max(0.0, min(1.0, auc))
        bh = 210 * max(0.0, min(1.0, br))
        lines.append(f'<rect x="{bx}" y="{350-rh:.1f}" width="18" height="{rh:.1f}" fill="#38bdf8" rx="3"/>')
        lines.append(f'<rect x="{bx+20}" y="{350-ah:.1f}" width="18" height="{ah:.1f}" fill="#34d399" rx="3"/>')
        lines.append(f'<rect x="{bx+40}" y="{350-bh:.1f}" width="18" height="{bh:.1f}" fill="#fb7185" rx="3"/>')
        lines.append(f'<text x="{bx+29}" y="370" fill="#cbd5e1" font-family="sans-serif" font-size="11" text-anchor="middle">{qk}</text>')
        lines.append(f'<text x="{bx+9}" y="{344-rh:.1f}" fill="#7dd3fc" font-family="sans-serif" font-size="9" text-anchor="middle">{rew:.2f}</text>')
        lines.append(f'<text x="{bx+29}" y="{344-ah:.1f}" fill="#6ee7b7" font-family="sans-serif" font-size="9" text-anchor="middle">{auc:.2f}</text>')
    lines.append('<text x="44" y="395" fill="#94a3b8" font-family="sans-serif" font-size="10">■ Recompensa (azul)  ■ AUROC2 vivo (verde)  ■ Brier (rosa)</text>')

    # Panel 2: Ego eps_self y precisión de autopredicción Q1..Q4
    panel(442, 78, 396, 330, "2. Ego Predictivo v9: eps_self y Hit (Q1→Q4)")
    for idx, qk in enumerate(q_keys):
        bx = 486 + idx * 82
        eps = float(ego_q[qk].get("eps_self_mean", 0.0))
        hit = float(ego_q[qk].get("action_pred_acc", 0.0))
        eh = 210 * max(0.0, min(1.0, eps))
        hh = 210 * max(0.0, min(1.0, hit))
        lines.append(f'<rect x="{bx}" y="{350-eh:.1f}" width="24" height="{eh:.1f}" fill="#f59e0b" rx="3"/>')
        lines.append(f'<rect x="{bx+28}" y="{350-hh:.1f}" width="24" height="{hh:.1f}" fill="#a78bfa" rx="3"/>')
        lines.append(f'<text x="{bx+26}" y="370" fill="#cbd5e1" font-family="sans-serif" font-size="11" text-anchor="middle">{qk}</text>')
        lines.append(f'<text x="{bx+12}" y="{344-eh:.1f}" fill="#fcd34d" font-family="sans-serif" font-size="9" text-anchor="middle">{eps:.2f}</text>')
        lines.append(f'<text x="{bx+40}" y="{344-hh:.1f}" fill="#ddd6fe" font-family="sans-serif" font-size="9" text-anchor="middle">{hit:.2f}</text>')
    lines.append('<text x="462" y="395" fill="#94a3b8" font-family="sans-serif" font-size="10">■ eps_self ↓ (ámbar)  ■ Precisión autopredicción ↑ (violeta)</text>')

    # Panel 3: Coherencia Autobiográfica, Retención de Identidad y Replay en Sueños
    panel(860, 78, 396, 330, "3. Continuidad del Ego por Sueño")
    if sleeps:
        cohs = [float(s.get("autobiographical_coherence", 1.0)) for s in sleeps]
        rets = [float(s.get("identity_retention", 1.0)) for s in sleeps]
        ress = [float(s.get("dissonance_resolution_rate", 0.0)) for s in sleeps]
        lines.append(f'<polyline fill="none" stroke="#34d399" stroke-width="2.5" points="{_polyline(cohs, 886, 128, 344, 210, 0.0, 1.05)}"/>')
        lines.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{_polyline(rets, 886, 128, 344, 210, 0.0, 1.05)}"/>')
        lines.append(f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.0" stroke-dasharray="5,4" points="{_polyline(ress, 886, 128, 344, 210, 0.0, 1.05)}"/>')
        lines.append(f'<text x="886" y="362" fill="#cbd5e1" font-family="sans-serif" font-size="10">Sueño #{sleeps[0]["sleep_id"]}</text>')
        lines.append(f'<text x="1230" y="362" fill="#cbd5e1" font-family="sans-serif" font-size="10" text-anchor="end">Sueño #{sleeps[-1]["sleep_id"]}</text>')
    else:
        lines.append('<text x="1058" y="240" fill="#94a3b8" font-family="sans-serif" font-size="12" text-anchor="middle">Esperando primer sueño v9…</text>')
    lines.append('<text x="880" y="395" fill="#94a3b8" font-family="sans-serif" font-size="10">─ Coherencia (verde)  ─ Retención ID (azul)  ╌ Resol. reposo (ámbar)</text>')

    # Panel 4: Fricción Social & Error ToM (Q1..Q4)
    panel(24, 430, 396, 355, "4. Fricción Intersubjetiva y ToM (Q1→Q4)")
    for idx, qk in enumerate(q_keys):
        bx = 68 + idx * 82
        esoc = float(ego_q[qk].get("eps_social_mean", 0.0))
        tom = float(ego_q[qk].get("tom_error_mean", 0.0))
        sh = 230 * max(0.0, min(1.0, esoc))
        th = 230 * max(0.0, min(1.0, tom))
        lines.append(f'<rect x="{bx}" y="{720-sh:.1f}" width="24" height="{sh:.1f}" fill="#fb923c" rx="3"/>')
        lines.append(f'<rect x="{bx+28}" y="{720-th:.1f}" width="24" height="{th:.1f}" fill="#2dd4bf" rx="3"/>')
        lines.append(f'<text x="{bx+26}" y="740" fill="#cbd5e1" font-family="sans-serif" font-size="11" text-anchor="middle">{qk}</text>')
        lines.append(f'<text x="{bx+12}" y="{714-sh:.1f}" fill="#fdba74" font-family="sans-serif" font-size="9" text-anchor="middle">{esoc:.2f}</text>')
        lines.append(f'<text x="{bx+40}" y="{714-th:.1f}" fill="#99f6e4" font-family="sans-serif" font-size="9" text-anchor="middle">{tom:.3f}</text>')
    lines.append('<text x="44" y="768" fill="#94a3b8" font-family="sans-serif" font-size="10">■ eps_social (naranja)  ■ Error ToM (turquesa)</text>')

    # Panel 5: Rasgos del Ego (Inicial vs Final)
    panel(442, 430, 396, 355, "5. Rasgos del Ego M_self (Inicial vs Final)")
    for idx, tk in enumerate(TRAIT_KEYS):
        ry = 472 + idx * 36
        vi = float(t_init.get(tk, 0.5))
        vf = float(t_fin.get(tk, 0.5))
        wi = 210 * max(0.0, min(1.0, vi))
        wf = 210 * max(0.0, min(1.0, vf))
        lines.append(f'<text x="458" y="{ry+11}" fill="#cbd5e1" font-family="sans-serif" font-size="10">{tk[:16]}</text>')
        lines.append(f'<rect x="576" y="{ry}" width="{wi:.1f}" height="8" fill="#64748b" rx="2"/>')
        lines.append(f'<rect x="576" y="{ry+10}" width="{wf:.1f}" height="8" fill="#818cf8" rx="2"/>')
        lines.append(f'<text x="794" y="{ry+16}" fill="#e2e8f0" font-family="sans-serif" font-size="9">{vi:.2f}→{vf:.2f}</text>')
    lines.append('<text x="462" y="768" fill="#94a3b8" font-family="sans-serif" font-size="10">■ Inicial (gris)  ■ Final (índigo)</text>')

    # Panel 6: Invariantes Físicos y Distribución de Acciones
    panel(860, 430, 396, 355, "6. Acciones MPO e Invariantes Físicos")
    acts = res["metacog_global"].get("action_counts", {})
    tot_a = max(1, sum(acts.values()))
    act_colors = {"nutrientes": "#34d399", "explorar": "#38bdf8", "evitar": "#fb7185", "conservar": "#a78bfa"}
    for idx, ak in enumerate(("nutrientes", "explorar", "evitar", "conservar")):
        ry = 480 + idx * 38
        pct = float(acts.get(ak, 0)) / tot_a
        bw = 230 * pct
        lines.append(f'<text x="878" y="{ry+13}" fill="#cbd5e1" font-family="sans-serif" font-size="11">{ak}</text>')
        lines.append(f'<rect x="965" y="{ry}" width="{bw:.1f}" height="16" fill="{act_colors[ak]}" rx="3"/>')
        lines.append(f'<text x="1204" y="{ry+13}" fill="#f8fafc" font-family="sans-serif" font-size="10">{pct*100:.1f}%</text>')
    mg = res["metacog_global"]
    lines.append(f'<text x="878" y="655" fill="#7dd3fc" font-family="sans-serif" font-size="11">max |Tr(ρ)-1| = {mg["max_trace_err"]:.2e}</text>')
    lines.append(f'<text x="878" y="677" fill="#7dd3fc" font-family="sans-serif" font-size="11">max ||∑M†M-I|| = {mg["max_povm_err"]:.2e}</text>')
    lines.append(f'<text x="878" y="699" fill="#6ee7b7" font-family="sans-serif" font-size="11">χ_max = {mg["max_bond_dim"]}/8 | Dale viol. = {res["system_state"]["total_dale_violations"]}</text>')
    lines.append(f'<text x="878" y="721" fill="#cbd5e1" font-family="sans-serif" font-size="11">RetCore = {res["system_state"]["rust_core_retention_acc"]*100:.1f}% | HeldOut = {res["system_state"]["llm_unseen_heldout_bpb"]:.4f} BPB</text>')
    lines.append(f'<text x="878" y="743" fill="#cbd5e1" font-family="sans-serif" font-size="11">Bóveda = {res["system_state"]["vault_total_concepts"]} conceptos | HTTP OK = {res["llm_http_calls_ok"]}</text>')
    lines.append('<text x="878" y="768" fill="#94a3b8" font-family="sans-serif" font-size="10">Alcance: conciencia funcional / de acceso (no qualia)</text>')

    lines.append("</svg>")
    fig_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _blockquote(text: str) -> str:
    clean = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    if not clean:
        return "> *(sin texto)*"
    return "\n>\n".join(f"> {ln}" for ln in clean)


def _write_autobiography_md(ego_rows: List[Dict[str, Any]], tag: str, out_path: Path) -> None:
    lines = [
        f"# Autobiografía Funcional del Ego — Arquitectura v9.0 (`{tag.upper()}`)",
        "",
        "> **Alcance epistemológico:** Registro cronológico íntegro de las descripciones estructurales ancladas y verbalizadas por `Qwen2.5-1.5B-Instruct` en cada ciclo de sueño. Documentan **conciencia funcional / de acceso** (auto-modelo predictivo $\\mathcal{{M}}_{{\\text{{self}}}}$, rasgos y memoria autobiográfica), **no conciencia fenoménica (*qualia*)**.",
        "",
        f"- **Total de entradas registradas:** `{len(ego_rows)}`",
        "",
    ]
    for rec in ego_rows:
        sid = rec.get("sleep_id", "?")
        em = rec.get("ego_metrics", {})
        mm = rec.get("metacog_metrics", {})
        tr = rec.get("traits", {})
        top_tr = sorted(tr.items(), key=lambda kv: kv[1], reverse=True)[:4]
        top_tr_s = ", ".join(f"`{k}={v:.3f}`" for k, v in top_tr)
        rp = rec.get("regime_predictions", {})
        rp_s = ", ".join(f"`{k}->{v.get('dominant_action')}({v.get('dominant_prob',0):.2f})`" for k, v in rp.items())
        concepts = ", ".join(rec.get("recent_concepts", [])[:5]) or "sin conceptos nuevos"
        lines.extend(
            [
                f"## Sueño #{sid} · Turno DMN `{rec.get('total_turns', 0)}` · `{rec.get('timestamp', '')}`",
                f"- **SHA-256 `M_self`:** `{str(rec.get('self_model_sha256', ''))[:16]}` · **LLM OK:** `{rec.get('llm_verbalized_ok', False)}` · **Citas numéricas ancladas:** `{rec.get('grounding_numeric_hits', 0)}`",
                f"- **Ego:** `eps_self={em.get('eps_self_mean', 0):.4f}`, `hit={em.get('action_hit_rate', 0)*100:.1f}%`, `coh={em.get('autobiographical_coherence', 1):.4f}`, `ret_id={em.get('identity_retention', 1):.4f}`, `resol_reposo={em.get('dissonance_resolution_rate', 0)*100:.1f}%`, `replay={em.get('replay_err_before', 0):.4f}->{em.get('replay_err_after', 0):.4f}`, `eps_social={em.get('eps_social_mean', 0):.4f}`, `ToM={em.get('tom_error_mean', 0):.4f}`",
                f"- **Metacognición:** `AUROC2={mm.get('auroc2_meta', 0.5):.3f}` (`ID={mm.get('auroc2_id_meta', 0.5):.3f}`), `ECE={mm.get('ece_meta', 0):.3f}`, `Brier={mm.get('brier_meta', 0):.3f}`, `RetCore={mm.get('rust_core_retention_acc', 1)*100:.1f}%`, `HeldOut={mm.get('llm_unseen_heldout_bpb', 0):.4f} BPB`",
                f"- **Rasgos dominantes:** {top_tr_s}",
                f"- **Predicciones por régimen:** {rp_s}",
                f"- **Conceptos recientes:** {concepts}",
                "",
                "**Autodescripción verbalizada (`Qwen2.5-1.5B`):**",
                "",
                _blockquote(rec.get("llm_verbalized_ego_description_es", "")),
                "",
                f"*Perfil estructural anclado:* {rec.get('grounded_ego_description_es', '').strip()}",
                "",
                "---",
                "",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report_md(res: Dict[str, Any], ego_rows: List[Dict[str, Any]], report_path: Path, fig_rel: str, auto_rel: str) -> None:
    mg = res["metacog_global"]
    eg = res["ego_global"]
    ss = res["system_state"]
    mq = res["metacog_quartiles"]
    eq = res["ego_quartiles"]

    def q_line(qk: str) -> str:
        m = mq[qk]
        e = eq[qk]
        return (
            f"| `{qk}` | `{m['n_turns']}` | `{m['mean_reward']:.4f}` | `{m['live_auroc2']:.4f}` | "
            f"`{m['live_brier']:.4f}` | `{m['live_ece']:.4f}` | `{e['eps_self_mean']:.4f}` | "
            f"`{e['action_pred_acc']*100:.1f}%` | `{e['eps_social_mean']:.4f}` | `{e['tom_error_mean']:.4f}` |"
        )

    milestones: List[tuple[str, Dict[str, Any]]] = []
    if ego_rows:
        milestones.append(("Inicio", ego_rows[0]))
        if len(ego_rows) >= 3:
            milestones.append(("Punto medio", ego_rows[len(ego_rows) // 2]))
        if len(ego_rows) >= 2:
            milestones.append(("Final", ego_rows[-1]))

    milestone_md: List[str] = []
    for label, rec in milestones:
        em = rec.get("ego_metrics", {})
        mm = rec.get("metacog_metrics", {})
        milestone_md.extend(
            [
                f"### {label} — Sueño `#{rec.get('sleep_id')}` (turno DMN `{rec.get('total_turns')}`)",
                f"- `eps_self={em.get('eps_self_mean', 0):.4f}` · `hit={em.get('action_hit_rate', 0)*100:.1f}%` · `coh={em.get('autobiographical_coherence', 1):.4f}` · `ret_id={em.get('identity_retention', 1):.4f}` · `AUROC2={mm.get('auroc2_meta', 0.5):.3f}` · `LLM_OK={rec.get('llm_verbalized_ok')}` · `hits={rec.get('grounding_numeric_hits')}`",
                _blockquote(rec.get("llm_verbalized_ego_description_es", "")),
                "",
            ]
        )

    trait_rows = []
    ti = eg.get("initial_traits", {})
    tf = eg.get("final_traits", {})
    for tk in TRAIT_KEYS:
        vi = float(ti.get(tk, 0.5))
        vf = float(tf.get(tk, 0.5))
        trait_rows.append(f"| `{tk}` | `{vi:.4f}` | `{vf:.4f}` | `{vf - vi:+.4f}` |")

    md = f"""# Reporte Longitudinal en Vivo — `QUANTUM-METACOG-DMN-EGO v9.0` (`{res['tag'].upper()}`)

> **Rama:** `feat/v9-dmn-ego-architecture` · **Duración activa:** **`{res['active_hours']:.2f} h`** (`{res['active_seconds']:.1f} s`) · **Sueños:** `#{res['baseline_sleeps']} → #{res['final_sleeps']}` (`+{res['new_sleeps']}`) · **Turnos de sesión:** `{res['session_turns']}` · **Backend:** `Qwen2.5-1.5B-Instruct` local (`HTTP OK = {res['llm_http_calls_ok']}`, `fallbacks = {res['llm_http_fallbacks']}`).  
> **Alcance epistemológico:** Documenta **conciencia funcional / de acceso** (metacognición `MPO-POVM-Zenón v8.1` + auto-modelo predictivo $\\mathcal{{M}}_{{\\text{{self}}}}$ + memoria autobiográfica + fricción social). **No afirma ni demuestra conciencia fenoménica (*qualia*).**

![Evolución en vivo v9 DMN/Ego]({fig_rel})

---

## 1. Resumen Global: Metacognición y Ego

| Eje | Métrica | Valor |
| :--- | :--- | :---: |
| **Metacognición MPO v8.1** | Recompensa media / `AUROC2` vivo | **`{mg['mean_reward']:.4f}`** / **`{mg['live_auroc2']:.4f}`** |
| **Metacognición MPO v8.1** | `Brier` vivo / `ECE` vivo | **`{mg['live_brier']:.4f}`** / **`{mg['live_ece']:.4f}`** |
| **Metacognición MPO v8.1** | Diversidad `H_act` / `% evitar` / `% FOK` / `% conflicto` | `{mg['action_entropy']:.4f}` / `{mg['evitar_pct']:.1f}%` / `{mg['fok_pct']:.1f}%` / `{mg['semantic_conflict_pct']:.1f}%` |
| **Metacognición `ECHO-AST-3L`** | `AUROC2_meta` / `AUROC2_ID` / `ECE_meta` / `Brier_meta` | **`{ss['metacog_auroc2_meta']:.4f}`** / `{ss['metacog_auroc2_id_meta']:.4f}` / `{ss['metacog_ece_meta']:.4f}` / `{ss['metacog_brier_meta']:.4f}` |
| **Retención Cortical** | `RetCore` / `Res128` / `RetTri128D` / `HeldOut BPB` | **`{ss['rust_core_retention_acc']*100:.1f}%`** / `{ss['rust_residual128_retention_acc']*100:.1f}%` / `{ss['rust_dual_pathway_text_retention_acc']*100:.1f}%` / **`{ss['llm_unseen_heldout_bpb']:.4f}`** |
| **Ego Predictivo v9** | $\\epsilon_{{\\text{{self}}}}$ media (`Q1 → Q4`, cambio %) | **`{eg['eps_self_mean']:.4f}`** (`{eg['eps_self_q1']:.4f} → {eg['eps_self_q4']:.4f}`, `{eg['eps_self_reduction_pct']:+.1f}%`) |
| **Ego Predictivo v9** | Precisión autopredicción de acción / `conf_err` | **`{eg['action_pred_acc']*100:.1f}%`** / `{eg['conf_err_mean']:.4f}` |
| **Ego Predictivo v9** | Coherencia autobiográfica / Retención de identidad | **`{eg['autobiographical_coherence']:.4f}`** / **`{eg['identity_retention']:.4f}`** |
| **Ego Predictivo v9** | Resolución en reposo (`replay_err`) | `{eg['dissonance_resolution_rate']*100:.1f}%` (`{eg['replay_err_before']:.4f} → {eg['replay_err_after']:.4f}`) |
| **Fricción Intersubjetiva** | $\\epsilon_{{\\text{{social}}}}$ media / Error ToM | `{eg['eps_social_mean']:.4f}` / `{eg['tom_error_mean']:.4f}` |
| **Autodescripciones del Ego** | Total sueños / Verbalizadas LLM OK / Citas numéricas medias | `{eg['ego_descriptions_count']}` / `{eg['llm_verbalized_ok_count']}` / `{eg['mean_grounding_numeric_hits']:.2f}` |
| **Invariantes físicos & Dale** | `max|Tr(ρ)-1|` / `POVM err` / `χ_max` / `Dale viol.` | `{mg['max_trace_err']:.2e}` / `{mg['max_povm_err']:.2e}` / `{mg['max_bond_dim']}/8` / **`{ss['total_dale_violations']}`** |

---

## 2. Evolución por Cuartiles (`Q1 → Q4`)

| Cuartil | Turnos | Recomp. | `AUROC2` | `Brier` | `ECE` | `eps_self` ↓ | `Hit` ↑ | `eps_social` | `ToM err` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(q_line(qk) for qk in mq.keys() if qk in eq)}

---

## 3. Evolución de los Rasgos del Ego (`M_self`)

| Rasgo | Inicial | Final | Cambio |
| :--- | :---: | :---: | :---: |
{chr(10).join(trait_rows)}

---

## 4. Hitos de la Descripción del Ego (Autobiografía completa en [`{auto_rel}`]({auto_rel}))

{chr(10).join(milestone_md) if milestone_md else "*Aún no se registran ciclos de sueño v9.*"}

---

## 5. Interpretación Honesta

- La corrida combina la capa **metacognitiva causal** (`QUANTUM-METACOG v8.1`, ciega pre-LLM respecto a `ext_conflict`) con la capa **DMN / Ego Predictivo v9.0** que predice su propia conducta antes del paso Rust, actualiza $\\mathcal{{M}}_{{\\text{{self}}}}$ con ancla EWC y consolida contradicciones en reposo en cada sueño.
- Las **autodescripciones del Ego** en [`{auto_rel}`]({auto_rel}) se construyen en dos planos: (1) un resumen estructural determinista 100 % anclado en los vectores de rasgos, predicciones por régimen y métricas reales, y (2) una verbalización funcional en primera persona generada por `Qwen2.5-1.5B-Instruct` auditada por `grounding_numeric_hits`.
- **Límite epistemológico:** Esto demuestra persistencia, calibración metacognitiva y auto-modelado predictivo funcional, **no experiencia subjetiva ni *qualia***.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-dir", type=str, required=True)
    ap.add_argument("--start-epoch", type=float, default=0.0)
    ap.add_argument("--baseline-sleeps", type=int, default=0)
    ap.add_argument("--baseline-turns", type=int, default=0)
    ap.add_argument("--active-seconds", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="10h")
    args = ap.parse_args()

    live_dir = Path(args.live_dir)
    st = _load_json(live_dir / "live_status.json")
    all_dlg = _load_jsonl(live_dir / "live_dialogue_transcript_v3.jsonl")
    dlg_rows = [r for r in all_dlg if int(r.get("turn", 0)) > int(args.baseline_turns) and r.get("arch_mode") == "v8_mpo_povm"]
    ego_trace = [r for r in _load_jsonl(live_dir / "dmn_ego_v9_live_trace.jsonl") if int(r.get("turn", 0)) > int(args.baseline_turns)]
    ego_descs = [r for r in _load_jsonl(live_dir / "ego_descriptions_v9_live.jsonl") if int(r.get("sleep_id", 0)) > int(args.baseline_sleeps)]
    sleeps = [r for r in _load_jsonl(live_dir / "sleep_ledger_v3.jsonl") if int(r.get("sleep_id", 0)) > int(args.baseline_sleeps)]

    mc_global = _metacog_metrics(dlg_rows)
    mc_q = _quartiles(dlg_rows, _metacog_metrics)
    eg_global = _ego_metrics(ego_trace)
    eg_q = _quartiles(ego_trace, _ego_metrics)

    q1_eps = float(eg_q.get("Q1", {}).get("eps_self_mean", eg_global["eps_self_mean"]))
    q4_eps = float(eg_q.get("Q4", {}).get("eps_self_mean", eg_global["eps_self_mean"]))
    eps_red_pct = 100.0 * (q1_eps - q4_eps) / max(q1_eps, 1e-6) if ego_trace else 0.0

    last_sleep = sleeps[-1] if sleeps else st.get("last_sleep_report", {}) or {}
    ma = st.get("metacog_audit", {}) or {}
    ego_status = st.get("dmn_ego_v9", {}) or {}

    sleep_series = []
    for rec in ego_descs:
        em = rec.get("ego_metrics", {})
        sleep_series.append(
            {
                "sleep_id": int(rec.get("sleep_id", 0)),
                "total_turns": int(rec.get("total_turns", 0)),
                "eps_self_mean": float(em.get("eps_self_mean", 0.0)),
                "action_hit_rate": float(em.get("action_hit_rate", 0.0)),
                "autobiographical_coherence": float(em.get("autobiographical_coherence", 1.0)),
                "identity_retention": float(em.get("identity_retention", 1.0)),
                "dissonance_resolution_rate": float(em.get("dissonance_resolution_rate", 0.0)),
                "replay_err_before": float(em.get("replay_err_before", 0.0)),
                "replay_err_after": float(em.get("replay_err_after", 0.0)),
                "eps_social_mean": float(em.get("eps_social_mean", 0.0)),
                "tom_error_mean": float(em.get("tom_error_mean", 0.0)),
            }
        )

    res_rate = float(np.mean([s["dissonance_resolution_rate"] for s in sleep_series])) if sleep_series else 0.0
    rep_b = float(np.mean([s["replay_err_before"] for s in sleep_series])) if sleep_series else 0.0
    rep_a = float(np.mean([s["replay_err_after"] for s in sleep_series])) if sleep_series else 0.0
    llm_ok_n = sum(1 for r in ego_descs if r.get("llm_verbalized_ok"))
    mean_hits = float(np.mean([int(r.get("grounding_numeric_hits", 0)) for r in ego_descs])) if ego_descs else 0.0

    init_traits = ego_descs[0].get("traits", {}) if ego_descs else ego_status.get("traits", {})
    fin_traits = ego_descs[-1].get("traits", {}) if ego_descs else ego_status.get("traits", {})

    eg_global.update(
        {
            "eps_self_q1": round(q1_eps, 4),
            "eps_self_q4": round(q4_eps, 4),
            "eps_self_reduction_pct": round(eps_red_pct, 2),
            "dissonance_resolution_rate": round(res_rate, 4),
            "replay_err_before": round(rep_b, 4),
            "replay_err_after": round(rep_a, 4),
            "ego_descriptions_count": len(ego_descs),
            "llm_verbalized_ok_count": llm_ok_n,
            "mean_grounding_numeric_hits": round(mean_hits, 2),
            "initial_traits": init_traits,
            "final_traits": fin_traits,
        }
    )

    final_sleeps = int(st.get("total_sleeps", args.baseline_sleeps))
    res: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "QUANTUM-METACOG-DMN-EGO v9.0",
        "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
        "tag": args.tag,
        "live_dir": str(live_dir),
        "active_seconds": round(float(args.active_seconds), 1),
        "active_hours": round(float(args.active_seconds) / 3600.0, 3),
        "baseline_sleeps": int(args.baseline_sleeps),
        "final_sleeps": final_sleeps,
        "new_sleeps": max(0, final_sleeps - int(args.baseline_sleeps)),
        "baseline_turns": int(args.baseline_turns),
        "session_turns": len(dlg_rows),
        "ego_trace_turns": len(ego_trace),
        "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
        "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
        "system_state": {
            "metacog_auroc2_meta": round(float(ma.get("auroc2_meta", last_sleep.get("metacog_auroc2_meta", 0.5))), 4),
            "metacog_auroc2_id_meta": round(float(ma.get("auroc2_id_meta", last_sleep.get("metacog_auroc2_id_meta", 0.5))), 4),
            "metacog_ece_meta": round(float(ma.get("ece_meta", last_sleep.get("metacog_ece_meta", 0.0))), 4),
            "metacog_brier_meta": round(float(ma.get("brier_meta", last_sleep.get("metacog_brier_meta", 0.0))), 4),
            "rust_core_retention_acc": round(float(last_sleep.get("rust_core_retention_acc", 1.0)), 4),
            "rust_residual128_retention_acc": round(float(last_sleep.get("rust_residual128_retention_acc", 1.0)), 4),
            "rust_dual_pathway_text_retention_acc": round(float(last_sleep.get("rust_dual_pathway_text_retention_acc", 1.0)), 4),
            "llm_unseen_heldout_bpb": round(float(st.get("llm_cortex_heldout_bpb_current", last_sleep.get("llm_unseen_heldout_bpb", 0.0))), 4),
            "vault_total_concepts": int(st.get("vault_2048d_concepts", last_sleep.get("vault_total_concepts", 0))),
            "total_dale_violations": int(st.get("total_dale_violations", 0)),
        },
        "metacog_global": mc_global,
        "metacog_quartiles": mc_q,
        "ego_global": eg_global,
        "ego_quartiles": eg_q,
        "sleep_series": sleep_series,
    }

    ART_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)

    json_path = ART_DIR / f"live_v9_dmn_ego_{args.tag}_results.json"
    fig_path = FIG_DIR / f"fig16_live_v9_dmn_ego_{args.tag}.svg"
    report_path = DOC_DIR / f"LIVE_V9_DMN_EGO_{args.tag.upper()}_REPORT.md"
    auto_path = DOC_DIR / f"EGO_AUTOBIOGRAFIA_V9_{args.tag.upper()}.md"

    json_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_svg(res, fig_path)
    _write_autobiography_md(ego_descs, args.tag, auto_path)
    _write_report_md(
        res,
        ego_descs,
        report_path,
        fig_rel=f"figures/{fig_path.name}",
        auto_rel=auto_path.name,
    )
    print(
        f"[ANALYZE V9 LIVE] tag={args.tag} hrs={res['active_hours']:.2f} "
        f"turns={len(dlg_rows)} sleeps=+{res['new_sleeps']} ego_descs={len(ego_descs)} -> {report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
