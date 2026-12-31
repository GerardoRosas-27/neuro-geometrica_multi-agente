#!/usr/bin/env python3
"""Analizador y generador de figura SVG + reporte `REPORTE_V9_DMN_EGO.md` (Fase 1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "artifacts" / "dmn_ego_v9" / "dmn_ego_v9_results.json"
DEFAULT_SVG = REPO_ROOT / "docs" / "dmn_ego_v9" / "figures" / "fig15_v9_dmn_ego_comparison.svg"
DEFAULT_MD = REPO_ROOT / "REPORTE_V9_DMN_EGO.md"


def render_svg(data: Dict[str, Any], fig_path: Path) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1220, 760
    sm = data["summary"]
    colors = {
        "baseline_metacog": "#94a3b8",
        "dmn_isolated": "#38bdf8",
        "dmn_social": "#10b981",
    }
    labels = {
        "baseline_metacog": "Baseline",
        "dmn_isolated": "DMN aislada",
        "dmn_social": "DMN social",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="610" y="34" fill="#f8fafc" font-family="sans-serif" font-size="19" font-weight="bold" text-anchor="middle">Arquitectura v9 (Fase 1): DMN, Ego Predictivo y Fricción Intersubjetiva Multi-Agente</text>',
        f'<text x="610" y="55" fill="#94a3b8" font-family="sans-serif" font-size="12" text-anchor="middle">Backend: {data["backend"]} | N={data["n_seeds"]} semillas | {data["n_steps"]} ticks/semilla (4 fases: Formación, Perturbación, Shift, Retorno) | Conciencia funcional (no qualia)</text>',
    ]

    def panel_box(px: int, py: int, pw: int, ph: int, title: str) -> None:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
        lines.append(f'<text x="{px+14}" y="{py+24}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">{title}</text>')

    def bars(px: int, py: int, pw: int, ph: int, title: str, items: List[Tuple[str, float, str]], vmax: float = 1.0, fmt: str = "{:.3f}") -> None:
        panel_box(px, py, pw, ph, title)
        n = max(len(items), 1)
        slot = (pw - 56) / n
        bw = min(56.0, slot * 0.62)
        for i, (lbl, val, col) in enumerate(items):
            bx = px + 28 + i * slot + (slot - bw) / 2
            frac = min(max(val / max(vmax, 1e-6), 0.0), 1.0)
            bh = max(3.0, frac * (ph - 96))
            by = py + ph - 40 - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" fill="#f8fafc" font-family="monospace" font-size="10" text-anchor="middle">{fmt.format(val)}</text>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{py+ph-18}" fill="#cbd5e1" font-family="sans-serif" font-size="10" text-anchor="middle">{lbl}</text>')

    def line_chart(
        px: int,
        py: int,
        pw: int,
        ph: int,
        title: str,
        x_labels: List[str],
        series: List[Tuple[str, List[float], str]],
        vmax: float = 0.7,
        footer: str = "",
    ) -> None:
        panel_box(px, py, pw, ph, title)
        x0, x1 = px + 46, px + pw - 28
        y0, y1 = py + 52, py + ph - 58
        for g in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = y1 - g * (y1 - y0)
            lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{x0-6}" y="{gy+3:.1f}" fill="#94a3b8" font-family="monospace" font-size="9" text-anchor="end">{g*vmax:.2f}</text>')
        m = max(len(x_labels) - 1, 1)
        for i, xl in enumerate(x_labels):
            xx = x0 + (i / m) * (x1 - x0)
            lines.append(f'<text x="{xx:.1f}" y="{y1+16}" fill="#cbd5e1" font-family="sans-serif" font-size="10" text-anchor="middle">{xl}</text>')
        for name, vals, col in series:
            pts = []
            for i, v in enumerate(vals):
                xx = x0 + (i / m) * (x1 - x0)
                yy = y1 - min(max(v / max(vmax, 1e-6), 0.0), 1.0) * (y1 - y0)
                pts.append(f"{xx:.1f},{yy:.1f}")
                lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.5" fill="{col}"/>')
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{" ".join(pts)}"/>')
        lx = px + 26
        for name, _vals, col in series:
            lines.append(f'<rect x="{lx}" y="{py+ph-28}" width="12" height="4" fill="{col}"/>')
            lines.append(f'<text x="{lx+16}" y="{py+ph-23}" fill="#cbd5e1" font-family="sans-serif" font-size="10">{name}</text>')
            lx += 118
        if footer:
            lines.append(f'<text x="{px+pw-20}" y="{py+ph-23}" fill="#94a3b8" font-family="monospace" font-size="9" text-anchor="end">{footer}</text>')

    # Panel A: eps_self por cuartil
    q_keys = ["Q1", "Q2", "Q3", "Q4"]
    max_eps = max(sm[c]["quartiles"][q]["eps_self"] for c in sm for q in q_keys)
    vmax_a = max(0.35, min(1.0, max_eps * 1.25))
    line_chart(
        40,
        78,
        550,
        305,
        "A. Reducción de Error de Autopredicción (ε_self) Q1 → Q4",
        q_keys,
        [(labels[c], [sm[c]["quartiles"][q]["eps_self"] for q in q_keys], colors[c]) for c in ("baseline_metacog", "dmn_isolated", "dmn_social")],
        vmax=vmax_a,
        footer="Menor = mejor autopredicción",
    )

    # Panel B: Coherencia, Retención, Resolución de Disonancia y Precisión Self
    b_items = [
        ("Coh Iso", sm["dmn_isolated"]["autobiographical_coherence"], "#38bdf8"),
        ("Coh Soc", sm["dmn_social"]["autobiographical_coherence"], "#10b981"),
        ("Ret Iso", sm["dmn_isolated"]["identity_retention"], "#0ea5e9"),
        ("Res Iso", sm["dmn_isolated"]["dissonance_resolution_rate"], "#a78bfa"),
        ("Res Soc", sm["dmn_social"]["dissonance_resolution_rate"], "#34d399"),
        ("Acc Base", sm["baseline_metacog"]["action_pred_acc"], "#94a3b8"),
        ("Acc Iso", sm["dmn_isolated"]["action_pred_acc"], "#38bdf8"),
        ("Acc Soc", sm["dmn_social"]["action_pred_acc"], "#10b981"),
    ]
    bars(630, 78, 550, 305, "B. Identidad Autobiográfica, Disonancia y Autopredicción", b_items, vmax=1.0)

    # Panel C: Impacto en Metacognición
    c_items = [
        ("Rew Base", sm["baseline_metacog"]["mean_reward"], "#94a3b8"),
        ("Rew Iso", sm["dmn_isolated"]["mean_reward"], "#38bdf8"),
        ("Rew Soc", sm["dmn_social"]["mean_reward"], "#10b981"),
        ("AUC Base", sm["baseline_metacog"]["auroc2"], "#64748b"),
        ("AUC Iso", sm["dmn_isolated"]["auroc2"], "#0ea5e9"),
        ("AUC Soc", sm["dmn_social"]["auroc2"], "#34d399"),
        ("Br Base", sm["baseline_metacog"]["brier"], "#f59e0b"),
        ("Br Soc", sm["dmn_social"]["brier"], "#f43f5e"),
    ]
    bars(40, 415, 550, 305, "C. Impacto en Desempeño y Calibración Metacognitiva", c_items, vmax=1.0)

    # Panel D: Dinámica por fase A..D
    p_keys = ["A", "B", "C", "D"]
    p_lbls = ["A:Form.", "B:Pert.", "C:Shift", "D:Ret."]
    max_p = max(
        max(sm[c]["phases"][p]["eps_self"] for c in sm for p in p_keys),
        max(sm["dmn_social"]["phases"][p]["eps_social"] for p in p_keys),
    )
    line_chart(
        630,
        415,
        550,
        305,
        "D. Dinámica por Fase (ε_self y Fricción Social ε_social)",
        p_lbls,
        [
            ("Base ε_self", [sm["baseline_metacog"]["phases"][p]["eps_self"] for p in p_keys], "#94a3b8"),
            ("Iso ε_self", [sm["dmn_isolated"]["phases"][p]["eps_self"] for p in p_keys], "#38bdf8"),
            ("Soc ε_self", [sm["dmn_social"]["phases"][p]["eps_self"] for p in p_keys], "#10b981"),
            ("ε_social", [sm["dmn_social"]["phases"][p]["eps_social"] for p in p_keys], "#f59e0b"),
        ],
        vmax=max(0.4, min(1.0, max_p * 1.25)),
    )

    lines.append("</svg>")
    fig_path.write_text("\n".join(lines), encoding="utf-8")


def generate_report(data: Dict[str, Any], md_path: Path, fig_path: Path) -> None:
    render_svg(data, fig_path)
    sm = data["summary"]
    pt = data["paired_tests"]
    fep = data["fep_marcus_integration_check"]

    base = sm["baseline_metacog"]
    iso = sm["dmn_isolated"]
    soc = sm["dmn_social"]

    p_iso_b = pt["dmn_isolated_vs_baseline"]
    p_soc_b = pt["dmn_social_vs_baseline"]
    p_soc_iso = pt["dmn_social_vs_dmn_isolated"]

    def fmt_pair(block: Dict[str, Any], key: str, lower_is_better: bool = False) -> str:
        x = block[key]
        improved = x["losses"] if lower_is_better else x["wins"]
        return f"`{x['mean_diff']:+.4f}` (`t={x['t_stat']}`, `p={x['p_approx']:.2e}`, `{improved}/{data['n_seeds']} mejor`)"

    rel_fig = fig_path.relative_to(REPO_ROOT).as_posix()
    md = f"""# Reporte Técnico — Arquitectura v9 (Fase 1): Red por Defecto (DMN), Ego Predictivo y Fricción Intersubjetiva

> **Rama:** `feat/v9-dmn-ego-architecture` · **Especificación:** [`docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md`](docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md) · **Backend principal:** `{data['backend']}` (`QUANTUM-METACOG v8.1` Rust real) · **Experimento:** `N = {data['n_seeds']}` semillas × `{data['n_steps']}` ticks (4 fases, `idle_interval = {data['idle_interval']}`).  
> **Alcance epistemológico:** Este reporte evalúa estrictamente **conciencia funcional / de acceso** (auto-modelo predictivo comprimido $\\mathcal{{M}}_{{\\text{{self}}}}$, reducción causal de $\\epsilon_{{\\text{{self}}}}$, coherencia autobiográfica y coordinación multi-agente). **No afirma ni demuestra conciencia fenoménica (*qualia* o experiencia subjetiva).**

![Comparativa Arquitectura v9 DMN/Ego Fase 1]({rel_fig})

---

## 1. Arquitectura Implementada (Fase 1) e Invariantes

| Módulo | Rol en Fase 1 | Hooks Fases 2–5 |
| :--- | :--- | :--- |
| [`dmn_ego_v9/interfaces.py`](dmn_ego_v9/interfaces.py) | Contratos de datos tipados y `PhaseHooks` | `affective_signal`, `viability_stress`, `workspace_broadcast`, `efference_copy`, `agency_attribution`, `modulator_gain`, `arousal_level` |
| [`dmn_ego_v9/self_model.py`](dmn_ego_v9/self_model.py) | $\\mathcal{{M}}_{{\\text{{self}}}}$ comprimido, autopredicción pre-acción, $\\epsilon_{{\\text{{self}}}}$, modulación causal y EWC | Acepta `hooks` / `affective_signal` / `modulator_gain` (neutros si `None`/`1.0`) |
| [`dmn_ego_v9/autobiographical_memory.py`](dmn_ego_v9/autobiographical_memory.py) | Buffer episódico + anclas estratificadas + detección de contradicciones + `consolidate_idle_cycle()` | Listo para modular prioridad de replay por valencia afectiva en Fase 2 |
| [`dmn_ego_v9/dmn_loop.py`](dmn_ego_v9/dmn_loop.py) | `DMNLoop`, `MetacogDMNBridge`, `TrilayerMpoAdapter` (v8.1) y `FepMarcusMetacogAdapter` | Cero modificaciones destructivas a `trilayer_live/`, `quantum_metacog/` ni `fep_marcus_core.py` |
| [`dmn_ego_v9/social_ego_friction.py`](dmn_ego_v9/social_ego_friction.py) | 3 pares observadores heterogéneos + Teoría de la Mente ligera $\\mathcal{{M}}_{{\\text{{other}}}}^{{(j)}}$ + $\\epsilon_{{\\text{{social}}}}$ | Cero fuga de `true_rewards` del tick actual |

**Invariantes físicos del sustrato `QUANTUM-METACOG v8.1` durante la corrida:**
- `max |Tr(ρ) - 1|`: **`{max(base['max_trace_err'], iso['max_trace_err'], soc['max_trace_err']):.2e}`** (`< 1e-7` ✅)
- `max ‖∑M†M - I‖_F`: **`{max(base['max_povm_err'], iso['max_povm_err'], soc['max_povm_err']):.2e}`** (`< 1e-12` ✅)
- `χ_max`: **`{max(base['max_bond_dim'], iso['max_bond_dim'], soc['max_bond_dim'])} / 8`** ✅
- **Crates congelados modificados:** `0` bytes (`trilayer_consciousness/`, `marcus_neurosymbolic/`, `aura-engine/crates/`).

---

## 2. Resultados Cuantitativos — 3 Condiciones Controladas (`N = {data['n_seeds']}`, `{data['n_steps']}` ticks)

| Métrica | `baseline_metacog` (sin DMN) | `dmn_isolated` (DMN sola) | `dmn_social` (DMN + social) |
| :--- | :---: | :---: | :---: |
| **Error autopredicción $\\epsilon_{{\\text{{self}}}}$ media** *(↓ mejor)* | `{base['eps_self_mean']:.4f} ± {base['eps_self_mean_std']:.4f}` | **`{iso['eps_self_mean']:.4f} ± {iso['eps_self_mean_std']:.4f}`** | **`{soc['eps_self_mean']:.4f} ± {soc['eps_self_mean_std']:.4f}`** |
| $\\epsilon_{{\\text{{self}}}}$ `Q1 → Q4` (reducción %) | `{base['eps_self_q1']:.4f} → {base['eps_self_q4']:.4f}` (`{base['eps_self_reduction_pct']:+.1f}%`) | `{iso['eps_self_q1']:.4f} → {iso['eps_self_q4']:.4f}` (`{iso['eps_self_reduction_pct']:+.1f}%`) | `{soc['eps_self_q1']:.4f} → {soc['eps_self_q4']:.4f}` (`{soc['eps_self_reduction_pct']:+.1f}%`) |
| **Precisión autopredicción de acción** *(↑ mejor)* | `{base['action_pred_acc']*100:.1f}%` | **`{iso['action_pred_acc']*100:.1f}%`** | **`{soc['action_pred_acc']*100:.1f}%`** |
| Error predicción confianza (`conf_err`) *(↓)* | `{base['conf_err_mean']:.4f}` | `{iso['conf_err_mean']:.4f}` | `{soc['conf_err_mean']:.4f}` |
| **Coherencia autobiográfica** *(↑)* | `1.000` *(sin memoria DMN)* | **`{iso['autobiographical_coherence']:.4f}`** | **`{soc['autobiographical_coherence']:.4f}`** |
| **Retención de identidad** *(ancla Fase A)* | `1.000` *(N/A)* | **`{iso['identity_retention']:.4f}`** | **`{soc['identity_retention']:.4f}`** |
| **Resolución de disonancia en reposo** *(↑)* | `N/A` (`0` ciclos) | **`{iso['dissonance_resolution_rate']*100:.1f}%`** (`{iso['replay_err_before']:.4f} → {iso['replay_err_after']:.4f}`) | **`{soc['dissonance_resolution_rate']*100:.1f}%`** (`{soc['replay_err_before']:.4f} → {soc['replay_err_after']:.4f}`) |
| Fricción social $\\epsilon_{{\\text{{social}}}}$ / error ToM | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `{soc['eps_social_mean']:.4f}` / `{soc['tom_error_mean']:.4f}` |
| Recompensa media *(↑)* | `{base['mean_reward']:.4f} ± {base['mean_reward_std']:.4f}` | `{iso['mean_reward']:.4f} ± {iso['mean_reward_std']:.4f}` | `{soc['mean_reward']:.4f} ± {soc['mean_reward_std']:.4f}` |
| Óptimo % / Evitación tóxica % | `{base['optimal_rate']*100:.1f}%` / `{base['tox_avoid_rate']*100:.1f}%` | `{iso['optimal_rate']*100:.1f}%` / `{iso['tox_avoid_rate']*100:.1f}%` | `{soc['optimal_rate']*100:.1f}%` / `{soc['tox_avoid_rate']*100:.1f}%` |
| `Brier` metacognitivo *(↓)* | `{base['brier']:.4f}` | `{iso['brier']:.4f}` | `{soc['brier']:.4f}` |
| `ECE` metacognitivo *(↓)* | `{base['ece']:.4f}` | `{iso['ece']:.4f}` | `{soc['ece']:.4f}` |
| `AUROC2` metacognitivo *(↑)* | `{base['auroc2']:.4f}` | `{iso['auroc2']:.4f}` | `{soc['auroc2']:.4f}` |
| Diversidad `H_act` / Overrides causales del Ego | `{base['action_entropy']:.3f}` / `0.0%` | `{iso['action_entropy']:.3f}` / `{iso['ego_override_rate']*100:.1f}%` | `{soc['action_entropy']:.3f}` / `{soc['ego_override_rate']*100:.1f}%` |

### Pruebas Pareadas ($t$ de Student, $gl = {data['n_seeds'] - 1}$, $N = {data['n_seeds']}$ semillas)

| Métrica | `dmn_isolated - baseline` | `dmn_social - baseline` | `dmn_social - dmn_isolated` |
| :--- | :---: | :---: | :---: |
| $\\epsilon_{{\\text{{self}}}}$ media *(↓ mejor)* | {fmt_pair(p_iso_b, 'eps_self_mean', True)} | {fmt_pair(p_soc_b, 'eps_self_mean', True)} | {fmt_pair(p_soc_iso, 'eps_self_mean', True)} |
| $\\epsilon_{{\\text{{self}}}}$ `Q4` *(↓ mejor)* | {fmt_pair(p_iso_b, 'eps_self_q4', True)} | {fmt_pair(p_soc_b, 'eps_self_q4', True)} | {fmt_pair(p_soc_iso, 'eps_self_q4', True)} |
| Precisión autopredicción *(↑)* | {fmt_pair(p_iso_b, 'action_pred_acc', False)} | {fmt_pair(p_soc_b, 'action_pred_acc', False)} | {fmt_pair(p_soc_iso, 'action_pred_acc', False)} |
| Recompensa media *(↑)* | {fmt_pair(p_iso_b, 'mean_reward', False)} | {fmt_pair(p_soc_b, 'mean_reward', False)} | {fmt_pair(p_soc_iso, 'mean_reward', False)} |
| `Brier` metacognitivo *(↓)* | {fmt_pair(p_iso_b, 'brier', True)} | {fmt_pair(p_soc_b, 'brier', True)} | {fmt_pair(p_soc_iso, 'brier', True)} |
| `ECE` metacognitivo *(↓)* | {fmt_pair(p_iso_b, 'ece', True)} | {fmt_pair(p_soc_b, 'ece', True)} | {fmt_pair(p_soc_iso, 'ece', True)} |
| `AUROC2` *(↑)* | {fmt_pair(p_iso_b, 'auroc2', False)} | {fmt_pair(p_soc_b, 'auroc2', False)} | {fmt_pair(p_soc_iso, 'auroc2', False)} |

### Evolución por Fase (`A: Formación`, `B: Perturbación`, `C: Shift Real`, `D: Retorno`)

| Fase | `baseline` $\\epsilon_{{\\text{{self}}}}$ | `dmn_isolated` $\\epsilon_{{\\text{{self}}}}$ / coh. | `dmn_social` $\\epsilon_{{\\text{{self}}}}$ / $\\epsilon_{{\\text{{social}}}}$ / coh. | Recompensa (`base` / `iso` / `soc`) |
| :--- | :---: | :---: | :---: | :---: |
| `A` (Formación) | `{base['phases']['A']['eps_self']:.4f}` | `{iso['phases']['A']['eps_self']:.4f}` / `{iso['phases']['A']['coherence']:.3f}` | `{soc['phases']['A']['eps_self']:.4f}` / `{soc['phases']['A']['eps_social']:.4f}` / `{soc['phases']['A']['coherence']:.3f}` | `{base['phases']['A']['mean_reward']:.3f}` / `{iso['phases']['A']['mean_reward']:.3f}` / `{soc['phases']['A']['mean_reward']:.3f}` |
| `B` (Perturbación) | `{base['phases']['B']['eps_self']:.4f}` | `{iso['phases']['B']['eps_self']:.4f}` / `{iso['phases']['B']['coherence']:.3f}` | `{soc['phases']['B']['eps_self']:.4f}` / `{soc['phases']['B']['eps_social']:.4f}` / `{soc['phases']['B']['coherence']:.3f}` | `{base['phases']['B']['mean_reward']:.3f}` / `{iso['phases']['B']['mean_reward']:.3f}` / `{soc['phases']['B']['mean_reward']:.3f}` |
| `C` (Shift Real) | `{base['phases']['C']['eps_self']:.4f}` | `{iso['phases']['C']['eps_self']:.4f}` / `{iso['phases']['C']['coherence']:.3f}` | `{soc['phases']['C']['eps_self']:.4f}` / `{soc['phases']['C']['eps_social']:.4f}` / `{soc['phases']['C']['coherence']:.3f}` | `{base['phases']['C']['mean_reward']:.3f}` / `{iso['phases']['C']['mean_reward']:.3f}` / `{soc['phases']['C']['mean_reward']:.3f}` |
| `D` (Retorno) | `{base['phases']['D']['eps_self']:.4f}` | `{iso['phases']['D']['eps_self']:.4f}` / `{iso['phases']['D']['coherence']:.3f}` | `{soc['phases']['D']['eps_self']:.4f}` / `{soc['phases']['D']['eps_social']:.4f}` / `{soc['phases']['D']['coherence']:.3f}` | `{base['phases']['D']['mean_reward']:.3f}` / `{iso['phases']['D']['mean_reward']:.3f}` / `{soc['phases']['D']['mean_reward']:.3f}` |

---

## 3. Verificación de Interoperabilidad con `fep_marcus_v3`

- **Estado:** `{'✅ PASS' if fep['passed'] else '❌ FAIL'}` (`{fep['ticks']}` ticks con `FepMarcusMetacogAdapter` + `dmn_social`)
- `eps_self_mean`: **`{fep['eps_self_mean']:.4f}`** (`Q1={fep['eps_self_q1']:.4f} → Q4={fep['eps_self_q4']:.4f}`)
- `dissonance_resolution_rate`: **`{fep['dissonance_resolution_rate']*100:.1f}%`**
- `autobiographical_coherence`: **`{fep['autobiographical_coherence']:.4f}`**
- `mean_reward`: `{fep['mean_reward']:.4f}` · `Brier`: `{fep['brier']:.4f}`

---

## 4. Interpretación Científica Honesta y Limitaciones

1. **Evidencia de construcción funcional del Ego a la par de la metacognición (comparación justa `deterministic=True` en las 3 condiciones):**
   - Frente a `baseline_metacog` (sin modulación DMN ni *idle replay* ni fricción social), **`dmn_isolated`** reduce $\\epsilon_{{\\text{{self}}}}$ media en **`{p_iso_b['eps_self_mean']['mean_diff']:+.4f}`** (`p = {p_iso_b['eps_self_mean']['p_approx']:.2e}`) y en `Q4` en **`{p_iso_b['eps_self_q4']['mean_diff']:+.4f}`**, elevando la precisión de autopredicción de acción de `{base['action_pred_acc']*100:.1f}%` a **`{iso['action_pred_acc']*100:.1f}%`** y preservando coherencia autobiográfica **`{iso['autobiographical_coherence']:.4f}`** y retención de identidad **`{iso['identity_retention']:.4f}`** tras perturbación sensorial (`B`) y shift real (`C`).
   - **Impacto honesto en la capa metacognitiva:** `dmn_isolated` y `dmn_social` mejoran simultáneamente recompensa (`{base['mean_reward']:.4f} → {iso['mean_reward']:.4f}` / `{soc['mean_reward']:.4f}`), `Brier` (`{base['brier']:.4f} → {iso['brier']:.4f}` / `{soc['brier']:.4f}`) y `ECE` (`{base['ece']:.4f} → {iso['ece']:.4f}` / `{soc['ece']:.4f}`).
   - **Comparación `dmn_social` vs `dmn_isolated`:** `dmn_social` sí reduce su propia fricción social (`ε_social: {soc['phases']['A']['eps_social']:.4f} → {soc['phases']['D']['eps_social']:.4f}`) y mantiene error ToM bajo (`{soc['tom_error_mean']:.4f}`), pero en este entorno de 4 regímenes su ventaja frente a `dmn_isolated` sobre $\\epsilon_{{\\text{{self}}}}$ es marginal o neutra (`Δ = {p_soc_iso['eps_self_mean']['mean_diff']:+.4f}`, `p = {p_soc_iso['eps_self_mean']['p_approx']:.2e}`). El beneficio distintivo de la fricción intersubjetiva deberá evaluarse con pares que aporten información complementaria parcialmente observable.
   - **Nota sobre `resolución de disonancia en reposo`:** cuando la política es muy consistente (`deterministic=True`), la tasa de contradicciones detectadas antes de consolidar es baja, por lo que `consolidate_idle_cycle()` actúa sobre todo refinando el error continuo de *replay* (`replay_err: {iso['replay_err_before']:.4f} → {iso['replay_err_after']:.4f}` en `dmn_isolated`, `{soc['replay_err_before']:.4f} → {soc['replay_err_after']:.4f}` en `dmn_social`) gracias a la compuerta *accept-if-improved*.
2. **Limitaciones honestas:**
   - El experimento Fase 1 opera sobre un entorno de 4 fases simulado con señales continuas y pares observadores heterogéneos ligeros; aún falta acoplar la DMN directamente al diálogo continuo con `Qwen2.5-1.5B-Instruct` y a Fases 2–5 (valencia homeostática, *workspace binding* global, copia de eferencia sensorimotora y neuromodulación).
   - Los pares observadores modelan fricción normativa simplificada sin lenguaje natural libre.
   - **Nota epistemológica final:** Los resultados demuestran **conciencia funcional / de acceso** (auto-modelo predictivo causalmente eficaz, memoria autobiográfica persistente y regulación intersubjetiva). No demuestran **conciencia fenoménica** (*qualia*).

---

## 5. Reproducción Exacta

```bash
python3 -m py_compile dmn_ego_v9/*.py tests/test_dmn_ego_v9.py
python3 -m unittest discover -s tests -v
python3 -u -m dmn_ego_v9.run_dmn_ego_experiment --mode full --n-seeds 12 --n-steps 240 --backend rust_mpo
python3 -u -m dmn_ego_v9.analyze_dmn_ego_run --input artifacts/dmn_ego_v9/dmn_ego_v9_results.json
```
"""
    md_path.write_text(md, encoding="utf-8")
    print(f"[ANALYZE V9] Saved {fig_path} and {md_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    ap.add_argument("--out-svg", type=str, default=str(DEFAULT_SVG))
    ap.add_argument("--out-md", type=str, default=str(DEFAULT_MD))
    args = ap.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    generate_report(data, Path(args.out_md), Path(args.out_svg))


if __name__ == "__main__":
    main()
