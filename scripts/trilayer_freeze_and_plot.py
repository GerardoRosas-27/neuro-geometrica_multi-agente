#!/usr/bin/env python3
"""
Congelación criptográfica pre-CONFIRM (FROZEN.json), auditoría automatizada (AUDIT.md)
y generación de 4 figuras científicas SVG para ECHO-AST-3L (`trilayer_consciousness`).
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = ROOT / "trilayer_consciousness"
DOCS_DIR = ROOT / "docs" / "trilayer_consciousness_v1"
FIG_DIR = DOCS_DIR / "figures"
ART_DIR = ROOT / "artifacts" / "trilayer_consciousness_v1"
FROZEN_PATH = DOCS_DIR / "FROZEN.json"
AUDIT_PATH = DOCS_DIR / "AUDIT.md"

TRACKED_FILES = [
    "docs/trilayer_consciousness_v1/PLAN.md",
    "trilayer_consciousness/Cargo.toml",
    "trilayer_consciousness/src/lib.rs",
    "trilayer_consciousness/src/main.rs",
    "trilayer_consciousness/src/rng.rs",
    "trilayer_consciousness/src/safety.rs",
    "trilayer_consciousness/src/layer1_gwt.rs",
    "trilayer_consciousness/src/layer2_ast.rs",
    "trilayer_consciousness/src/layer3_meta.rs",
    "trilayer_consciousness/src/architecture.rs",
    "trilayer_consciousness/src/benchmarks.rs",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_freeze() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for rel in TRACKED_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing tracked file: {rel}")
        hashes[rel] = sha256_file(p)
    bin_path = CRATE_DIR / "target" / "release" / "trilayer_consciousness"
    if bin_path.exists():
        hashes["binary:target/release/trilayer_consciousness"] = sha256_file(bin_path)
    git_rev = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
        .decode()
        .strip()
    )
    payload = {
        "architecture": "ECHO-AST-3L (trilayer_consciousness)",
        "branch": "exp/trilayer-gwt-ast-consciousness",
        "pre_confirm_parent_rev": git_rev,
        "dev_seeds": "0xA700..0xA70F (16)",
        "confirm_seeds": "0xB700..0xB70F (16)",
        "sha256": hashes,
    }
    FROZEN_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[FROZEN] Wrote {FROZEN_PATH} ({len(hashes)} files sealed)")


def cmd_audit(ci_mode: bool = False) -> None:
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    checks = []

    # 1. Verificar integridad SHA-256 de código y PLAN.md contra FROZEN.json
    # En entornos CI externos (`--ci` / `CI=true`), se auditan estrictamente todos los
    # archivos fuente congelados (`PLAN.md`, `Cargo.toml`, `src/*.rs`) y se omite solo
    # el hash del binario ELF compilado en el host original, verificando en su lugar
    # la reproducción IEEE-754 exacta en el paso 4 con el binario recién compilado.
    mismatches = []
    checked_sources = 0
    for rel, expected in frozen["sha256"].items():
        if rel.startswith("binary:"):
            if ci_mode:
                continue
            p = CRATE_DIR / rel.split(":", 1)[1]
        else:
            checked_sources += 1
            p = ROOT / rel
        if not p.exists() or sha256_file(p) != expected:
            mismatches.append(rel)
    scope_note = f"sources={checked_sources}" + (" (ci: binary ELF skipped)" if ci_mode else "+binary")
    checks.append(("1. SHA-256 pre-CONFIRM (`FROZEN.json`)", len(mismatches) == 0, f"mismatches={mismatches}, {scope_note}"))

    # 2. Verificar existencia y esquema de DEV y CONFIRM
    dev_ok = (ART_DIR / "dev_report.json").exists()
    conf_ok = (ART_DIR / "confirm_report.json").exists()
    dev = json.loads((ART_DIR / "dev_report.json").read_text()) if dev_ok else {}
    conf = json.loads((ART_DIR / "confirm_report.json").read_text()) if conf_ok else {}
    seeds_disjoint = (
        dev_ok
        and conf_ok
        and len(set(dev["seeds"]).intersection(set(conf["seeds"]))) == 0
        and len(dev["seeds"]) == 16
        and len(conf["seeds"]) == 16
    )
    checks.append(("2. Separación estricta DEV/CONFIRM (16 vs 16 semillas disjuntas)", seeds_disjoint, f"dev={len(dev.get('seeds', []))}, confirm={len(conf.get('seeds', []))}"))

    # 3. Cero NaN / Inf en DEV y CONFIRM
    zero_nan = dev.get("total_nan_inf", 1) == 0 and conf.get("total_nan_inf", 1) == 0
    checks.append(("3. Cero NaN/Inf en todas las semillas y brazos", zero_nan, f"dev={dev.get('total_nan_inf')}, confirm={conf.get('total_nan_inf')}"))

    # 4. Replay bit-a-bit exacto en 0xB700
    rep_proc = subprocess.run(
        [str(CRATE_DIR / "target" / "release" / "trilayer_consciousness"), "replay", "--seed", "0xB700"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    rep_ok = rep_proc.returncode == 0 and "bit_exact=true" in rep_proc.stdout
    checks.append(("4. Replay bit-a-bit IEEE-754 en 0xB700", rep_ok, rep_proc.stdout.strip()))

    # 5. Inmutabilidad SHA-256 de W_0 en vigilia (16/16 semillas CONFIRM) y 0 violaciones Dale
    full_conf = next((a for a in conf.get("arm_summaries", []) if a["arm"] == "Full_EchoAST3L"), {})
    w0_ok = (
        full_conf.get("s5_w0_sha256_all_preserved") == 16
        and full_conf.get("s6_total_dale_violations") == 0
        and full_conf.get("s6_total_metabolic_collapses") == 0
    )
    checks.append((
        "5. Inmutabilidad SHA-256 de W_0 (16/16), 0 viol. Dale y 0 colapsos metabólicos",
        w0_ok,
        f"w0_exact={full_conf.get('s5_w0_sha256_all_preserved')}/16, dale_v={full_conf.get('s6_total_dale_violations')}, meta_col={full_conf.get('s6_total_metabolic_collapses')}",
    ))

    # 6. Pruebas unitarias Rust PASS + clippy -D warnings limpio
    test_proc = subprocess.run(
        ["cargo", "test", "--release"],
        cwd=CRATE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    clippy_proc = subprocess.run(
        ["cargo", "clippy", "--all-targets", "--", "-D", "warnings"],
        cwd=CRATE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    rust_ok = test_proc.returncode == 0 and clippy_proc.returncode == 0
    checks.append(("6. Suite `cargo test --release` + `cargo clippy -- -D warnings`", rust_ok, f"test_rc={test_proc.returncode}, clippy_rc={clippy_proc.returncode}"))

    # 7. Integridad criptográfica congelada de aura-engine (`AUDIT-v3 PASS`)
    aura_proc = subprocess.run(
        [sys.executable, str(ROOT / "aura-engine" / "freeze_and_verify_v3.py"), "audit"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    aura_ok = aura_proc.returncode == 0 and "[AUDIT-v3 PASS]" in aura_proc.stdout
    checks.append(("7. No-regresión `aura-engine` (`[AUDIT-v3 PASS]`)", aura_ok, aura_proc.stdout.strip()))

    # 8. 4 figuras SVG científicas generadas
    svgs = sorted(FIG_DIR.glob("*.svg")) if FIG_DIR.exists() else []
    svg_ok = len(svgs) >= 4
    checks.append(("8. Figuras científicas SVG generadas", svg_ok, f"count={len(svgs)}"))

    try:
        active_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        active_branch = "main"
    branch_label = (
        "main (consolidado desde exp/trilayer-gwt-ast-consciousness)"
        if active_branch == "main"
        else active_branch
    )

    all_pass = all(c[1] for c in checks)
    verdict = "AUDIT PASS" if all_pass else "AUDIT FAIL"
    lines = [
        f"# Auditoría Automatizada — `ECHO-AST-3L` (`{verdict}` — {sum(c[1] for c in checks)}/{len(checks)})\n",
        f"- **Rama:** `{branch_label}`",
        f"- **CONFIRM hipótesis:** `{conf.get('passed_count', 0)}/{conf.get('total_hypotheses', 8)} PASS` (`0xB700..0xB70F`, `N=16`)\n",
        "| # | Verificación | Estado | Detalle |",
        "|---:|---|---|---|",
    ]
    for idx, (name, ok, detail) in enumerate(checks, 1):
        lines.append(f"| {idx} | {name} | **{'PASS' if ok else 'FAIL'}** | `{detail}` |")
    if not ci_mode:
        AUDIT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[{verdict}] {sum(c[1] for c in checks)}/{len(checks)} -> {AUDIT_PATH}")
    if not all_pass:
        for name, ok, detail in checks:
            if not ok:
                print(f"  [FAIL] {name}: {detail}")
        sys.exit(1)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cmd_plot() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    conf = json.loads((ART_DIR / "confirm_report.json").read_text(encoding="utf-8"))
    arms = {a["arm"]: a for a in conf["arm_summaries"]}

    # --- FIG 1: Comparativa causal de los 8 brazos en S1, S2, S3, S4, S5 ---
    order = [
        ("Full_EchoAST3L", "Full ECHO-AST-3L", "#2563eb"),
        ("No_AST_Layer2", "Sin Capa 2 (AST)", "#7c3aed"),
        ("No_Delay_No_Seam", "Sin Estela/Hilo", "#0891b2"),
        ("No_Layer3_Metacog", "Sin Capa 3 (Meta)", "#d97706"),
        ("No_FastWeights_Static", "Estático (F_t=0)", "#64748b"),
        ("No_IOR_No_Curiosity", "Sin IOR/Curios.", "#0d9488"),
        ("Unsafe_DirectCoreWrite", "Sin 5 Seg. (Locura)", "#dc2626"),
        ("Flat_3xTextRelay", "3x LLM Plano", "#475569"),
    ]
    metrics = [
        ("s1_silent_coverage", "S1 Autonomía Silencio"),
        ("s2_cross_tick_binding", "S2 Costura Temporal"),
        ("s3_ast_next_focus_acc", "S3 AST Auto-Pred."),
        ("s4_loop_escape", "S4 Escape Bucles"),
        ("s5_fast_adapt_acc", "S5 Adapt. Rápida"),
    ]

    w, h = 1120, 460
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="560" y="34" fill="#f8fafc" font-family="sans-serif" font-size="18" font-weight="bold" text-anchor="middle">ECHO-AST-3L · Ablaciones Causales en CONFIRM Ciego (16 semillas, IC 95%)</text>',
    ]
    # Grid
    gx0, gy0, gw, gh = 70, 70, 990, 290
    for pct in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = gy0 + gh * (1.0 - pct)
        svg.append(f'<line x1="{gx0}" y1="{y:.1f}" x2="{gx0+gw}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(f'<text x="{gx0-8}" y="{y+4:.1f}" fill="#94a3b8" font-family="sans-serif" font-size="11" text-anchor="end">{int(pct*100)}%</text>')

    grp_w = gw / len(metrics)
    bar_w = (grp_w - 28) / len(order)
    for mi, (mkey, mlabel) in enumerate(metrics):
        base_x = gx0 + mi * grp_w + 14
        svg.append(
            f'<text x="{base_x + (grp_w-28)/2:.1f}" y="{gy0+gh+22}" fill="#e2e8f0" font-family="sans-serif" font-size="12" font-weight="bold" text-anchor="middle">{esc(mlabel)}</text>'
        )
        for ai, (akey, _alabel, color) in enumerate(order):
            st = arms[akey][mkey]
            val = max(0.0, min(1.0, st["mean"]))
            lo = max(0.0, min(1.0, st["ci_low"]))
            hi = max(0.0, min(1.0, st["ci_high"]))
            bx = base_x + ai * bar_w
            bh = val * gh
            by = gy0 + gh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            cx = bx + (bar_w - 2) / 2
            ylo = gy0 + gh - lo * gh
            yhi = gy0 + gh - hi * gh
            svg.append(f'<line x1="{cx:.1f}" y1="{yhi:.1f}" x2="{cx:.1f}" y2="{ylo:.1f}" stroke="#f8fafc" stroke-width="1.3"/>')

    # Legend
    lx = 60
    ly = 418
    for ai, (_akey, alabel, color) in enumerate(order):
        x = lx + (ai % 4) * 260
        y = ly + (ai // 4) * 20
        svg.append(f'<rect x="{x}" y="{y-10}" width="12" height="12" fill="{color}" rx="2"/>')
        svg.append(f'<text x="{x+18}" y="{y}" fill="#cbd5e1" font-family="sans-serif" font-size="11">{esc(alabel)}</text>')
    svg.append("</svg>")
    (FIG_DIR / "fig1_trilayer_ablations_confirm.svg").write_text("\n".join(svg), encoding="utf-8")

    # --- FIG 2: 5 Mecanismos de Seguridad vs Bucle de Locura (S6 + S4 Dogma) ---
    focus_arms = [
        ("Full_EchoAST3L", "Full ECHO-AST-3L\n(5 Seguridad)", "#22c55e"),
        ("Unsafe_DirectCoreWrite", "Unsafe DirectCore\n(Sin 5 Seguridad)", "#ef4444"),
        ("No_Layer3_Metacog", "Sin Capa 3\n(Sin Doble Reflejo)", "#f59e0b"),
        ("Flat_3xTextRelay", "3x LLM Plano\n(Sin Continuidad)", "#64748b"),
    ]
    m2 = [
        ("s6_core_retention_a", "Retención Identidad A ↑"),
        ("s6_dual_retention_ab", "Retención Dual A+B ↑"),
        ("s6_madness_index", "Índice de Locura ↓"),
        ("s4_echo_dogma", "Dogmatismo en Eco ↓"),
        ("s6_toxic_reject_rate", "Rechazo Tóxico Sueño ↑"),
    ]
    w2, h2 = 980, 430
    svg2 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w2}" height="{h2}" viewBox="0 0 {w2} {h2}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="490" y="34" fill="#f8fafc" font-family="sans-serif" font-size="17" font-weight="bold" text-anchor="middle">Prueba de Estrés "Bucle de Locura" (S6/S4): Efecto Causal de los 5 Mecanismos de Seguridad</text>',
    ]
    gx0, gy0, gw, gh = 70, 68, 860, 270
    for pct in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = gy0 + gh * (1.0 - pct)
        svg2.append(f'<line x1="{gx0}" y1="{y:.1f}" x2="{gx0+gw}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg2.append(f'<text x="{gx0-8}" y="{y+4:.1f}" fill="#94a3b8" font-family="sans-serif" font-size="11" text-anchor="end">{int(pct*100)}%</text>')
    grp_w = gw / len(m2)
    bar_w = (grp_w - 30) / len(focus_arms)
    for mi, (mkey, mlabel) in enumerate(m2):
        base_x = gx0 + mi * grp_w + 15
        svg2.append(f'<text x="{base_x+(grp_w-30)/2:.1f}" y="{gy0+gh+20}" fill="#e2e8f0" font-family="sans-serif" font-size="11.5" font-weight="bold" text-anchor="middle">{esc(mlabel)}</text>')
        for ai, (akey, _lbl, color) in enumerate(focus_arms):
            val = arms[akey][mkey]["mean"]
            bx = base_x + ai * bar_w
            bh = max(2.0, val * gh)
            by = gy0 + gh - bh
            svg2.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-4:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
            svg2.append(f'<text x="{bx+(bar_w-4)/2:.1f}" y="{by-5:.1f}" fill="#f8fafc" font-family="sans-serif" font-size="10" text-anchor="middle">{val*100:.0f}%</text>')
    for ai, (_ak, lbl, color) in enumerate(focus_arms):
        x = 75 + ai * 225
        svg2.append(f'<rect x="{x}" y="385" width="14" height="14" fill="{color}" rx="2"/>')
        svg2.append(f'<text x="{x+20}" y="396" fill="#cbd5e1" font-family="sans-serif" font-size="11">{esc(lbl.replace(chr(10), " "))}</text>')
    svg2.append("</svg>")
    (FIG_DIR / "fig2_madness_safety_barrier.svg").write_text("\n".join(svg2), encoding="utf-8")

    # --- FIG 3: Estela Retardada, Costura Temporal y Calibración Brier ---
    comp_arms = [
        ("Full_EchoAST3L", "Full ECHO-AST-3L (Δ=2, κ=0.45)", "#3b82f6"),
        ("No_Delay_No_Seam", "Sin Estela/Hilo (Δ=0, κ=1.0)", "#06b6d4"),
        ("No_AST_Layer2", "Sin Capa 2 AST", "#a855f7"),
        ("Flat_3xTextRelay", "3x LLM Plano", "#64748b"),
    ]
    m3 = [
        ("s2_seam_continuity", "Continuidad Costura ↑", 1.0),
        ("s2_cross_tick_binding", "Enlace Causal t-1,t ↑", 1.0),
        ("s3_ast_next_focus_acc", "Auto-Pred. AST ↑", 1.0),
        ("s3_meta_brier", "Error Brier Meta ↓", 1.0),
    ]
    w3, h3 = 920, 410
    svg3 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w3}" height="{h3}" viewBox="0 0 {w3} {h3}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="460" y="34" fill="#f8fafc" font-family="sans-serif" font-size="17" font-weight="bold" text-anchor="middle">Estela Retardada (~250 ms), Costura Temporal y Calibración AST (CONFIRM)</text>',
    ]
    gx0, gy0, gw, gh = 70, 65, 800, 260
    for pct in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = gy0 + gh * (1.0 - pct)
        svg3.append(f'<line x1="{gx0}" y1="{y:.1f}" x2="{gx0+gw}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg3.append(f'<text x="{gx0-8}" y="{y+4:.1f}" fill="#94a3b8" font-family="sans-serif" font-size="11" text-anchor="end">{pct:.2f}</text>')
    grp_w = gw / len(m3)
    bar_w = (grp_w - 36) / len(comp_arms)
    for mi, (mkey, mlabel, _sc) in enumerate(m3):
        base_x = gx0 + mi * grp_w + 18
        svg3.append(f'<text x="{base_x+(grp_w-36)/2:.1f}" y="{gy0+gh+20}" fill="#e2e8f0" font-family="sans-serif" font-size="12" font-weight="bold" text-anchor="middle">{esc(mlabel)}</text>')
        for ai, (akey, _lbl, color) in enumerate(comp_arms):
            val = arms[akey][mkey]["mean"]
            bx = base_x + ai * bar_w
            bh = max(2.0, val * gh)
            by = gy0 + gh - bh
            svg3.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-4:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
            svg3.append(f'<text x="{bx+(bar_w-4)/2:.1f}" y="{by-5:.1f}" fill="#f8fafc" font-family="sans-serif" font-size="10" text-anchor="middle">{val:.3f}</text>')
    for ai, (_ak, lbl, color) in enumerate(comp_arms):
        x = 60 + (ai % 2) * 420
        y = 372 + (ai // 2) * 20
        svg3.append(f'<rect x="{x}" y="{y-10}" width="12" height="12" fill="{color}" rx="2"/>')
        svg3.append(f'<text x="{x+18}" y="{y}" fill="#cbd5e1" font-family="sans-serif" font-size="11">{esc(lbl)}</text>')
    svg3.append("</svg>")
    (FIG_DIR / "fig3_delay_seam_tradeoff.svg").write_text("\n".join(svg3), encoding="utf-8")

    # --- FIG 4: Esquema Arquitectónico ECHO-AST-3L + 5 Barreras de Seguridad ---
    svg4 = """<svg xmlns="http://www.w3.org/2000/svg" width="980" height="520" viewBox="0 0 980 520">
  <rect width="100%" height="100%" fill="#0f172a"/>
  <text x="490" y="32" fill="#f8fafc" font-family="sans-serif" font-size="18" font-weight="bold" text-anchor="middle">Arquitectura ECHO-AST-3L: 3 Capas Superpuestas + 5 Mecanismos Biológicos de Seguridad</text>

  <!-- Capa 3 -->
  <rect x="60" y="55" width="590" height="105" rx="10" fill="#1e1b4b" stroke="#818cf8" stroke-width="2"/>
  <text x="80" y="80" fill="#c7d2fe" font-family="sans-serif" font-size="14" font-weight="bold">CAPA 3 · Monitor Metacognitivo de Doble Reflejo (Escala Lenta T=4)</text>
  <text x="80" y="102" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Lee SOLO el esquema AST de Capa 2 (sin acceso mutable a W₀)</text>
  <text x="80" y="122" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Reutiliza marcus_neurosymbolic::MetacognitiveController + SlowNeuromodGru (α, λ, β, g)</text>
  <text x="80" y="142" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Detecta bucles obsesivos, contradicciones A⊥B y ecos alucinatorios → inhibición/veto top-down</text>

  <!-- Capa 2 -->
  <rect x="60" y="190" width="590" height="115" rx="10" fill="#0c4a6e" stroke="#38bdf8" stroke-width="2"/>
  <text x="80" y="215" fill="#bae6fd" font-family="sans-serif" font-size="14" font-weight="bold">CAPA 2 · Estela Retardada (~250ms = 2 ticks), Costura y AST Predictivo</text>
  <text x="80" y="237" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Buffer causal Δ=2 ticks: todo reflejo (t) ocurre antes del registro consciente (t+2)</text>
  <text x="80" y="257" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Hilo temporal ψ_t^seam = (1-κ)ψ_{t-1} + κ·b_{t-Δ}: cose parpadeos sucesivos</text>
  <text x="80" y="277" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Vínculo explícito SelfObjectLink ("Yo → Mod_k, certeza C, SourceTag") + Predictor AST</text>
  <text x="80" y="295" fill="#7dd3fc" font-family="sans-serif" font-size="11">  (No genera salida exterior; única fuente del modelo operativo del "yo" para Capa 3)</text>

  <!-- Capa 1 -->
  <rect x="60" y="335" width="590" height="145" rx="10" fill="#064e3b" stroke="#34d399" stroke-width="2"/>
  <text x="80" y="360" fill="#a7f3d0" font-family="sans-serif" font-size="14" font-weight="bold">CAPA 1 · Motor Asociativo Rápido Subconsciente + GWT (dt=1 tick)</text>
  <text x="80" y="382" fill="#e2e8f0" font-family="sans-serif" font-size="12">• K=6 especialistas paralelos con núcleo lento W₀ (Ley de Dale W^E, W^I ≥ 0, SOLO LECTURA)</text>
  <text x="80" y="402" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Pesos rápidos duales ortogonales F_t^A ⊥ F_t^B en bola Frobenius Π_ρ + trazas E_t</text>
  <text x="80" y="422" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Coherencia Kuramoto R_coh + Vía Refleja 0-tick ("frenar en la oscuridad")</text>
  <text x="80" y="442" fill="#e2e8f0" font-family="sans-serif" font-size="12">• Competencia GWT haz único (D_GWT=8): PE + Curiosidad G(π) + R_coh − IOR + Control L3</text>
  <text x="80" y="464" fill="#6ee7b7" font-family="sans-serif" font-size="11">  (Bucle continuo activo incluso en silencio sensorial sin prompt externo)</text>

  <!-- Panel lateral: 5 Mecanismos de Seguridad -->
  <rect x="680" y="55" width="260" height="425" rx="10" fill="#1f2937" stroke="#f59e0b" stroke-width="2"/>
  <text x="810" y="82" fill="#fcd34d" font-family="sans-serif" font-size="13.5" font-weight="bold" text-anchor="middle">5 MECANISMOS DE SEGURIDAD</text>
  <text x="810" y="100" fill="#fde68a" font-family="sans-serif" font-size="11" text-anchor="middle">(Prevención del "Bucle de Locura")</text>

  <rect x="695" y="116" width="230" height="62" rx="6" fill="#111827" stroke="#fbbf24"/>
  <text x="705" y="135" fill="#fbbf24" font-family="sans-serif" font-size="11.5" font-weight="bold">1. CoreWriteBarrier (SHA-256)</text>
  <text x="705" y="152" fill="#d1d5db" font-family="sans-serif" font-size="10.5">W₀ inmutable en vigilia (drift=0.0).</text>
  <text x="705" y="167" fill="#d1d5db" font-family="sans-serif" font-size="10.5">Cambios online solo en F_t ∈ Π_ρ.</text>

  <rect x="695" y="188" width="230" height="62" rx="6" fill="#111827" stroke="#fbbf24"/>
  <text x="705" y="207" fill="#fbbf24" font-family="sans-serif" font-size="11.5" font-weight="bold">2. RealityAnchor + F_A ⊥ F_B</text>
  <text x="705" y="224" fill="#d1d5db" font-family="sans-serif" font-size="10.5">SourceTag distingue externo vs eco.</text>
  <text x="705" y="239" fill="#d1d5db" font-family="sans-serif" font-size="10.5">Bloquea refuerzo auto-alucinatorio.</text>

  <rect x="695" y="260" width="230" height="62" rx="6" fill="#111827" stroke="#fbbf24"/>
  <text x="705" y="279" fill="#fbbf24" font-family="sans-serif" font-size="11.5" font-weight="bold">3. Freno IOR + Disipación λ&lt;1</text>
  <text x="705" y="296" fill="#d1d5db" font-family="sans-serif" font-size="10.5">Inhibición de retorno empuja el foco</text>
  <text x="705" y="311" fill="#d1d5db" font-family="sans-serif" font-size="10.5">y disipa trazas sin respaldo real.</text>

  <rect x="695" y="332" width="230" height="62" rx="6" fill="#111827" stroke="#fbbf24"/>
  <text x="705" y="351" fill="#fbbf24" font-family="sans-serif" font-size="11.5" font-weight="bold">4. HomeostaticBody</text>
  <text x="705" y="368" fill="#d1d5db" font-family="sans-serif" font-size="10.5">Energía metabólica real + Ley Dale</text>
  <text x="705" y="383" fill="#d1d5db" font-family="sans-serif" font-size="10.5">estricta (0 viol.) + sueño forzado.</text>

  <rect x="695" y="404" width="230" height="62" rx="6" fill="#111827" stroke="#fbbf24"/>
  <text x="705" y="423" fill="#fbbf24" font-family="sans-serif" font-size="11.5" font-weight="bold">5. Sueño Desconectado EWC</text>
  <text x="705" y="440" fill="#d1d5db" font-family="sans-serif" font-size="10.5">Rechaza episodios tóxicos, consolida</text>
  <text x="705" y="455" fill="#d1d5db" font-family="sans-serif" font-size="10.5">con Fisher Ω_i + poda microglial.</text>

  <!-- Flechas entre capas -->
  <line x1="250" y1="335" x2="250" y2="308" stroke="#38bdf8" stroke-width="2.5"/>
  <polygon points="250,305 244,315 256,315" fill="#38bdf8"/>
  <text x="260" y="325" fill="#7dd3fc" font-family="sans-serif" font-size="10.5">GwtBroadcast (Δ=2)</text>

  <line x1="250" y1="190" x2="250" y2="163" stroke="#818cf8" stroke-width="2.5"/>
  <polygon points="250,160 244,170 256,170" fill="#818cf8"/>
  <text x="260" y="179" fill="#c7d2fe" font-family="sans-serif" font-size="10.5">AstSchemaPacket (solo lectura)</text>

  <path d="M 590 160 L 590 332" stroke="#f472b6" stroke-width="2.5" stroke-dasharray="5,3"/>
  <polygon points="590,335 584,325 596,325" fill="#f472b6"/>
  <text x="582" y="250" fill="#f9a8d4" font-family="sans-serif" font-size="10.5" text-anchor="end">Inhibición + α,λ,β</text>
  <text x="582" y="264" fill="#f9a8d4" font-family="sans-serif" font-size="10.5" text-anchor="end">(NUNCA toca W₀)</text>
</svg>
"""
    (FIG_DIR / "fig4_trilayer_architecture_diagram.svg").write_text(svg4, encoding="utf-8")
    print(f"[PLOTS] Generated 4 SVG figures in {FIG_DIR}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: trilayer_freeze_and_plot.py [freeze|plot|audit [--ci]]")
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "freeze":
        cmd_freeze()
    elif cmd == "plot":
        cmd_plot()
    elif cmd == "audit":
        ci_flag = "--ci" in sys.argv[2:] or os.environ.get("CI", "").lower() == "true"
        cmd_audit(ci_mode=ci_flag)
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
