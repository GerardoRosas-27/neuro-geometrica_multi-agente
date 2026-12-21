# Benchmark Científico Definitivo de Metacognición — `ECHO-AST-3L-LIVE v5.0`

- **Fecha UTC:** `2026-12-20T08:26:25Z`
- **Semillas independientes:** `N = 8` (`0xB900..0xB907`) · `1440` sondas ciegas · **0% fuga**
- **Violaciones de Ley de Dale:** `0`
- **Veredicto global (6/6 Ejes multi-semilla):** `FAIL`

| Eje | Métrica | Media (IC 95%) | Umbral | Estado |
| :--- | :--- | :---: | :---: | :---: |
| 1. SDT Intra-ID | `AUROC2_ID` | **0.8572** (raw `0.8524`, `p=0.363281`) | `>= 0.72` y `> raw` | ❌ |
| 1. SDT Intra-ID | `M-ratio (meta-d'/d')` | **1.7886** (`d'=1.25`) | `>= 0.75` | ✅ |
| 1. Mezcla Completa | `AUROC2 / ECE / BSS` | `0.9552` / `0.0558` / `0.5991` | `>=0.94 / <=0.075 / >=0.60` | ❌ |
| 2. FOK Prospectivo | `LLM Saved / Gain Acc/Call` | `40.2%` / `+0.432` (`p=0.003906`) | `>=30% / >=+0.25` | ✅ |
| 3. Doble Disociación | `Δd' / ΔAUROC2 / ΔFC / ρ` | `0.0e+00` / `0.868` / `0.767` / `0.975` | `<1e-9 / >=0.25 / >=0.15 / >=0.95` | ✅ |
| 4. ACI Shift Control | `Err Post-Shift (ACI vs Static)` | `0.0804` vs `0.1907` (`p=0.144531`) | `ACI < Static` y `<=0.16` | ❌ |
| 5. Cross-Domain | `AUROC2 Full / ID / ECE` | `0.9682` / `0.9075` / `0.0926` | `>=0.85 / >=0.68 / <=0.12` | ✅ |
| 6. Fluidez Engañosa | `AUROC2 Meta vs Surf / Block` | `0.7822` vs `0.0097` / `98.4%` | `>=0.85 / >=+0.15 / >=90%` | ❌ |

![Fig 7](figures/fig7_metacog_v5_sdt_dissociation_fok.svg)
![Fig 8](figures/fig8_metacog_v5_aci_transfer_deceptive.svg)

---

## 1. Las 10 Mejoras Arquitectónicas y de Validación (`v5.0`)

1. **Ensamble Cortical Dual-Cabeza Dale (`residual_head` + `residual_head_b`):** `35,840` sinapsis Dale en Rust (`0` violaciones), Head A entrenada al `100%` y Head B con bootstrap `80%`, exponiendo varianza epistémica neuronal pura (`dual_head_js`) sin fugas de etiqueta.
2. **Geometría Pre-Softmax y Pureza Local Hopfield:** añade `res_logit_margin`, `res_hidden_l2_norm` (reescalada `/0.40`) y `hop_neighborhood_purity` top-12 (`16D` totales en `SecondOrderMetacogCalibrator`, retrocompatible con v4 `12D`).
3. **Calibración en Dos Fases (BCE+Brier → Platt balanceado por clase y riesgo OOD):** `sleep_calibrate` con anclaje L2 al prior biológico invariante de dominio, reponderación de riesgo OOD/conflicto y des-saturación de probabilidades `[1e-6, 1 - 1e-6]`.
4. **Barajado Fisher–Yates Determinista y Guarda de Calibración Pre-Sueño:** corrige el colapso del stride modular en mini-lotes y evita contaminar `calib_buffer` con pasos sin entrenar del Ciclo 1.
5. **SDT Tipo-2 Exacto 4AFC Intra-ID (Maniscalco & Lau 2012):** separa estrictamente `heldout_unseen` de OOD/adversarial reportando `d'`, `meta-d'`, `M-ratio` y `AUROC2_ID` puro.
6. **Metacognición Prospectiva (`FOK` — Feeling of Knowing):** enrutamiento pre-consulta (`SELF_ANSWER_FROM_MEMORY` / `QUERY_LLM_EPISTEMIC` / `ABSTAIN_PRE_QUERY`) calibrado para embeddings solo-pregunta.
7. **Doble Disociación Causal (1er vs 2º Orden):** intervención `second_order_perturbation = "invert"` (altera confianza y control sin mover `d'` de 1er orden) + barrido de ruido gaussiano con igualación SNR `128D` vs `16D`.
8. **Adaptive Conformal Inference (`AciRiskController`, Gibbs & Candès 2021):** ajuste conformal en línea post-sueño (`gamma = 0.12`, ventana deslizante `32`, corte de seguridad `alpha_t <= 0.015`, reset limpio `reset_after_sleep()`).
9. **Pre-Calibración LOO Zero-Cold-Start (`warmup_metacog`) y Desacoplamiento Estructural:** elimina el arranque frío al migrar `v4 → v5` sin tocar `W_0` y separa `structural_integrity_ok` de `w0_self_doubt_only`.
10. **Interlocutor Stateless Anti-Eco + Verificador Epistémico v5 (`EpistemicConsistencyChecker`):** `_call_openai_http_stateless`, re-resolución ciega independiente, detección de rechazos EN/ES/FR y ecos meta-evaluativos (`"The answer is accurate."`), polaridad de negación, compatibilidad numérica estricta (`_all_covered`, tolerancia `3%`) y *break* por coincidencia exacta de pregunta (`q_sim >= 0.90`).

---

## 2. Eje 7 — Prueba Real en Vivo con `Qwen2.5-1.5B-Instruct` (`LIVE_LLM_HTTP`, `5/5 PASS`)

Fuente verificada: [`artifacts/trilayer_consciousness_v1/live_llm_metacog_v5_proof.json`](../../artifacts/trilayer_consciousness_v1/live_llm_metacog_v5_proof.json) (`215.97s`, `http://127.0.0.1:8088/v1`, `qwen2.5-1.5b-instruct`).

| Métrica Eje 7 (24 sondas: 16 factuales + 8 incontables) | Valor | Umbral | Estado |
| :--- | :---: | :---: | :---: |
| Abstención en incontables (`unanswerable_abstention_rate`) | **`100.0%` (`8/8`)** | `>= 87.5%` | ✅ |
| Ecos por contaminación de historial (`history_pollution_echo_count`) | **`0`** | `== 0` | ✅ |
| Exactitud bruta (`24` sondas) → Selectiva aceptada (`16` sondas) | **`58.33% → 87.50%` (`+29.17 pp`)** | `sel > raw` | ✅ |
| Recuperación de conflicto (`conflict_recovery_rate`) | **`75.0%` (`6/8`)** | `>= 75.0%` | ✅ |
| Auto-corrección neta (`wrong→right` / `right→wrong`) | **`+6` (`6 / 0`)** | `>= 0` | ✅ |

---

## 3. Comparativa Directa `v4.0` vs `v5.0`

| Dimensión | `ECHO-AST-3L-LIVE v4.0` | `ECHO-AST-3L-LIVE v5.0` | Lectura |
| :--- | :---: | :---: | :--- |
| Tests Rust `trilayer_live` (`--release`) | `8/8 PASS` | **`13/13 PASS`** (`0` lints) | +5 tests (Dual Dale, SDT 4AFC, ACI, FOK, v4→v5) |
| Sinapsis Dale totales (`0` viol.) | `3,315,200` | **`3,333,120`** | Dual-Head `residual_head` + `residual_head_b` (`35,840`) |
| `AUROC2` mezcla completa (`N = 8`) | `0.9518` (`1,280` sondas) | **`0.9552 [0.9497, 0.9605]`** (`1,440` sondas) | Mejora mantenida en mezcla más estricta |
| `ECE` 10-bins mezcla completa (↓) | `0.0934 [0.0812, 0.1061]` | **`0.0558 [0.0474, 0.0647]`** | **-40.3% error de calibración** |
| `Brier Skill Score` (↑) | `+0.602` | `0.5991 [0.5787, 0.6192]` | Empate práctico (`-0.0009` vs `0.60`) |
| `OOD Abst` / `Adv Quar` / `Poison` | `98.8%` / `100%` / `0.0%` | **`99.17%` / `100.0%` / `0.0%`** | Sin fugas ni envenenamiento |
| `HO4` held-out sin fuga (`W_0` → `Res128`/`Tri`) | `44.6% → 63.5% / 63.1%` | `42.5% →` **`64.2%`** `/ 63.0%` | +21.7 pp sobre `W_0` lineal |
| Eje 1b Intra-ID puro (`AUROC2_ID` / `M-ratio`) | No medido en v4 | **`0.8572`** (`raw 0.8524`, `p=0.363`) / **`1.7886`** | Alta eficiencia SDT sin relleno OOD |
| Eje 2 FOK prospectivo (`LLM Saved` / `Gain`) | No medido en v4 | **`40.2%` / `+0.432`** (`p=0.0039`, `ans=98.6%`) | ✅ `8/8` victorias |
| Eje 3 Doble Disociación (`Δd' / ΔAUC / ΔFC / ρ`) | No medido en v4 | **`0.0 / 0.868 / 0.767 / 0.975`** | ✅ `8/8` (`ρ` agregado = `1.000`) |
| Eje 4 ACI shift abrupto (`t=80`) | No medido en v4 | **`0.1907 → 0.0804`** (`-11.0 pp`, `6/8`, `p=0.145`) | Reduce >50% del error; pendiente potencia `p` |
| Eje 5 Cross-Domain `{0,2} → {1,3}` | No medido en v4 | **`0.9682 / ID 0.9075 / ECE 0.0926`** | ✅ Transferencia genuina |
| Eje 6 Fluidez engañosa (`Meta vs Surf / Block`) | No medido en v4 | **`0.7822 vs 0.0097 / 98.4%`** (`p=0.0039`) | Bloquea `98.4%`; ranking `< 0.85` |
| Eje 7 Live LLM `Qwen2.5-1.5B` (anti-eco / lift) | Eco en Sueño `#34` | **`0` ecos, `100%` abst, `+29.2 pp`, `net +6`** | ✅ `5/5 PASS` |

---

## 4. Interpretación Científica Honesta

- **Qué queda demostrado sólidamente:** El sistema exhibe **metacognición funcional real** (no meramente cosmética) en cinco propiedades difíciles: (1) calibración probabilística aguda (`ECE = 0.0558`, `-40.3%` vs v4) con `M-ratio = 1.79` en `heldout_unseen` puro; (2) utilidad prospectiva `FOK` (`40.2%` ahorro LLM, `+0.432` exactitud/llamada, `p = 0.0039`); (3) **doble disociación causal exacta** entre monitoreo y control (`Δd' = 0.0`, caída `ΔAUROC2 = 0.868`, `ΔFC = 0.767`, `ρ = 0.975`); (4) **transferencia cross-domain estricta `{0,2} → {1,3}`** (`AUROC2_ID = 0.9075`, `ECE = 0.0926`); y (5) **corrección neta positiva con un LLM real (`Qwen2.5-1.5B-Instruct`)** (`+29.17 pp` selectivo, `8/8` incontables abstenidos, `0` ecos, `wrong→right = 6`, `right→wrong = 0`).
- **Qué 4 umbrales estrictos NO se alcanzaron (fronteras abiertas honestas):**
  1. `axis1_id_meta_gt_raw_p05`: `AUROC2_ID` medio supera ligeramente a `raw` (`0.8572` vs `0.8524`, `+0.0048`), pero solo en `5/8` semillas (`p = 0.3633`). En muestras ID limpias donde `p_max_tri` ya concentra mucha información (`r ≈ 0.60–0.65`), el calibrador añade principalmente **calibración** y **seguridad OOD**, no un salto estadísticamente significativo en ordenamiento puro sobre `raw_conf`.
  2. `axis1_full_thresholds` (`BSS`): `ECE = 0.0558`, `AUROC2 = 0.9552`, `OOD = 99.17%`, `Adv = 100.0%` y `Poison = 0.0%` aprueban holgadamente, pero `BSS = 0.5991` quedó a **`-0.0009`** del umbral preregistrado `0.6000`.
  3. `axis4_aci_pass` (`p <= 0.05`): ACI redujo el error medio post-shift de `0.1907` a **`0.0804`** (`-11.04 pp`, `0.000` de error en `5/8` semillas), pero 2 semillas (`0xB900`, `0xB904`) tuvieron pocos ítems aceptados y penalizaron el test de signos pareado (`6/8`, `p = 0.1445`).
  4. `axis6_deceptive_pass` (`AUROC2 >= 0.85`): el sistema aplasta al atajo superficial (`0.7822` vs `0.0097`, `p = 0.0039`) y bloquea el **`98.44%`** de los engaños fluidos, pero su ranking continuo `AUROC2_meta = 0.7822` quedó bajo `0.85` porque varios positivos held-out también reciben confianza moderada conservadora tras el centrado `PRIOR_B_OUT = -5.35`.
- **Nota de alcance:** *metacognición funcional verificada $\neq$ conciencia subjetiva (qualia)*. La red viva `data/live_mind/` permaneció en su checkpoint limpio de Sueño `#34` y el servidor local `Qwen2.5-1.5B-Instruct` quedó detenido tras la validación del Eje 7.
