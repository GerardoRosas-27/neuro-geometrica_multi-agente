# Arquitectura #18 (`main`): `ECHO-AST-3L` y Red Viva Persistente `ECHO-AST-3L-LIVE v5.0`

**Estado en `main`:** Consolidada y auditada (`ECHO-AST-3L` congelado + `ECHO-AST-3L-LIVE v4.0` + **10 mejoras metacognitivas `v5.0`** integradas vía merge `--no-ff` desde `exp/trilayer-live-v5-real-metacog`).  
**Integridad congelada verificada:**
- `trilayer_consciousness/`: **`[AUDIT PASS] 8/8`** (`docs/trilayer_consciousness_v1/FROZEN.json`, `0` bytes modificados post-congelación)
- `aura-engine/crates/`: **`[AUDIT-v3 PASS]`** (`SHA-256 = cc90b95faa8a1885e308b81270a94babcb57b624a7323599edb8b38f0f366171`, `replay = EXACT`)
- `marcus_neurosymbolic/`: intacto (`44/44` tests Rust `--release`)
- `trilayer_live/` (`v5.0`): **`13/13` tests Rust `--release`**, `0` warnings Clippy, `0` violaciones Dale (`3,333,120` sinapsis Dale totales con Dual-Head `residual_head` + `residual_head_b`)

---

## 1. Visión Arquitectónica (De LLM Estático a Proceso Cognitivo Persistente con Metacognición Tipo-2)

![Esquema Arquitectónico ECHO-AST-3L](figures/fig4_trilayer_architecture_diagram.svg)

A diferencia de un pipeline estático de "tres LLM pasándose texto" (`Flat_3xTextRelay`), **`ECHO-AST-3L`** implementa un **bucle dinámico continuo en el tiempo** con tres capas superpuestas, cinco mecanismos dinámicos biológicos y cinco barreras de seguridad contra el *"bucle de locura"* por auto-reescritura irrestricta:

| Capa / Subsistemas | Implementación en `main` | Función Mecanicista Verificada |
|---|---|---|
| **Capa 1 — Motor Asociativo Rápido + GWT** | [`trilayer_consciousness/src/layer1_gwt.rs`](../../trilayer_consciousness/src/layer1_gwt.rs) | `K = 6` módulos en paralelo en la oscuridad, vía refleja 0-tick ante peligro, cuello de botella único GWT (`D_GWT = 8`) con coherencia de fase Kuramoto, curiosidad epistémica FEP $G(\pi)$, habituación IOR y pesos rápidos ortogonales $F_t^A \perp F_t^B$ en bola espectral $\Pi_\rho$. |
| **Capa 2 — Estela Retardada, Costura y AST** | [`trilayer_consciousness/src/layer2_ast.rs`](../../trilayer_consciousness/src/layer2_ast.rs) | (1) **Retardo consciente** $\Delta = 2$ ticks (~250 ms) tras la ignición física o el reflejo; (2) **costura temporal** $\psi_t^{\text{seam}}$ que superpone la huella saliente con la entrante; (3) **registro explícito del vínculo** `SelfObjectLink` ("este espacio *yo* iluminó el objeto $X$") + `AstPredictor` online del propio foco interno. |
| **Capa 3 — Monitor Metacognitivo (Doble Reflejo)** | [`trilayer_consciousness/src/layer3_meta.rs`](../../trilayer_consciousness/src/layer3_meta.rs) | Escala temporal lenta ($T = 4$ o interrupción inmediata); reutiliza `marcus_neurosymbolic::MetacognitiveController` + `SlowNeuromodGru`; lee **solo** la secuencia AST de Capa 2, detecta bucles obsesivos, contradicciones $A \perp B$ y ecos alucinatorios, emitiendo inhibición/reorientación y neuromoduladores $(\alpha_t, \lambda_t, \beta_t)$ **sin acceso mutable** a `W_0`. |
| **5 Mecanismos Biológicos de Seguridad** | [`trilayer_consciousness/src/safety.rs`](../../trilayer_consciousness/src/safety.rs) | `CoreWriteBarrier` (`W_0` SHA-256 inmutable en vigilia), `RealityAnchor` (veto sobre `InternalEcho`), `HabituationIorBrake`, `HomeostaticBody` (energía metabólica real + sueño obligatorio) y `OfflineSleepConsolidator` (EWC Fisher + replay SWR + poda microglial Conel, `0` violaciones Dale). |
| **Núcleo Persistente Rust v5.0 + Dual-Head Tri-Vía 128D + Calibrador Tipo-2 ACI/FOK** | [`trilayer_live/src/main.rs`](../../trilayer_live/src/main.rs) & [`trilayer_live/src/metacog_v4.rs`](../../trilayer_live/src/metacog_v4.rs) | Serialización y restauración **bit-a-bit exacta** (`PersistedLiveStateV4`, 5× SHA-256 64-hex, migración automática retrocompatible `v3 -> v4 -> v5` sin tocar `W_0`), replay SWR balanceado **50/50**, lectura **Tri-Vía** (`W_0` 16D + **Dual-Head `CorticalResidualHead128`** `residual_head` 100% + `residual_head_b` 80% bootstrap = `35,840` sinapsis Dale con EWC Fisher y `dual_head_js` + **`HopfieldCorticalBank` 128D × 4,096** con pureza local top-12), **`SecondOrderMetacogCalibrator` 16D** (calibración en 2 fases BCE+Brier → Platt balanceado), **`AciRiskController`** (`gamma = 0.12`, ventana `32`), **`FOK` prospectivo** pre-consulta y auditoría exacta SDT 4AFC intra-ID (`d'`, `meta-d'`, `M-ratio`, `AUROC2_ID`). |
| **Red Viva Infinita v5.0 + Dual Dale 3.33M + Bóveda 2048D** | [`scripts/live_mind_infinite_loop.py`](../../scripts/live_mind_infinite_loop.py) | Orquesta Nivel 1 (vigilia + `BoundedLearningBuffer`), Nivel 2 (`AuraFepCorticalLanguageModel` base congelado + **`DedicatedLlmDialogueCortex` dual-columna Dale** → **`3,333,120` sinapsis Dale totales**, `0` violaciones, `WM-CA1 8K`, `256 KB` replay, `8,192` muestras/sueño) y Nivel 3 (`LongTermKnowledgeVaultV3` **IDF-2048D** + JL 16D/128D sin fuga de etiquetas); interlocutor **stateless anti-eco** + historial aislado EN/ES/FR; **`EpistemicConsistencyChecker` v5** (rechazos EN/ES/FR, polaridad de negación, `_all_covered` 3%, `q_sim >= 0.90`); cierre seguro `SIGTERM`/`SIGINT` con `shutdown_consolidation`. |

---

## 2. Índice Maestro de Documentación y Artefactos

| Documento / Artefacto | Propósito | Estado / Veredicto |
|---|---|---|
| [`PLAN.md`](PLAN.md) | Preregistro inmutable de hipótesis `H_C1..H_C8`, 8 brazos de ablación y 6 escenarios `S1–S6` | Congelado pre-código |
| [`FROZEN.json`](FROZEN.json) & [`AUDIT.md`](AUDIT.md) | Hashes criptográficos SHA-256 de `trilayer_consciousness/` y auditoría automática | **`[AUDIT PASS] 8/8`** |
| [`RESULTADOS.md`](RESULTADOS.md) | Resultados completos `DEV` y `CONFIRM` ciego (`N = 16` semillas, 8 brazos, traza `demo`, 4 figuras SVG) | **`8/8 CONFIRM PASS`** |
| [`METACOGNITION_V5_BENCHMARK.md`](METACOGNITION_V5_BENCHMARK.md) | **Benchmark científico definitivo v5.0 (`N = 8` semillas × `1,440` sondas, Ejes 1–6 + Eje 7 LLM real `Qwen2.5-1.5B`, `fig7` & `fig8`)** | **Ejes 1–6: `5/9` checks (`FAIL` estricto) · Eje 7: `5/5 PASS`** |
| [`METACOGNITION_V4_BENCHMARK.md`](METACOGNITION_V4_BENCHMARK.md) | Benchmark histórico multi-semilla v4 (`N = 8` semillas × `160` sondas ciegas = `1,280` evaluaciones, IC 95%, `fig5` & `fig6`) | **`PASS` (`AUROC2 = 0.9518`, `ECE = 0.0934`)** |
| [`LIVE_V3_VALIDATION.md`](LIVE_V3_VALIDATION.md) | Suite base de **8 experimentos cognitivos, metacognición y ablaciones causales** (`v4.0`; script extendido en código a 10 pruebas en `v5.0`) | **`8/8 PASS` (`v4.0`)** |
| [`LIVE_V3_REAL_LLM_REPORT.md`](LIVE_V3_REAL_LLM_REPORT.md) | Reporte comparativo de corridas vivas reales con `Qwen2.5-1.5B-Instruct` (v3.1, v3.2 y **v4.0 Sueño `#34`**) | **`LIVE_LLM_HTTP` (`0` fallbacks)** |
| [`artifacts/trilayer_consciousness_v1/metacognition_v5_benchmark.json`](../../artifacts/trilayer_consciousness_v1/metacognition_v5_benchmark.json) | Datos JSON del benchmark multi-semilla v5.0 (`N = 8`, `0xB900..0xB907`, `1,440` sondas, 6 ejes) | **`PASSED: False` (`5/9`, `0` violaciones Dale)** |
| [`artifacts/trilayer_consciousness_v1/live_llm_metacog_v5_proof.json`](../../artifacts/trilayer_consciousness_v1/live_llm_metacog_v5_proof.json) | Prueba en vivo Eje 7 con `Qwen2.5-1.5B-Instruct` (`24` sondas, anti-eco, auto-corrección neta) | **`5/5 PASS` (`+29.17 pp`, `net +6`)** |
| [`artifacts/trilayer_consciousness_v1/metacognition_v4_benchmark.json`](../../artifacts/trilayer_consciousness_v1/metacognition_v4_benchmark.json) | Datos JSON del benchmark multi-semilla v4 (`N = 8`, 2,000 bootstrap IC 95% + p-valores pareados) | **`PASS` (`0` violaciones Dale)** |
| [`artifacts/trilayer_consciousness_v1/live_v3_validation.json`](../../artifacts/trilayer_consciousness_v1/live_v3_validation.json) | Resultados JSON verificados de los 8 experimentos de validación y ablaciones causales v4.0 | **`8/8 PASS`** |
| [`artifacts/trilayer_consciousness_v1/live_v4_0_real_llm_results.json`](../../artifacts/trilayer_consciousness_v1/live_v4_0_real_llm_results.json) | Telemetría íntegra de la corrida viva v4.0 con `Qwen2.5-1.5B-Instruct` (Sueño `#34`) | **`STOPPED_CLEAN` (`0` pérdidas)** |
| [`artifacts/trilayer_consciousness_v1/confirm_report.json`](../../artifacts/trilayer_consciousness_v1/confirm_report.json) | Datos crudos `CONFIRM` (`0xB700..0xB70F`, `16` semillas × `8` brazos) | Sellado |

---

## 3. Síntesis de Resultados Verificados

### 3.1 Benchmark Multi-Semilla de Metacognición Fiable v4 (`N = 8` semillas, `1,280` sondas ciegas, `0%` fuga)

![Diagrama de Fiabilidad y Curva Riesgo-Cobertura](figures/fig5_metacog_v4_reliability_and_risk_coverage.svg)

![Resultados Multi-Semilla con IC 95%](figures/fig6_metacog_v4_multiseed_ablations.svg)

Evaluado con protocolo estricto anti-fuga (`T1 = 140` entrenamiento → `T2 = 100` y `T3 = 90` calibración precuencial dentro de `train_buckets` → evaluación congelada ciega de `40` familiares + `60` held-out 15% + `30` OOD incontables disjuntas + `30` contradicciones adversariales disjuntas por semilla; 8/8 victorias pareadas en todas las dimensiones principales, `p = 0.003906`, `0` violaciones Dale):

| Dimensión Metacognitiva / Cortical | Línea Base (Raw 1º-Orden / `W_0`) | `ECHO-AST-3L-LIVE v4.0` (Media e IC 95%) | Mejora |
|---|---|---|---|
| **Sensibilidad Tipo-2 (`AUROC2` ↑)** | `0.8987 [0.8852, 0.9111]` | **`0.9518 [0.9448, 0.9594]`** | `+0.0530` (`8/8` semillas) |
| **Error de Calibración (`ECE` 10-bins ↓)** | `0.2613 [0.2466, 0.2726]` | **`0.0934 [0.0812, 0.1061]`** | `-0.1679` (`2.8×` menos error) |
| **Puntuación Propia (`Brier` ↓ / `BSS` ↑)** | `0.2177 [0.2095, 0.2265]` | **`0.0867 [0.0800, 0.0926]`** (`BSS = +0.602`) | `8/8` semillas |
| **Riesgo–Cobertura (`AURC` ↓ / `E-AURC` ↓)** | `0.2107 [0.1977, 0.2251]` | **`0.1871 [0.1731, 0.2000]`** (`E-AURC = 0.0220`) | Reducción estricta de riesgo |
| **Exactitud Selectiva @ 70% / @ 50% (↑)** | `63.9%` (global `48.7%`) | **`67.0% [64.8%, 69.2%]`** (`@50% = 85.0%`) | `+18.3 pp` vs global |
| **Abstención OOD / Incontables (↑)** | `0.0%` | **`98.8% [97.1%, 100.0%]`** | `237/240` sondas ciegas |
| **Cuarentena Adversarial (↑)** | `0.0%` | **`100.0% [100.0%, 100.0%]`** | `240/240` contradicciones |
| **Precisión en `FAST_COMMIT` (↑)** | `48.7%` (sin filtro) | **`92.9% [90.5%, 95.2%]`** | `+44.2 pp` en aceptación rápida |
| **Generalización 4-clases Held-Out (0% fuga, ↑)** | `W_0`: `44.6% [37.3%, 51.9%]` | **Tri-Vía (`Res128+Hop128+W_0`):** **`63.1% [58.8%, 68.3%]`** | `+18.5 pp` (`Res128 = 63.5%`) |
| **Envenenamiento de Memoria (Bucle Cerrado ↓)** | Política ciega: `50.0%` | **Control Cerrado v4:** **`0.0% [0.0%, 0.0%]`** (recall válido `97.1%`) | `0` corrupciones aceptadas |

### 3.2 Suite Cognitiva, Metacognición y Ablaciones Causales `ECHO-AST-3L-LIVE v4.0` (`8/8 PASS`)

| # | Experimento (`scripts/validate_live_mind_v3.py`, baseline `v4.0`) | Resultado | Evidencia clave |
|---:|---|---|---|
| 1 | **Continuidad bit-a-bit tras reinicio (5× SHA-256)** | ✅ PASS | `W_0`/`EWC`/`Fisher`/`Res128`/`Metacog` SHA-256 64-hex idénticos, `max_prob_diff = 0.0`, `max_meta_diff = 0.0`, `0` discrepancias en 10 ticks gemelos, checkpoint adulterado rechazado |
| 2 | **Aprendizaje fuera de corpus (24 hechos, Dual Dale 1.32M)** | ✅ PASS | BPB `5.2709 → 0.5869` (`Δ = -4.6840`), PPL `38.61 → 1.502`, Bóveda `0 → 24/24`, Hopfield 128D `100%`, `0` violaciones Dale, olvido `canon_md = +0.0000` |
| 3 | **No olvido tras 100 conceptos nuevos + Tri-Vía 128D** | ✅ PASS | Recarga disco `130/130` (`disk_sync = 100%`, `10/10` updates), `RetCore = 100.0%`, **`RetRes128 = 96.9%`**, **`RetTri128 = 100.0%`**, `HopCls = 100.0%`, `canon_md_Δ = +0.0000` |
| 4 | **Generalización (15% held-out 0% fuga + parafraseo + Res128)** | ✅ PASS | Held-out `4.9723 → 2.5266 BPB` (`Δ = -2.4457`), parafraseo Top-1/Top-3 `100%`, 4-clases sin fuga: `W_0 = 36.2%` → **`Res128 = 52.5%` / `Tri128 = 52.5%`** (azar `25.0%`) |
| 5 | **Autonomía, conflictos, auto-consistencia, idioma aislado y discovery** | ✅ PASS | Recall conflictos `90%`, `0%` FP (`fmt_FP = 0`), auto-consistencia `True`, historial EN/ES/FR aislado `True`, `24/24` inéditos + `4/4` verificaciones |
| 6 | **Ablación causal base (4 brazos)** | ✅ PASS | `Full_LiveV4` supera estrictamente a `No_Sleep`, `No_Vault` y `No_Interlocutor` en sus respectivos ejes causales |
| 7 | **Metacognición Tipo-2 fiable multi-semilla (`N = 5`, `800` sondas)** | ✅ PASS | `AUROC2 = 0.9529`, `ECE = 0.0854`, `0` violaciones Dale |
| 8 | **Ablación causal de metacognición y bucle cerrado (4 brazos)** | ✅ PASS | `Full_LiveV4` (`AUROC2 = 0.9644`, `ECE = 0.0777`, `HO4 = 63.3%`, `Poison = 0.0%`) supera a `No_MetaCalib_RawConf` (`ECE = 0.2531`), `No_Residual128_LinearW0` (`HO4 = 40.0%`) y `No_ClosedLoop_Verify` (`Poison = 50.0%`) |

*(Nota: en `v5.0` el script [`scripts/validate_live_mind_v3.py`](../../scripts/validate_live_mind_v3.py) fue ampliado en código a 10 pruebas, pero tras los ajustes finales de Rust aún no se ha re-ejecutado como corrida `10/10`; el baseline verificado en disco permanece en `8/8 PASS`.)*

### 3.3 Núcleo Congelado `ECHO-AST-3L` — `CONFIRM` Ciego (`16` semillas `0xB700..0xB70F`, `8/8 PASS`)

- **`H_C1–H_C8`:** cobertura en silencio `1.000`, continuidad de costura `0.962` (`S2Bind = +13.09 pp`), auto-predicción AST `+48.4 pp` (`Brier -0.1889`), escape de bucles `+41.02 pp`, `F1_contradicción = 1.000`, barrera anti-locura (`RetA = 100%`, `madness -0.5233` vs `Unsafe_DirectCoreWrite`), `100%` rechazo tóxico en sueño, `0` violaciones Dale y replay IEEE-754 bit-exacto.

### 3.4 Benchmark Definitivo de Metacognición `ECHO-AST-3L-LIVE v5.0` (6 Ejes `N = 8` + Eje 7 LLM Real)

![Fig 7 — SDT Intra-ID, Doble Disociación Causal y FOK v5.0](figures/fig7_metacog_v5_sdt_dissociation_fok.svg)

![Fig 8 — ACI Post-Shift, Transferencia Cross-Domain y Fluidez Engañosa v5.0](figures/fig8_metacog_v5_aci_transfer_deceptive.svg)

Reporte completo en [`METACOGNITION_V5_BENCHMARK.md`](METACOGNITION_V5_BENCHMARK.md). Resumen de los **7 ejes** (`N = 8` semillas `0xB900..0xB907`, `1,440` sondas ciegas, `0%` fuga, `0` violaciones Dale, `397.83s`; **Ejes 1–6: `5/9` checks PASS / `PASSED: False`**; **Eje 7 en vivo con `Qwen2.5-1.5B-Instruct`: `5/5 PASS`**, `215.97s`):

| Eje | Métrica Clave | Resultado `v5.0` (IC 95%) | Estado |
| :--- | :--- | :--- | :---: |
| **1a. SDT Intra-ID** | `AUROC2_ID` / `M-ratio` | `0.8572 [0.8394, 0.8739]` (`raw 0.8524`, `p=0.3633`) · **`M-ratio = 1.7886 [1.6533, 1.9109]`** (`d'=1.2549`, `meta-d'=2.2261`) | `AUROC2_ID >= 0.72` ✅ · `M-ratio` ✅ · `> raw p<=0.05` ❌ |
| **1b. Mezcla Completa** | `AUROC2` / `ECE` / `BSS` / `OOD` / `Adv` / `Poison` | **`0.9552`** / **`0.0558 (-40.3% vs v4)`** / `0.5991` (vs `>=0.60`) / **`99.17%`** / **`100.0%`** / **`0.0%`** (`HO4: 42.5% → 64.2%`) | ❌ (`BSS -0.0009`) |
| **2. FOK Prospectivo** | `LLM Saved` / `Acc/Call` / `Ans Acc` | **`40.21%`** / **`0.6667 → 1.0989 (+0.4322)`** / **`98.59%`** (`p=0.003906`) | ✅ PASS |
| **3. Doble Disociación** | `Δd'` / `ΔAUROC2` / `ΔFC` / `ρ` SNR-igualado | **`0.0`** / **`0.8677`** / **`0.7674`** (`p=0.003906`) / **`0.975`** (agregado `1.000`, `abstain +0.4094`) | ✅ PASS |
| **4. ACI Shift (`t=80`)** | Error Post-Shift (`static → aci`) | `0.1907 →` **`0.0804 [0.0179, 0.1666]`** (`-0.1104`, `0.000` en `5/8` semillas, `6/8` wins, `p=0.1445`) | ❌ (`p <= 0.05`) |
| **5. Cross-Domain `{0,2}→{1,3}`** | `AUROC2 Full` / `ID` / `ECE` | **`0.9682`** / **`0.9075`** / **`0.0926`** | ✅ PASS |
| **6. Fluidez Engañosa** | `AUROC2 Meta vs Surf` / `Block` | `0.7822` vs `0.0097` (`+0.7725`, `p=0.003906`) / **`98.44%`** | ❌ (`AUROC2 < 0.85`) |
| **7. Live `Qwen2.5-1.5B-Instruct`** | `Raw→Sel` / `Unans` / `Confl` / `Net` / `Ecos` | **`58.33% → 87.50% (+29.17 pp)`** / **`8/8 (100%)`** / **`6/8 (75%)`** / **`+6 (6/0)`** / **`0`** | ✅ **`5/5 PASS`** |

**Interpretación honesta:** `v5.0` demuestra cinco propiedades sólidas de metacognición funcional (calibración aguda `ECE = 0.0558` con `M-ratio = 1.79`, utilidad prospectiva FOK, doble disociación causal exacta `Δd' = 0.0`, transferencia cross-domain `{0,2}→{1,3}` y auto-corrección neta `+6` sin ecos frente a `Qwen2.5-1.5B-Instruct`), dejando documentados con transparencia 4 umbrales estrictos abiertos (`AUROC2_ID > raw` `p=0.3633`, `BSS 0.5991`, `ACI` `p=0.1445` y `deceptive_auroc2 0.7822`).

---

## 4. Comandos de Reproducción Exacta

```bash
# 1. Pruebas y auditoría del núcleo congelado ECHO-AST-3L y AURA v3 Genesis
(cd trilayer_consciousness && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release)
python3 scripts/trilayer_freeze_and_plot.py audit
python3 aura-engine/freeze_and_verify_v3.py audit

# 2. Pruebas y compilación release del puente persistente v5.0 (13/13 tests, 0 warnings)
(cd trilayer_live && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release && cargo build --release)

# 3. Benchmarks científicos multi-semilla de metacognición (v4 y v5.0 + fig5..fig8)
python3 -u scripts/validate_metacognition_v4.py
python3 -u scripts/validate_metacognition_v5.py

# 4. Prueba Eje 7 en vivo contra servidor OpenAI-compatible local (ej. Qwen2.5-1.5B-Instruct)
python3 -u scripts/validate_live_llm_metacog_v5.py \
  --llm-api-base http://127.0.0.1:8088/v1 --llm-model qwen2.5-1.5b-instruct

# 5. Suite cognitiva, metacognición y ablaciones causales (baseline v4.0 8/8 PASS; extendida a 10 tests en v5.0)
python3 -u scripts/validate_live_mind_v3.py

# 6. Ejecutar la Red Viva v5.0 en modo infinito conectada a un LLM real OpenAI-compatible
python3 -u scripts/live_mind_infinite_loop.py \
  --max-sleeps 0 --wake-ticks-per-cycle 80 --buffer-bytes 65536 --sleep-neural-samples 8192 --tick-sleep 0.0 \
  --llm-api-base http://127.0.0.1:8088/v1 --llm-model qwen2.5-1.5b-instruct --llm-max-tokens 72

# 7. Consultar estado vivo o detener con consolidación final sin pérdida
python3 scripts/live_mind_infinite_loop.py --status
kill -TERM "$(cat data/live_mind/live_mind.pid)"
```

---

## 5. Alcance Científico Honesto y Limitaciones

1. **Metacognición funcional verificada $\neq$ experiencia subjetiva (*qualia*):** `ECHO-AST-3L-LIVE v5.0` demuestra estadísticamente sensibilidad metacognitiva Tipo-2 (`AUROC2 = 0.9552`, `AUROC2_ID = 0.8572`, `M-ratio = 1.7886`), calibración aguda (`ECE = 0.0558`, `-40.3%` vs v4), FOK prospectivo, doble disociación causal (`Δd' = 0.0`), transferencia cross-domain (`AUROC2_ID = 0.9075`), abstención OOD (`99.17%`), cero envenenamiento (`0.0%`) y auto-corrección neta `+6` sin ecos con `Qwen2.5-1.5B-Instruct`; no demuestra fenomenología subjetiva ni AGI.
2. **Desacoplamiento Dual-Head Tri-Vía 128D transparente:** `W_0` (`4×16`) protege al `100%` la identidad núcleo pero satura linealmente cerca del `42.5%–44.6%` en texto held-out 4-clases; **Dual-Head `CorticalResidualHead128`** (`35,840` sinapsis Dale con EWC) + **`HopfieldCorticalBank` 128D × 4,096** elevan la generalización real sin fuga a **`64.2%`** (`+21.7 pp`) y la retención a **`100.0%`**.
3. **Verificación epistémica frente a LLMs externos y estado persistente:** `EpistemicConsistencyChecker` v5 usa llamadas *stateless* anti-eco para aislar cada re-resolución ciega; la red viva `data/live_mind/` se detuvo limpiamente y permanece en el checkpoint verificado de Sueño `#34` (`v4.0`) mientras los 4 umbrales estrictos abiertos de `v5.0` (`AUROC2_ID > raw`, `BSS 0.5991`, `ACI p=0.1445`, `deceptive_auroc2 0.7822`) quedan registrados para trabajo futuro.
