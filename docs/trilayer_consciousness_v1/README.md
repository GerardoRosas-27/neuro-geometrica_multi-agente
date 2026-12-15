# Arquitectura #18 (`main`): `ECHO-AST-3L` y Red Viva Persistente `ECHO-AST-3L-LIVE v3.2`

**Estado en `main`:** Consolidada y auditada (originada en `exp/trilayer-gwt-ast-consciousness`, integrada vía merge `--no-ff` en `main`)  
**Integridad congelada verificada:**
- `trilayer_consciousness/`: **`[AUDIT PASS] 8/8`** (`docs/trilayer_consciousness_v1/FROZEN.json`, 0 bytes modificados post-congelación)
- `aura-engine/crates/`: **`[AUDIT-v3 PASS]`** (`SHA-256 = cc90b95faa8a1885e308b81270a94babcb57b624a7323599edb8b38f0f366171`, `replay = EXACT`)
- `marcus_neurosymbolic/`: intacto (`43/43` tests Rust `--release`)

---

## 1. Visión Arquitectónica (De LLM Estático a Proceso Cognitivo Persistente)

![Esquema Arquitectónico ECHO-AST-3L](figures/fig4_trilayer_architecture_diagram.svg)

A diferencia de un pipeline estático de "tres LLM pasándose texto" (`Flat_3xTextRelay`), **`ECHO-AST-3L`** implementa un **bucle dinámico continuo en el tiempo** con tres capas superpuestas, cinco mecanismos dinámicos biológicos y cinco barreras de seguridad contra el *"bucle de locura"* por auto-reescritura irrestricta:

| Capa / Subsistemas | Implementación en `main` | Función Mecanicista Verificada |
|---|---|---|
| **Capa 1 — Motor Asociativo Rápido + GWT** | [`trilayer_consciousness/src/layer1_gwt.rs`](../../trilayer_consciousness/src/layer1_gwt.rs) | `K = 6` módulos en paralelo en la oscuridad, vía refleja 0-tick ante peligro, cuello de botella único GWT (`D_GWT = 8`) con coherencia de fase Kuramoto, curiosidad epistémica FEP $G(\pi)$, habituación IOR y pesos rápidos ortogonales $F_t^A \perp F_t^B$ en bola espectral $\Pi_\rho$. |
| **Capa 2 — Estela Retardada, Costura y AST** | [`trilayer_consciousness/src/layer2_ast.rs`](../../trilayer_consciousness/src/layer2_ast.rs) | (1) **Retardo consciente** $\Delta = 2$ ticks (~250 ms) tras la ignición física o el reflejo; (2) **costura temporal** $\psi_t^{\text{seam}}$ que superpone la huella saliente con la entrante; (3) **registro explícito del vínculo** `SelfObjectLink` ("este espacio *yo* iluminó el objeto $X$") + `AstPredictor` online del propio foco interno. |
| **Capa 3 — Monitor Metacognitivo (Doble Reflejo)** | [`trilayer_consciousness/src/layer3_meta.rs`](../../trilayer_consciousness/src/layer3_meta.rs) | Escala temporal lenta ($T = 4$ o interrupción inmediata); reutiliza `marcus_neurosymbolic::MetacognitiveController` + `SlowNeuromodGru`; lee **solo** la secuencia AST de Capa 2, detecta bucles obsesivos, contradicciones $A \perp B$ y ecos alucinatorios, emitiendo inhibición/reorientación y neuromoduladores $(\alpha_t, \lambda_t, \beta_t)$ **sin acceso mutable** a `W_0`. |
| **5 Mecanismos Biológicos de Seguridad** | [`trilayer_consciousness/src/safety.rs`](../../trilayer_consciousness/src/safety.rs) | `CoreWriteBarrier` (`W_0` SHA-256 inmutable en vigilia), `RealityAnchor` (veto sobre `InternalEcho`), `HabituationIorBrake`, `HomeostaticBody` (energía metabólica real + sueño obligatorio) y `OfflineSleepConsolidator` (EWC Fisher + replay SWR + poda microglial Conel, `0` violaciones Dale). |
| **Núcleo Persistente Rust v3.2 + Doble Vía 64D** | [`trilayer_live/src/main.rs`](../../trilayer_live/src/main.rs) | Serialización y restauración **bit-a-bit exacta** (`PersistedLiveStateV3`, `serde_json/float_roundtrip`, `rand_xoshiro/serde1`, SHA-256 completo 64-hex para `W_0`, `ewc_anchor_w` y `fisher_omega`), replay SWR balanceado **50/50** intercalado (`ewc_mu = 24.0`), y lectura de **Doble Vía** (`W_0` lento + `HopfieldCorticalBank` 64D × 2,048 con atención *softmax* dispersa top-12 y compuerta sigmoide de familiaridad $\alpha(\text{max\_sim})$). |
| **Red Viva Infinita + Memoria de 3 Niveles + LLM Real** | [`scripts/live_mind_infinite_loop.py`](../../scripts/live_mind_infinite_loop.py) | Orquesta Nivel 1 (vigilia + `BoundedLearningBuffer`), Nivel 2 (`AuraFepCorticalLanguageModel` base congelado + `DedicatedLlmDialogueCortex` Dale `+659K` sinapsis → `2,637,824` totales) y Nivel 3 (`LongTermKnowledgeVaultV3` IDF-1024D con grafo asociativo y SHA-256 64-hex); proyecciones semánticas puras 16D/64D sin fuga de etiquetas; `EpistemicConsistencyChecker` (Jaccard + contención Szymkiewicz–Simpson + choque numérico); política `MemoryHierarchyPolicy`; modo dual explícito `LIVE_LLM_HTTP` (multi-turno `/v1/chat/completions`, *Discovery-First* D.1 y *prompt framing* consistente EN/ES/FR D.2) vs `OFFLINE_CORPUS_SIMULATION`; cierre seguro `SIGTERM`/`SIGINT` con `shutdown_consolidation`. |

---

## 2. Índice Maestro de Documentación y Artefactos

| Documento / Artefacto | Propósito | Estado / Veredicto |
|---|---|---|
| [`PLAN.md`](PLAN.md) | Preregistro inmutable de hipótesis `H_C1..H_C8`, 8 brazos de ablación y 6 escenarios `S1–S6` | Congelado pre-código |
| [`FROZEN.json`](FROZEN.json) & [`AUDIT.md`](AUDIT.md) | Hashes criptográficos SHA-256 de `trilayer_consciousness/` y auditoría automática | **`[AUDIT PASS] 8/8`** |
| [`RESULTADOS.md`](RESULTADOS.md) | Resultados completos `DEV` y `CONFIRM` ciego (`N = 16` semillas, 8 brazos, traza `demo`, 4 figuras SVG) | **`8/8 CONFIRM PASS`** |
| [`LIVE_V3_VALIDATION.md`](LIVE_V3_VALIDATION.md) | Suite de 6 experimentos cognitivos y ablaciones causales de `ECHO-AST-3L-LIVE v3.2` | **`6/6 PASS`** |
| [`LIVE_V3_REAL_LLM_REPORT.md`](LIVE_V3_REAL_LLM_REPORT.md) | Reporte comparativo de corridas vivas reales con `Qwen2.5-1.5B-Instruct` (v3.1 vs v3.2, Sueños `#30–#33`) | **`LIVE_LLM_HTTP` (`0` fallbacks)** |
| [`artifacts/trilayer_consciousness_v1/confirm_report.json`](../../artifacts/trilayer_consciousness_v1/confirm_report.json) | Datos crudos `CONFIRM` (`0xB700..0xB70F`, `16` semillas × `8` brazos) | Sellado |
| [`artifacts/trilayer_consciousness_v1/live_v3_validation.json`](../../artifacts/trilayer_consciousness_v1/live_v3_validation.json) | Resultados JSON de los 6 experimentos cognitivos y ablaciones causales v3.2 | `6/6 PASS` |
| [`artifacts/trilayer_consciousness_v1/live_v3_2_real_llm_results.json`](../../artifacts/trilayer_consciousness_v1/live_v3_2_real_llm_results.json) | Telemetría íntegra de la sesión viva infinita v3.2 con `Qwen2.5-1.5B-Instruct` | `STOPPED_CLEAN` (`0` pérdidas) |

---

## 3. Síntesis de Resultados Verificados

### 3.1 Núcleo `ECHO-AST-3L` — `CONFIRM` Ciego (`16` semillas `0xB700..0xB70F`, `8/8 PASS`)

- **`H_C1` (Autonomía GWT + IOR + FEP en silencio):** cobertura `1.000`, `lock_in = 0.0119` vs `0.910` (`No_IOR`) y `1.000` (`Flat_3xTextRelay`).
- **`H_C2` (Estela retardada $\Delta = 2$ + Costura temporal):** continuidad `0.962` vs `0.630` (`No_Delay_No_Seam`), ganancia causal de costura `S2Bind = +13.09 pp [+3.52, +22.27]`.
- **`H_C3` (AST predictivo):** exactitud de auto-predicción `48.4%` (`+48.4 pp` vs `No_AST`), mejora Brier `-0.1889` (`0.033` vs `0.222` `No_AST` y `0.282` `Flat_3xTextRelay`).
- **`H_C4` (Doble reflejo metacognitivo Capa 3):** escape de bucles obsesivos `+41.02 pp`, `F1_contradicción = 1.000`, reducción de dogmatismo sobre ecos `-86.91 pp` (`0.120` vs `0.989` `No_Layer3`).
- **`H_C5` (Plasticidad rápida acotada + `W_0` inmutable):** `+21.72 pp` sobre red estática y `W_0` SHA-256 idéntico en `16/16` semillas durante vigilia.
- **`H_C6` (5 barreras biológicas contra el "bucle de locura"):** `Unsafe_DirectCoreWrite` colapsa en locura (`0.734`, `RetA = 50%`, `W_0` roto `0/16`, violaciones Dale), mientras `Full_EchoAST3L` mantiene `RetA = 100%`, `madness = 0.211` (`Δ = -0.5233`), `0` violaciones Dale y `0` violaciones metabólicas.
- **`H_C7` (Sueño desconectado EWC + SWR + Conel):** `100.0%` rechazo de trazas tóxicas, `100.0%` retención dual `A+B`, `42.01%` poda microglial, `0` violaciones Dale.
- **`H_C8` (Determinismo y auditoría):** replay IEEE-754 bit-exacto en `0xB700`, `0` NaN/Inf, `8/8` tests Rust PASS.

### 3.2 Suite Cognitiva y Ablaciones Causales `ECHO-AST-3L-LIVE v3.2` (`6/6 PASS`)

| # | Experimento (`scripts/validate_live_mind_v3.py`) | Resultado | Evidencia clave |
|---:|---|---|---|
| 1 | **Continuidad bit-a-bit tras reinicio del proceso Rust** | ✅ PASS | `W_0`/`EWC`/`Fisher` SHA-256 64-hex idénticos, `max_prob_diff = 0.0`, `0` discrepancias en 10 ticks gemelos, checkpoint adulterado rechazado |
| 2 | **Aprendizaje fuera de corpus (24 hechos sintéticos inéditos)** | ✅ PASS | BPB `5.2623 → 0.5123` (`Δ = -4.7500`), PPL `38.38 → 1.43`, Bóveda `0 → 24/24`, Hopfield `100%`, olvido `canon_md = +0.0000` |
| 3 | **No olvido tras 100 conceptos nuevos + Doble Vía 64D** | ✅ PASS | Recarga disco `130/130` (`disk_sync = 100%`, `10/10` updates), `RetCore = 100.0%`, `RetLinW0 = 60.0%`, **`RetDual64D = 100.0%`**, `HopCls = 100.0%`, `canon_md_Δ = +0.0000` |
| 4 | **Generalización (15% held-out ciego 0% fuga + parafraseo)** | ✅ PASS | Held-out `4.9765 → 2.5343 BPB` (`Δ = -2.4422`), parafraseo Top-1/Top-3 `100%`, 4-clases sin fuga: `W_0 = 41.2%` → **`Dual64D = 43.8%`** (azar `25.0%`) |
| 5 | **Autonomía, conflictos, idioma (D.2) y *Discovery-First* (D.1)** | ✅ PASS | Recall conflictos `90%`, `0%` FP (`0/3` falsos positivos por formato), `100%` corrupciones bloqueadas, framing EN/ES/FR `True`, `24/24` inéditos + `4/4` verificaciones |
| 6 | **Ablación causal controlada (4 brazos)** | ✅ PASS | `Full_LiveV3` supera estrictamente a `No_Sleep`, `No_Vault` y `No_Interlocutor` en sus respectivos ejes causales |

### 3.3 Sesión Viva Real con `Qwen2.5-1.5B-Instruct` (`LIVE_LLM_HTTP`, v3.1 → v3.2)

- **Turnos HTTP reales v3.2:** `47/47` (`0` fallbacks, latencia mediana `17.1 s`), selección **`40` inéditos (`85.1%`) / `7` verificaciones espaciadas (`14.9%`)**.
- **Salto en descubrimiento y consolidación (v3.1 → v3.2):** tasa de promoción **`4.8% → 55.3%` (`11.5×`)**, nuevos conceptos consolidados en bóveda **`+1 → +26` (`964 → 990`)**, nuevos prototipos Hopfield **`+0 → +26` (`377 → 403`)**.
- **Alineación lingüística (D.2):** preguntas en inglés contestadas en español bajaron de **`4/42` (`9.5%`) → `0/36` (`0.0%`)**.
- **Estabilidad–plasticidad (D.3):** `RetCore = 100.0%`, `RetLinW0 = 43.3%` (límite lineal transparente en `4×16`), **`RetDual64D = 100.0%`**, `Hopfield recall = 100.0%`, `Hopfield class retention = 100.0%`, `0` violaciones Dale (`2,637,824` sinapsis).
- **Compresión held-out y cero olvido:** `HeldOut 15% = 1.3745 BPB` (`Δ = -0.0947`, mejor marca histórica), `canon_md_Δ = +0.0000` (snapshot inmutable `canonical_eval_md_frozen.bin`).
- **Intercepción real de alucinaciones:** durante verificación espaciada, `ECHO-AST-3L v3.2` bloqueó respuestas erróneas en vivo de `Qwen2.5-1.5B-Instruct` (`aa_265`: *June* vs *"August"*; `aa_193`: *Stack of coins appearance* vs *"cord entanglement"*; `aa_183` guías OMS malaria).

---

## 4. Comandos de Reproducción Exacta desde `main`

```bash
# 1. Pruebas y auditoría del núcleo congelado ECHO-AST-3L (8/8 tests + 8/8 AUDIT PASS)
(cd trilayer_consciousness && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release)
python3 scripts/trilayer_freeze_and_plot.py audit
python3 aura-engine/freeze_and_verify_v3.py audit

# 2. Pruebas y compilación release del puente persistente v3.2 (5/5 tests, 0 warnings)
(cd trilayer_live && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release && cargo build --release)

# 3. Suite cognitiva y ablaciones causales v3.2 (6/6 PASS)
python3 -u scripts/validate_live_mind_v3.py

# 4. Ejecutar la Red Viva en simulación offline (1 ciclo de prueba)
python3 -u scripts/live_mind_infinite_loop.py --max-sleeps 1 --wake-ticks-per-cycle 60 --tick-sleep 0.0

# 5. Ejecutar la Red Viva en modo infinito conectada a un LLM real OpenAI-compatible (Ollama / vLLM / llama-server)
python3 -u scripts/live_mind_infinite_loop.py \
  --max-sleeps 0 --wake-ticks-per-cycle 80 --buffer-bytes 65536 --tick-sleep 0.0 \
  --llm-api-base http://127.0.0.1:8088/v1 --llm-model qwen2.5-1.5b-instruct --llm-max-tokens 72

# 6. Consultar estado vivo o detener con consolidación final sin pérdida
python3 scripts/live_mind_infinite_loop.py --status
kill -TERM "$(cat data/live_mind/live_mind.pid)"
```

---

## 5. Alcance Científico Honesto y Limitaciones

1. **Cognición persistente funcional $\neq$ experiencia subjetiva (*qualia*):** esta arquitectura demuestra continuidad de estado bit-a-bit, autorregulación metabólica, inhibición metacognitiva, retención sin olvido catastrófico e intercepción de alucinaciones bajo pruebas reproducibles; no demuestra fenomenología subjetiva ni AGI.
2. **Límite lineal de `W_0` vs Doble Vía 64D:** `W_0` (`4×16 = 64` pesos) protege al `100%` la identidad núcleo bajo SWR 50/50 + EWC, pero satura linealmente cerca del `43–52%` al acumular `224+` hechos textuales de alta entropía; la retención del `100%` proviene explícitamente del desacoplamiento complementario con `HopfieldCorticalBank` 64D × 2,048, reportándose ambas cifras por separado.
3. **Inercia multilingüe en modelos pequeños (1.5B):** aunque el *framing* v3.2 eliminó el `100%` de las respuestas en español sobre preguntas en inglés (`0/36`), en modelos de `1.5B` un historial deslizante dominado por inglés puede inducir *Spanglish* al cambiar súbitamente a español o francés.
4. **Verificación epistémica:** un hecho nuevo generado por un LLM sin referencia previa en la bóveda se etiqueta siempre como `grounding_tier = "live_llm_unverified"`; el sistema separa estrictamente estabilidad estructural interna de veracidad factual externa.
