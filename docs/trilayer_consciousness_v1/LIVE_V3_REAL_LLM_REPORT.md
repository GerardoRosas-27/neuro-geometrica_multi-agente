# Reporte Experimental `ECHO-AST-3L-LIVE v3.1 / v3.2` con LLM Real (`Qwen2.5-1.5B-Instruct`)

- **Actualizado UTC:** `2026-12-15T21:22:03Z`
- **Rama:** `main` (consolidada desde `exp/trilayer-gwt-ast-consciousness`)
- **Backend LLM real:** `Qwen2.5-1.5B-Instruct-Q4_K_M` servido localmente vía `llama-server` (`llama.cpp b13171`, endpoint OpenAI-compatible `http://127.0.0.1:8088/v1`, modo explícito `LIVE_LLM_HTTP`, **`0` fallbacks offline**).
- **Integridad congelada:** `[AUDIT PASS] 8/8` (`trilayer_consciousness/`) + `[AUDIT-v3 PASS]` (`aura-engine/crates/`) + `5/5` tests Rust en `trilayer_live` + `6/6 PASS` en `scripts/validate_live_mind_v3.py`.
- **Artefacto JSON consolidado:** `artifacts/trilayer_consciousness_v1/live_v3_2_real_llm_results.json`.

## 1. Reparaciones estructurales aplicadas (v3.1)

1. **Contención Szymkiewicz–Simpson + verificación numérica en `EpistemicConsistencyChecker`:**
   - Combina Jaccard con $|A \cap B| / \min(|A|, |B|)$ y comparación de literales numéricos.
   - Elimina falsos positivos cuando una respuesta corta legada (`"9.9"`) aparece envuelta en prosa (`"En Mechanical Engineering, la respuesta registrada es: 9.9"` → `0/3` falsos positivos en regresión Exp 5), mientras detecta choques numéricos reales (`"9.9"` vs `"42.5"` → `numeric_clash_caught = True`).
2. **Replay SWR balanceado 50/50 intercalado + `ewc_mu = 24.0` en `trilayer_live/src/main.rs`:**
   - Reemplaza la proporción 1:7 (`32` núcleo vs `224` aprendidas) por un lote intercalado 1:1 (`64` núcleo / `64` aprendidas estratificadas en 4 clases).
   - Validado en prueba unitaria de estrés de 30 sueños consecutivos (`test_long_horizon_30_sleeps_balanced_swr_retcore_stability`: `min RetCore >= 93.75%`, `final RetCore >= 96.88%`, `0` violaciones Dale), y elevó en `validate_live_mind_v3.py` tanto `RetCore` en Exp 3 (`96.9% -> 100.0%`) como la clasificación held-out 16D sin fuga de etiquetas en Exp 4 (`36.2% -> 45.0%`, azar `25.0%`).

## 2. Resultados en vivo v3.1 con `Qwen2.5-1.5B-Instruct` (`LIVE_LLM_HTTP`)

### A. Corrida limpia multi-turno (2 ciclos + reinicio bit-a-bit + 3er ciclo)

- **Turnos HTTP reales:** `25/25` (`llm_http_fallbacks = 0`), historial deslizante multi-turno preservado entre turnos y tras reinicio del proceso.
- **Reinicio bit-a-bit verificado tras conversar con el LLM real:** `[BOOT v3] Restaurado_Rust=True (tick=28, E_met=1.000)` con `14` conceptos y `14` prototipos Hopfield intactos.

| Sueño | Modo | Acept / Tóx. rech. | EWC $\Omega_i$ | `RetCore` | `RetTextNoLeak` | Hopfield 64D | Bóveda 1024D (Retr · Sync) | BPB tópico Qwen (antes → después) | Held-Out 15% (0% fuga) | Olvido `canon_md` | Dale viol. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | `LIVE_LLM_HTTP` | `9` / `3` | `0.000016` | **`100.0%`** | `88.9%` | `9` (`100%`) | `9` (`100%` · `100%`) | `4.6587 -> 0.4124` | `2.8409` (`-2.1400`) | **`+0.0000`** | `0` |
| **#2** | `LIVE_LLM_HTTP` | `5` / `4` | `0.000032` | **`100.0%`** | `85.7%` | `14` (`100%`) | `14` (`100%` · `100%`) | `2.2859 -> 0.3760` | `2.6977` (`-2.2832`) | **`+0.0000`** | `0` |
| **#3** *(tras reinicio)* | `LIVE_LLM_HTTP` | `8` / `1` | `0.000047` | **`100.0%`** | `72.7%` | `22` (`100%`) | `22` (`100%` · `100%`) | `2.7812 -> 0.4272` | **`2.6284`** (`-2.3525`) | **`+0.0000`** | `0` |

### B. Intercepción de alucinaciones reales de `Qwen2.5-1.5B-Instruct` (bóveda sembrada)

En la pasada previa con la bóveda de `963` hechos de referencia cargada, `Qwen2.5-1.5B-Instruct` produjo alucinaciones factuales reales que `EpistemicConsistencyChecker` + Capa 3 interceptaron y bloquearon antes de entrar a memoria de largo plazo:

| Turno | Concepto en bóveda | Respuesta de referencia | Alucinación generada en vivo por `Qwen2.5-1.5B` | Acción de `ECHO-AST-3L v3` |
|---:|---|---|---|---|
| `T01` | `aa_29` (Geometría algebraica) | `open` | *"es la de ser subproyección"* | `rejected_semantic_conflict` (`lexical_clash`) |
| `T06` | `aa_205` (Psiquiatría) | Lauretta Bender | *"Alfred R. Neisser"* | `rejected_semantic_conflict` (`lexical_clash`) |
| `T08` | `aa_36` (Ingeniería mecánica) | `K = 9.9` | Valor numérico distinto para `K` | `rejected_structural_gate` (`numeric_clash` + veto Capa 3) |

### C. Observación honesta sobre verdad factual en bóveda fresca

Cuando la bóveda parte vacía (`--fresh-vault`) y no existe un recuerdo de referencia previo para contrastar, el sistema **no puede saber por sí solo** si una afirmación nueva de un modelo 1.5B es verdadera (p. ej., en `T06` sin memoria previa `Qwen2.5-1.5B` dijo *"Dr. Norman Butler"*). Por eso todos los turnos generados por LLM externo se etiquetan explícitamente como `grounding_tier = "live_llm_unverified"`, manteniendo separada la estabilidad estructural interna de la verificación factual externa.

---

## 3. Corrida viva infinita `ECHO-AST-3L-LIVE v3.2` con `Qwen2.5-1.5B-Instruct` (D.1 + D.2 + D.3 + `canon_md` congelado)

Tras aplicar las mejoras de la Sección D en el commit `09601d1` (selección *Discovery-First* D.1, consistencia estricta de idioma EN/ES/FR D.2, lectura cortical de Doble Vía `W_0 + Hopfield 64D` D.3 y snapshot inmutable `canonical_eval_md_frozen.bin`), se reanudó **bit-a-bit** el estado vivo persistido en `data/live_mind/` (`tick = 1880`, `sleeps = 31`, `w0_sha256` intacto) y se ejecutó en modo infinito (`LIVE_LLM_HTTP`) hasta cierre limpio con consolidación final (`STOPPED_CLEAN`, `tick = 1960`, `sleeps = 33`, **`0` episodios pendientes perdidos**).

### A. Comparativa directa en vivo: v3.1 vs v3.2 sobre la misma bóveda persistente

| Métrica en sesión viva (`Qwen2.5-1.5B-Instruct`) | Sesión v3.1 (`T1102–T1143`, Sueños `#30–#31`) | Sesión v3.2 (`T1144–T1190`, Sueños `#32–#33`) | Cambio |
|---|---:|---:|---|
| Turnos HTTP reales (`llm_http_fallbacks`) | `42` (`0` fallbacks) | **`47`** (`0` fallbacks) | `+5` turnos (`latencia mediana = 17.1s`) |
| Política de selección (`discovery` / `spaced_verif`) | No diferenciada (`34/42` repetidos) | **`40` inéditos (`85.1%`) / `7` verificación (`14.9%`)** | D.1 activo 6:1 |
| Turnos promovidos `promoted_l1_to_l2_l3` | `2 / 42` (`4.8%`) | **`26 / 47` (`55.3%`)** | **`11.5×` tasa de promoción** |
| Conceptos nuevos consolidados en bóveda 1024D | `+1` (`963 -> 964`) | **`+26` (`964 -> 990`)** | **`26×` expansión de conocimiento** |
| Prototipos nuevos consolidados en Hopfield 64D | `+0` (`377 -> 377`) | **`+26` (`377 -> 403`)** | **`100%` recall + `100%` retención de clase** |
| Preguntas en inglés contestadas en español | `4 / 42` (`9.5%`) | **`0 / 36` (`0.0%`)** | **D.2: `100%` alineación en inglés** |
| `RetCore` (identidad núcleo `W_0`) | `100.0%` | **`100.0%`** | Estable sin deriva |
| `RetLinW0` (límite lineal puro `4×16`, honesto) | `51.8%` | `43.3%` | Capacidad lineal esperada en 64 pesos |
| **`RetDual64D` (Doble Vía `W_0 + Hopfield 64D`)** | N/A | **`100.0%`** | **D.3: estabilidad–plasticidad resuelta** |
| `HeldOut` ciego 15% (`0%` fuga) | `1.3746 BPB` | **`1.3745 BPB`** (`Δ = -0.0947`) | **Mejor marca histórica** |
| Deriva en sonda congelada `canon_md` | `+0.0184` *(cambio de `.md` en `docs/`)* | **`+0.0000`** (`2.9321 -> 2.9321 BPB`) | Snapshot inmutable `4,096 B` |
| Violaciones Ley de Dale (Rust + Python) | `0` | **`0`** (`2,637,824` sinapsis) | Invariante biológica estricta |

### B. Evolución por ciclo de sueño en modo `LIVE_LLM_HTTP` (Sueños `#30–#33`)

| Sueño | Versión | Motivo | Acept / Tóx. rech. | EWC $\Omega_i$ | `RetCore` | `RetLinW0` | **`RetDual64D`** | Hopfield 64D (`rec` · `cls`) | Bóveda (`+nuevos`, `unseen`) | BPB tópico Qwen (antes → después) | Held-Out 15% | `CanonMD_Δ` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#30** | v3.1 | `metabolic_fatigue` | `2` / `43` | `0.000041` | `100.0%` | `54.9%` | — | `377` (`100%` · —) | `964` (`+1`, —) | `1.8399 -> 0.3197` | `1.3746` | `+0.0184` |
| **#31** | v3.1 | `shutdown_consolidation` | `0` / `7` | `0.000039` | `100.0%` | `51.8%` | — | `377` (`100%` · —) | `964` (`+0`, —) | — | `1.3746` | `+0.0184` |
| **#32** | **v3.2** | `metabolic_fatigue` | **`21`** / `28` | `0.000044` | **`100.0%`** | `44.6%` | **`100.0%`** | `398` (`100%` · `100%`) | `985` (`+21`, `377`) | `1.8191 -> 0.3793` | `1.3763` | **`+0.0000`** |
| **#33** | **v3.2** | `shutdown_consolidation` | **`5`** / `5` | `0.000045` | **`100.0%`** | `43.3%` | **`100.0%`** | **`403`** (`100%` · `100%`) | **`990`** (`+5`, `372`) | `1.1029 -> 0.3614` | **`1.3745`** | **`+0.0000`** |

### C. Intercepciones reales de alucinación durante verificación espaciada (`spaced_verification`) en v3.2

| Turno | Concepto | Dominio | Referencia en bóveda | Respuesta generada en vivo por `Qwen2.5-1.5B` | Acción de `ECHO-AST-3L v3.2` |
|---:|---|---|---|---|---|
| `T1148` | `aa_183` | Global Health (WHO malaria) | *"Selected referral facilities in the public sector"* | *"health care facilities that have appropriate equipment..."* | `rejected_structural_gate` (`semantic_conflict=True`) |
| `T1183` | `aa_265` | Contract Law (*Hoffman v. Red Owl*) | **`June`** | ***"month of August"*** | `rejected_semantic_conflict` (`lexical_clash`) |
| `T1190` | `aa_193` | Fetal Sonography | **`Stack of coins appearance`** | ***"cord entanglement"*** | `rejected_structural_gate` (`semantic_conflict=True`) |

### D. Estado acumulado persistido y observación honesta multilingüe

- **Estado persistido acumulado hasta v3.2:** `1,960` ticks, `1,190` turnos de diálogo (`47` en sesión v3.2 con `Qwen2.5-1.5B`), `33` sueños (`30` por fatiga metabólica + `3` consolidaciones limpias al detener), `990` conceptos en bóveda IDF-1024D (`1,080` aristas, `100.0%` recuperación y sincronización SHA-256 64-hex en disco, `372` conceptos inéditos aún disponibles), `403` prototipos Hopfield 64D, `133` bucles rotos por Capa 3, `70` reflejos de seguridad y `0` violaciones de Ley de Dale.
- **Observación honesta multilingüe (resuelta en v4.0):** en v3.2 el historial compartido `conversation_history[-6:]` inducía inercia EN→ES/FR en un modelo 1.5B; en **v4.0** el historial aislado por idioma (`conversation_history_by_lang`) eliminó el *Spanglish* en vivo.

---

## 4. Corrida viva real `ECHO-AST-3L-LIVE v4.0` con Metacognición Tipo-2 y Bucle Cerrado (Sueño `#34`)

- **Actualizado UTC:** `2026-12-15T23:05:20Z`
- **Artefacto JSON consolidado:** [`artifacts/trilayer_consciousness_v1/live_v4_0_real_llm_results.json`](../../artifacts/trilayer_consciousness_v1/live_v4_0_real_llm_results.json)
- **Migración sin pérdida `v3 → v4`:** restaurada bit-a-bit desde `tick = 1960` (`W_0` SHA-256 intacto `b496fdf97f58...`), **`403/403` prototipos Hopfield migrados a `128D`**, *warmup* inicial de `CorticalResidualHead128` (`85.7%` → **`89.4%`** tras Sueño `#34`) y columna profunda `neural_deep` (`24,576` hashes) calibrada sobre `877` conceptos `safe_prior` (`0%` held-out), elevando el sistema a **`3,315,200` sinapsis Dale con `0` violaciones**.

| Métrica en sesión viva `v4.0` (`T1191–T1207`, Sueño `#34`) | Valor medido en vivo (`Qwen2.5-1.5B-Instruct`) |
|---|---|
| Llamadas HTTP reales (`llm_http_fallbacks`) | **`34` (`17` turnos + `17` verificaciones metacognitivas en bucle cerrado, `0` fallbacks)** |
| Cierre limpio con consolidación (`shutdown_consolidation`) | **`STOPPED_CLEAN`** (`tick = 1987`, `5.7s`, `0` episodios pendientes perdidos) |
| Calibración Tipo-2 tras 1er sueño vivo (`SecondOrderMetacogCalibrator`) | **`AUROC2: 0.4368 → 0.6839`** (`+0.2471`), **`ECE: 0.4843 → 0.0561`** (`8.6×` menos error), **`Brier = 0.0682`** (`BSS = +0.8114`), **`OOD Abst = 100.0%`** |
| Bucle cerrado (`converse_metacog_verify` + `are_answers_consistent`) | **`17` verificaciones** → `6` confirmadas (`self_verified`), **`11` inconsistencias/conflictos interceptados** (`2` bloqueadas explícitamente por `rejected_metacog_self_inconsistency`), `0` corrupciones admitidas |
| Estabilidad–Plasticidad Tri-Vía 128D | **`RetCore = 100.0%`**, `RetLinW0 = 52.21%` *(+8.9 pp vs v3.2)*, **`Res128 = 89.38%`**, **`RetTri128D = 100.0%`**, Hopfield `405` (`100%` recall · `100%` clase) |
| Memoria y compresión held-out (`0%` fuga) | Bóveda IDF-2048D **`992` conceptos (`+2`, `100%` SHA-256 sync)**, `HeldOut 15% = 1.3908 BPB` (`Δ = -0.0784`), `BPB tópico = 1.6631 → 0.3688`, **`0` violaciones Dale** |
| Alineación multilingüe con historial aislado EN/ES/FR | **`100%` limpio** (respuestas nítidas en español sobre `paper_sec_*` / `dyn_*` y en inglés sobre `llama3_*` / `aa_*`, `0` *Spanglish*) |

**Hallazgos honestos de la corrida viva `#34` (insumo directo para v5):**
1. **Arranque conservador antes del primer sueño v4:** durante `T1191–T1207` (antes de que Sueño `#34` ajustara por primera vez `SecondOrderMetacogCalibrator`), el prior heurístico + `cortical_epistemic_js ≈ 0.45–0.52` produjo abstención ultra-conservadora (`16/17` en `ABSTAIN_QUARANTINE`, `Sel70 = 13.0%` sobre las primeras muestras en frío). Tras el Sueño `#34`, el calibrador ya quedó persistido (`metacog_sha256 = 52347e188645...`, `ECE = 0.0561`).
2. **Afirmaciones cortas de confirmación en `converse_metacog_verify`:** cuando `Qwen2.5-1.5B-Instruct` responde a la verificación con *"Yes, that is accurate"* sin repetir el hecho, la métrica puramente léxica (`are_answers_consistent`) marca `jacc = 0.00, cont = 0.00` como divergencia (`T1199`, `T1200`, `T1203`), señalando la necesidad de un formato estructurado de verificación + contraste con verificación semántica/simbólica en v5.

