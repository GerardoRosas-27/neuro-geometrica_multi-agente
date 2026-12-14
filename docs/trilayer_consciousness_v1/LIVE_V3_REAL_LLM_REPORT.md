# Reporte Experimental `ECHO-AST-3L-LIVE v3.1` con LLM Real (`Qwen2.5-1.5B-Instruct`)

- **Fecha UTC:** `2026-12-14T01:16:38Z`
- **Rama:** `exp/trilayer-gwt-ast-consciousness`
- **Backend LLM real:** `Qwen2.5-1.5B-Instruct-Q4_K_M` servido localmente vía `llama-server` (`llama.cpp b13171`, endpoint OpenAI-compatible `http://127.0.0.1:8088/v1`, modo explícito `LIVE_LLM_HTTP`, **`0` fallbacks offline**).
- **Integridad congelada:** `[AUDIT PASS] 8/8` (`trilayer_consciousness/`) + `[AUDIT-v3 PASS]` (`aura-engine/crates/`) + `4/4` tests Rust en `trilayer_live` + `6/6 PASS` en `scripts/validate_live_mind_v3.py`.

## 1. Reparaciones estructurales aplicadas (v3.1)

1. **Contención Szymkiewicz–Simpson + verificación numérica en `EpistemicConsistencyChecker`:**
   - Combina Jaccard con $|A \cap B| / \min(|A|, |B|)$ y comparación de literales numéricos.
   - Elimina falsos positivos cuando una respuesta corta legada (`"9.9"`) aparece envuelta en prosa (`"En Mechanical Engineering, la respuesta registrada es: 9.9"` → `0/3` falsos positivos en regresión Exp 5), mientras detecta choques numéricos reales (`"9.9"` vs `"42.5"` → `numeric_clash_caught = True`).
2. **Replay SWR balanceado 50/50 intercalado + `ewc_mu = 24.0` en `trilayer_live/src/main.rs`:**
   - Reemplaza la proporción 1:7 (`32` núcleo vs `224` aprendidas) por un lote intercalado 1:1 (`64` núcleo / `64` aprendidas estratificadas en 4 clases).
   - Validado en prueba unitaria de estrés de 30 sueños consecutivos (`test_long_horizon_30_sleeps_balanced_swr_retcore_stability`: `min RetCore >= 93.75%`, `final RetCore >= 96.88%`, `0` violaciones Dale), y elevó en `validate_live_mind_v3.py` tanto `RetCore` en Exp 3 (`96.9% -> 100.0%`) como la clasificación held-out 16D sin fuga de etiquetas en Exp 4 (`36.2% -> 45.0%`, azar `25.0%`).

## 2. Resultados en vivo con `Qwen2.5-1.5B-Instruct` (`LIVE_LLM_HTTP`)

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
