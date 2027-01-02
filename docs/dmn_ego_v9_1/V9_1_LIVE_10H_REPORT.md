# Reporte Longitudinal en Vivo — `V9.1 Ego Falsable` (`COMPLETA`)

> **Commit:** `0054525` · **Rama:** `feat/v9-dmn-ego-architecture`  
> **Duración activa real:** **`10.004 h`** (`36015.5 s` / objetivo `36000 s`) · **Turnos:** `1384` · **Predicciones selladas:** `1384` · **Sueños:** `39`  
> **Backend:** `qwen2.5-1.5b-instruct-q4_k_m.gguf` · `fallbacks = 0` · **Reinicios:** `[]`  
> **Veredicto (§9):** **`Mixto`**  
> **Alcance epistemológico:** Capacidades computacionales operacionales (conciencia funcional/de acceso). **No demuestra ni afirma consciencia fenoménica (*qualia*).**

![Evolución en vivo V9.1](figures/fig18_v9_1_live_10h.svg)

---

## 1. Entorno, Integridad y Reinicios

- **Python:** `3.12.16` · **Rust:** `rustc 1.100.0 (0ef1bc386 2026-11-09)` · **OS:** `Linux-6.18.57-x86_64-with-glibc2.39`
- **Invariantes físicos MPO:** `max|Tr(ρ)-1| = 1.11e-15`, `POVM = 3.14e-16`, `χ_max = 8/8`, `Dale viol. = 0`
- **Fallos / reinicios / intervenciones:** `[]` (ninguna modificación de configuración en vuelo).
- **Manifiesto SHA-256:** `artifacts/dmn_ego_v9_1/live_10h/sha256_manifest.txt`.

---

## 2. Comparación Directa: V9 (`16c156b`) vs V9.1 (`Ego Falsable`)

| Métrica | V9 (`10.00 h`) | V9.1 (`10.00 h`) | Lectura |
| :--- | :---: | :---: | :--- |
| Recompensa media | `0.9563` | **`0.60202`** | Calidad de decisión |
| Entropía de acciones (`H_act`) | `0.3473` | **`0.49597`** | Diversidad (anti-colapso) |
| Tasa de `evitar` | `82.3%` | **`27.53%`** | Concentración conservadora |
| `eps_self` medio ↓ | `0.1121` | **`0.16503`** | Error de autopredicción |
| Exactitud de autopredicción ↑ | `0.8758` | **`0.78613`** | Acierto de acción |
| Coherencia autobiográfica | `0.9992` | **`0.99943`** | Estabilidad de rasgos |
| `AUROC2_meta` / `ECE_meta` / `Brier_meta` | `0.968` / `0.0268` / `0.0279` | `0.9677` / `0.0418` / `0.0424` | Metacognición `ECHO-AST-3L` |

---

## 3. Métricas por Cuartil Temporal (`Q1 → Q4`)

| Cuartil | Turnos | Recomp. | Regret ↓ | `H_act` ↑ | Exact. ↑ | `LogLoss` ↓ | `eps_self` ↓ | `Brier` ↓ | `ECE` ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1` | `346` | `0.5805` | `0.4195` | `0.656` | `74.0%` | `0.673` | `0.1874` | `0.1966` | `0.1578` |
| `Q2` | `346` | `0.6016` | `0.3984` | `0.388` | `82.9%` | `0.489` | `0.1514` | `0.2233` | `0.2291` |
| `Q3` | `346` | `0.6069` | `0.3931` | `0.434` | `79.2%` | `0.504` | `0.1587` | `0.2174` | `0.2085` |
| `Q4` | `346` | `0.6191` | `0.3809` | `0.413` | `78.3%` | `0.523` | `0.1626` | `0.2034` | `0.1720` |

---

## 4. Falsación, Deriva, Gate de Revisión y Replay Retenido

- **Predicciones refutadas:** `248/1384` (`17.9%`)
- **Estados de deriva:** `{'nominal': 419, 'isolated_error': 48, 'calibrator_degradation': 524, 'progressive_drift': 9, 'regime_shift': 248, 'persistent_model_failure': 118, 'observation_noise': 18}`
- **Revision Gate (`accept` / `reject` / `defer`):** **`42` / `262` / `561`**
- **Replay V9.1 (split 70/30):** aceptados `17/39`, `Δval_err = -0.01210`, `Δtrain_err = +0.00054`, casos `contradiction_drop_error_rise = 0`, contradicciones no resueltas al cierre = **`128`**.
- **Identidad inicial → final:** coseno `0.987`, distancia euclidiana normalizada `0.19319`, retención euclidiana `0.80681`, Δ medio por rasgo `0.16094`.
- **Distribución de acciones global:** `{'nutrientes': 5, 'explorar': 22, 'evitar': 381, 'conservar': 976}` (`{'nutrientes': 0.00361, 'explorar': 0.0159, 'evitar': 0.27529, 'conservar': 0.7052}`).

---

## 5. Auditoría de Autodescripciones del Ego (`claim_audit`)

- Narraciones auditadas: **`39`** · `audit_passed`: **`32`** · con deslizamientos léxicos: **`3`** · truncadas: **`5`** · media `grounding_numeric_hits`: **`12.00`**.
- **Último perfil estructural (`observed`/`inferred`):**
> Al consolidar el sueño #76 (turno DMN 1384, V9.1 Ego Falsable), mi perfil funcional presenta aversión al riesgo=0.65, impulso exploratorio=0.61, autoconsistencia=0.76, sesgo de conservación=0.86. En ventana reciente registro eps_self=0.146, exactitud=80.8%, deriva=regime_shift (score=0.94), revisiones gate A/R/D=42/262/561, contradicciones no resueltas=128, replay aceptado=True (val_err 0.198->0.193), entropía de acción=0.496, distancia euclidiana de identidad=0.193, retención coseno=0.987. Alcance estrictamente funcional/de acceso; no implica experiencia subjetiva ni qualia.
- **Última verbalización `Qwen2.5-1.5B` (`llm_narrative`, no es evidencia):**
> Mi estado funcional actual es de 0.763 en confianza metacognitiva y 0.8003 en sesgo de conservación. Mis autopredicciones tienen una validez de 0.808 y una deriva de régimen de 0.942. Hay 128 incertidumbres abiertas que siguen sin resolverse.

---

## 6. Ablaciones Controladas T7 (`ablation_summary.json`)

| Variante | Recomp. | Regret ↓ | `H_act` | `eps_self` ↓ | `LogLoss` ↓ | `Brier` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v9_1_full` | `0.7330` | `0.2270` | `0.985` | `0.0816` | `0.214` | `0.0431` |
| `v9_1_no_falsification` | `0.7331` | `0.2269` | `0.985` | `0.0799` | `0.214` | `0.0350` |
| `v9_1_no_revision_gate` | `0.7315` | `0.2285` | `0.986` | `0.0797` | `0.205` | `0.0423` |
| `v9_1_no_autobiographical_memory` | `0.7333` | `0.2267` | `0.984` | `0.0842` | `0.224` | `0.0428` |
| `v9_1_no_social_friction` | `0.7341` | `0.2259` | `0.984` | `0.0796` | `0.202` | `0.0424` |
| `v9_1_no_sleep_replay` | `0.7326` | `0.2274` | `0.985` | `0.0858` | `0.222` | `0.0403` |
| `v9_original` | `0.7275` | `0.2325` | `0.982` | `0.0998` | `0.254` | `0.0345` |
| `non_adaptive_reference` | `0.7240` | `0.2360` | `0.999` | `0.3464` | `1.386` | `0.1270` |

---

## 7. Artefactos Completos

`artifacts/dmn_ego_v9_1/live_10h/`: `config.json`, `environment.json`, `initial_self_model.json`, `final_self_model.json`, `turns.jsonl`, `predictions.jsonl`, `falsification_events.jsonl`, `revision_history.jsonl`, `sleep_cycles.jsonl`, `hourly_snapshots.json`, `metrics_global.json`, `metrics_by_window.json`, `ablation_summary.json`, `runtime_log.txt`, `sha256_manifest.txt`.
