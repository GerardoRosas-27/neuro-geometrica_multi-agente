# Especificación Técnica — Arquitectura V9.1: Ego Falsable

> **Rama:** `feat/v9-dmn-ego-architecture` · **Commit base V9:** `16c156b`  
> **Documento fuente:** `V9_1_Ego_Falsable_Plan.md`  
> **Alcance epistemológico:** Modela **capacidades computacionales operacionales** (conciencia funcional / de acceso: autopredicción contrastable, detección de deriva, revisión validada en episodios retenidos, memoria versionada y adaptación). **No afirma ni demuestra consciencia fenoménica, *qualia* ni identidad personal subjetiva.**

---

## 1. Principios de Diseño Implementados

1. **Falsabilidad estricta:** toda predicción del Ego (`register_prediction`) queda sellada con versión (`version_step`, `sha256`) y distribución completa **antes** de ejecutar la acción y **sin** acceso a recompensa ni resultado.
2. **Separación evidencia / interpretación:** `claim_audit.py` etiqueta cada afirmación como `observed`, `inferred`, `hypothesis` o `llm_narrative`. Las narraciones LLM nunca se mezclan con episodios observados.
3. **Incertidumbre explícita y aplazamiento (`defer`):** `EgoRevisionGate` permite `accept`, `reject` y `defer` cuando la muestra de validación es insuficiente, la evidencia es débil o rige el enfriamiento (`cooldown`).
4. **Cambio sin amnesia:** `EgoRevisionGate` bloquea revisiones que degraden regímenes históricos no objetivo (`anchor_episodes`) por encima del umbral. `AutobiographicalMemory` guarda snapshots recuperables y conserva las contradicciones no resueltas (`unresolved_contradictions`).
5. **No premiar la repetición:** `metrics_v9_1.py` desacopla autopredicción (`action_accuracy`, `action_log_loss`, `policy_brier_score`, `mean_eps_self`) de calidad de decisión (`action_entropy_norm`, `action_frequencies`, `mean_reward`, `regret`, `calibration_brier`, `calibration_ece`).
6. **Evaluación independiente:** tanto `EgoRevisionGate` como `consolidate_idle_cycle_v9_1` separan `train` y `val` retenido; nunca se entrena sobre los episodios de validación.
7. **Atribución causal:** `v9_1_loop.py` implementa las 8 variantes de ablación de T7 con semillas emparejadas.

---

## 2. Módulos y Responsabilidades

| Módulo | Responsabilidad | Contrato clave |
| :--- | :--- | :--- |
| [`dmn_ego_v9/metrics_v9_1.py`](../../dmn_ego_v9/metrics_v9_1.py) | Métricas desacopladas, identidad euclidiana/L1 y estadística pareada exacta | `compute_decision_and_prediction_metrics`, `compute_identity_metrics`, `paired_stats_with_ci95`, `holm_bonferroni_adjust`, `compute_auroc` |
| [`dmn_ego_v9/ego_drift_monitor.py`](../../dmn_ego_v9/ego_drift_monitor.py) | Clasificador robusto (mediana + MAD + CUSUM) de deriva de auto-modelo y calibrador | Estados: `nominal`, `isolated_error`, `observation_noise`, `regime_shift`, `progressive_drift`, `persistent_model_failure`, `calibrator_degradation` |
| [`dmn_ego_v9/ego_falsification.py`](../../dmn_ego_v9/ego_falsification.py) | Registro pre-acción, contraste post-acción, síntesis de evidencia y propuestas de revisión | `register_prediction`, `observe_outcome`, `compute_falsification_evidence`, `detect_regime_shift`, `propose_model_revision`, `evaluate_revision` |
| [`dmn_ego_v9/ego_revision_gate.py`](../../dmn_ego_v9/ego_revision_gate.py) | Compuerta de 5 criterios para aprobar/rechazar/aplazar revisiones | `accept` / `reject` / `defer` con trazabilidad completa en `history` |
| [`dmn_ego_v9/autobiographical_memory.py`](../../dmn_ego_v9/autobiographical_memory.py) | Memoria episódica extendida y replay V9.1 con split `replay_train`/`replay_val` | `consolidate_idle_cycle_v9_1`, `save_model_snapshot`, `restore_model_version`, `unresolved_contradictions`, `evaluate_heldout_retention` |
| [`dmn_ego_v9/claim_audit.py`](../../dmn_ego_v9/claim_audit.py) | Etiquetado epistémico y auditoría automática de narraciones LLM | `build_tagged_ego_claims`, `audit_llm_narrative` |
| [`dmn_ego_v9/v9_1_loop.py`](../../dmn_ego_v9/v9_1_loop.py) | Orquestador controlado con las 8 variantes de ablación T7 | `FalsifiableEgoLoop`, `V9_1_VARIANTS` |
| [`dmn_ego_v9/live_bridge.py`](../../dmn_ego_v9/live_bridge.py) | Puente vivo no destructivo `LiveDmnEgoV91Bridge` | Checkpoints separados (`dmn_ego_v9_1_state.json`) y escritura directa de artefactos §8 |

---

## 3. Correcciones Metodológicas respecto a V9 (`16c156b`)

1. **Oráculo contextual anti-colapso en vivo (§3.2, sin cuotas artificiales):**  
   En V9, `evitar` se premió `1.0` ante cualquier `lexical_clash` benigno y `0.3` en turnos seguros, lo que provocó un colapso de `82.3%` en `evitar` (`H_act = 0.3473`). En V9.1 (`--enable-dmn-ego-v9-1`) se separa el **peligro epistémico severo real** (`is_refusal`, `polarity_clash` o `numeric_clash`) de la **novedad/paráfrasis léxica benigna** (`lexical_clash`), calculando la recompensa contrafactual de las 4 acciones `[r_nut, r_exp, r_evi, r_con]` post-acción para medir `regret` real: peligro severo `[0.0, 0.0, 1.0, 0.20]`, FOK/energía baja `[0.60, 0.40, 0.15, 1.0]`, novedad segura `[0.55, 1.0, 0.15, 0.25]`, familiar verificado `[1.0, 0.45, 0.15, 0.25]`.
2. **Evaluación estricta del replay en reposo (§3.3):**  
   `consolidate_idle_cycle_v9_1` divide `recent_buffer` en `70%` `replay_train` y `30%` `replay_val` (no visto en gradientes). Un replay se acepta **únicamente** si mejora `replay_val_err` y no degrada ningún régimen más de `max_other_regime_degradation`; jamás por bajar únicamente el recuento de contradicciones. Registra `contradiction_drop_error_rise` y conserva las contradicciones no resueltas.
3. **Aislamiento de calibrador degradado (T4):**  
   Cuando `EgoDriftMonitor` marca `calibrator_suspect=True`, tanto las actualizaciones online como las propuestas de revisión sustituyen la confianza externa sospechosa por la recompensa empírica observada / predictor interno `reward_weights`, congelando `conf_weights` y `calibration_bias_ema`.
4. **Identidad más allá del coseno (§3.4):**  
   Se reportan simultáneamente similitud coseno, distancia euclidiana normalizada `||v - v_ref||_2 / sqrt(d)`, retención euclidiana `1 - d_eucl`, distancia absoluta por rasgo, retención en anclas históricas y razón de cambio justificado (`sustained_drift / brief_drift`).
5. **Verbalizador endurecido (§3.5):**  
   El prompt LLM recibe etiquetas de rasgos en español (evitando traducciones erróneas como *avaricia* por `risk_aversion`), usa `max_tokens_override=360` y máximo 90 palabras, y cada salida se audita con `audit_llm_narrative`.

---

## 4. Artefactos Generados por Corrida de 10 Horas (§8)

Directorio aislado: `artifacts/dmn_ego_v9_1/live_10h/` (y estado vivo en `data/live_mind_v9_1_ego_falsable_10h/`, sin tocar `data/live_mind/`, `data/live_mind_mpo_v8_10h/` ni `data/live_mind_v9_dmn_ego_10h/`):

- `config.json`, `environment.json`, `initial_self_model.json`, `final_self_model.json`
- `turns.jsonl`, `predictions.jsonl`, `falsification_events.jsonl`, `revision_history.jsonl`, `sleep_cycles.jsonl`
- `hourly_snapshots.json` (hitos en horas `0, 1, 2, 4, 6, 8, 10`)
- `metrics_global.json`, `metrics_by_window.json`, `ablation_summary.json`
- `runtime_log.txt`, `sha256_manifest.txt`
