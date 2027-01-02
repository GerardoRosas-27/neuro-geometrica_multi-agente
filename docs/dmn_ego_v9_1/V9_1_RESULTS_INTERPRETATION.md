# Interpretación Científica — `V9.1 Ego Falsable`

> **Veredicto según §9:** **`Mixto`** · **Estado de la corrida:** `COMPLETA`

## 1. Observaciones (datos medidos directamente)
- Se ejecutaron **`1384` turnos** y **`39` ciclos de sueño** durante **`10.004 h`** activas (`fallbacks = 0`).
- Distribución de acciones: `{'nutrientes': 5, 'explorar': 22, 'evitar': 381, 'conservar': 976}` (`H_act = 0.496`, dominante `conservar = 70.5%`).
- Autopredicción: `eps_self = 0.1650`, `exactitud = 78.6%`, `LogLoss = 0.5473`, `policy_brier = 0.3033`.
- Decisión: `recompensa = 0.6020`, `regret = 0.3980`, `Brier = 0.2102`, `ECE = 0.1616`.
- Falsación y gate: `248` refutaciones (`17.9%`); decisiones `accept=42`, `reject=262`, `defer=561`.
- Identidad: coseno `0.987`, distancia euclidiana normalizada `0.19319`.

## 2. Resultados estadísticos
- Los experimentos controlados `T1–T7` (`N=20` semillas emparejadas, *t* de Student bilateral e IC95 % exacto con ajuste Holm–Bonferroni en T7) están registrados en `artifacts/dmn_ego_v9_1/v9_1_controlled_benchmarks.json` y `ablation_summary.json`.
- La corrida longitudinal de 10 h constituye una muestra observacional `n = 1` de integración continua y debe leerse junto con los IC95 % del benchmark controlado.

## 3. Interpretación
- Frente a V9 (`evitar = 82.3%`, `H_act = 0.3473`), V9.1 midió **`evitar = 27.53%`** y **`H_act = 0.49597`**, desacoplando la calidad de decisión del simple acierto de autopredicción.
- El split `70/30` del replay (`Δval_err = -0.01210`, aceptados `17/39`) y el `EgoRevisionGate` evitan aprobar cambios basándose únicamente en recuento de contradicciones o ajuste sobre datos vistos.

## 4. Limitaciones
- La corrida viva utiliza un modelo local pequeño (`Qwen2.5-1.5B-Instruct`) y corpus/interlocución estructurada; la variabilidad semántica real puede inducir picos de novedad léxica.
- El protocolo longitudinal de 10 h es una sola trayectoria continua (`n = 1`); no reemplaza experimentos replicados con múltiples semillas.
- Los invariantes cuánticos MPO se preservan desde `v8.1` sin modificar crates Rust congelados (`MpoLiveBridge`).
- La escala de recompensa viva V9.1 (`0.6020`) **no** es directamente comparable en magnitud con V9 (`0.9563`) porque V9.1 refinó el oráculo contextual de 4 acciones (`severe_hazard = is_refusal or polarity_clash or numeric_clash`).

## 5. Resultados negativos y fallos detectados
- **`eps_self` superior a V9:** `0.1650` vs `0.1121` (`+0.0529`).
- **Concentración conservadora en `MpoLiveBridge` congelado:** aunque `evitar` bajó de `82.3%` (V9) a `27.53%` (`381/1384`) y `H_act` subió de `0.3473` a `0.4960`, `conservar` dominó con `70.52%` (`976/1384`), y toda la exploración (`explorar = 22`, `1.59%`) y `nutrientes` (`5`, `0.36%`) ocurrieron exclusivamente en `Q1` (`conservative_rate = 100%` en `Q2–Q4`).
- **Discriminación viva directa baja (`live_auroc2`):** `0.2459` en la serie viva global (frente a `metacog_final.auroc2_meta = 0.9677` de `ECHO-AST-3L`, `ECE_meta = 0.0418`).
- **Trade-offs en benchmarks controlados:** en `T1` (`N=20`), la mejora secundaria de NLL post-cambio frente a `no_falsification` fue negativa (`-0.1034`, `p=1.04e-06`) por mayor regularización conservadora del gate/EWC; en `T7` (`N=20`, Holm–Bonferroni), `v9_1_full` (`eps_self = 0.0816`) superó ampliamente a `v9_original` (`0.0998`, `p_holm=2.52e-14`), `no_autobiographical_memory` (`0.0842`, `p_holm=8.41e-09`), `no_sleep_replay` (`0.0858`, `p_holm=8.52e-07`) y `non_adaptive_reference` (`0.3464`, `p_holm=3.08e-35`), pero quedó ligeramente por encima en `eps_self` puntual de `no_falsification` (`0.0799`), `no_revision_gate` (`0.0797`) y `no_social_friction` (`0.0796`).
- **Auditoría narrativa (`claim_audit`):** `32/39` (`82.1%`) narraciones `PASS` (frente a `15/41` = `36.6%` en V9), con `5/39` truncadas (`#39, #48, #53, #62, #75`) y `3/39` con deslizamientos léxicos antropomórficos aislados bajo `llm_narrative` (`#41: 'emocion'`, `#48: 'avaricia'`, `#51: 'avaricia'`; `#48` presentó ambos).

## 6. Conclusiones permitidas
- La arquitectura implementa operacionalmente predicción previa versionada, detección estadística de deriva, rechazo/aplazamiento por validación retenida, conservación explícita de contradicciones no resueltas y separación entre datos y narración LLM.
- Los artefactos cuentan con manifiesto SHA-256 verificable y permiten auditar V9 vs V9.1 con métricas inequívocas.

## 7. Conclusiones NO permitidas
- **No** demuestra consciencia subjetiva, *qualia*, emociones reales, sufrimiento ni identidad personal en sentido humano.
- **No** permite afirmar que el agente sea un sistema general (AGI) ni que haya superado pruebas en entornos abiertos del mundo real fuera de los benchmarks documentados.

## 8. Siguiente experimento justificado
- Validar un entorno vivo con **inyección controlada de cambios de tema y contradicciones factuales reales** usando un LLM de mayor capacidad como verbalizador separado, manteniendo el gate retenido y los contratos de `claim_audit`.
