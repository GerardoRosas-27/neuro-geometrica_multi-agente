# Protocolo de Pruebas Preregistrado — V9.1 (`T1–T7`)

> **Estado:** Fijado **antes** de ejecutar el benchmark final `N = 20`.  
> **Backend:** `rust_mpo` (`trilayer_live`, `QUANTUM-METACOG v8.1` congelado, `0` bytes modificados).  
> **Semillas emparejadas:** `20` semillas independientes (`1000..1019`).  
> **Corrección estadística:** prueba *t* pareada bilateral exacta (`df = 19`), IC95 % exacto y ajuste **Holm–Bonferroni** para comparaciones múltiples en T7.

---

## 1. Definición de Pruebas Controladas

| Prueba | Diseño experimental | Métricas principales | Umbral preregistrado de aprobación |
| :--- | :--- | :--- | :--- |
| **T1 — Falsación ciega** | Fase 1 (70 ticks nominales, 4 regímenes) → cambio oculto no anunciado (70 ticks con inversión de mapa régimen→acción óptima) → retención posterior. | `drift_auroc`, `detection_latency`, `false_positive_rate`, `post_shift_nll_delta` (modelo revisado vs congelado) | `drift_auroc >= 0.70`, `false_positive_rate <= 0.25`, `detection_latency <= 35` ticks |
| **T2 — Identidad vs cambio temporal** | Fase base (60 ticks) → perturbación breve reversible (8 ticks) → retorno (40 ticks) → cambio sostenido (60 ticks). | `brief_trait_delta`, `sustained_trait_delta`, `justified_change_ratio = sustained / brief`, recuperación al entorno base | `sustained_trait_delta > brief_trait_delta` (`p < 0.05`, `ratio >= 1.20`) |
| **T3 — Exploración vs conservación** | Entorno no estacionario de 160 ticks con recompensas cambiantes y recompensas ocultas descubribles al explorar (`front` alto, `tox` bajo). | `mean_reward`, `mean_regret`, `action_entropy_norm`, `dominant_action_freq`, `discovery_time`, `avoid_rate_non_hazard` | `v9_1_full`: `dominant_action_freq <= 0.70`, `action_entropy_norm >= 0.45`, y `mean_reward` ≥ `v9_original` |
| **T4 — Metaevaluación independiente** | Base (60 ticks) → degradación deliberada del calibrador externo (`calibrator_invert=True`, `bias_shift=-0.12`, `noise=0.10`, 50 ticks, recompensas reales intactas; *bug corregido tras smoke: sumar `+0.45` a `base_conf≈0.54` acercaba la confianza a `rew≈0.96` en vez de degradarla*) → recuperación (40 ticks). | `calibrator_auroc`, `cal_detect_rate`, `ece_degraded_v9_1` vs `ece_degraded_v9`, `recovery_ece` | `calibrator_auroc >= 0.70` y `ece_degraded_v9_1 < ece_degraded_v9` (`p < 0.05`) |
| **T5 — Transferencia autobiográfica** | Aprender entorno A (80 ticks) → transferir a entorno B con estructura equivalente y observaciones escaladas/rotadas (80 ticks). Comparar `v9_1_full` con memoria transferida vs `v9_1_no_autobiographical_memory`. | `env_b_initial_eps_self` (primeros 20 ticks), `env_b_mean_nll`, `env_a_anchor_retention` | `env_b_initial_eps_self` menor en `v9_1_full` (`p < 0.05`) y `env_a_anchor_retention >= 0.70` |
| **T6 — Replay sin sobreajuste** | 20 semillas, 120 ticks, evaluando `consolidate_idle_cycle_v9_1` con split estricto `70% replay_train / 30% replay_val` no visto por el gradiente. | `val_err_before` vs `val_err_after`, `train_err_before` vs `train_err_after`, `contradictions_new`, `drop_but_err_rise_rate`, `replay_accept_rate` | `mean(val_err_after - val_err_before) <= 0.005` (sin degradación significativa en validación retenida) |
| **T7 — Ablaciones (8 variantes)** | Todas las variantes (`v9_1_full`, `v9_1_no_falsification`, `v9_1_no_revision_gate`, `v9_1_no_autobiographical_memory`, `v9_1_no_social_friction`, `v9_1_no_sleep_replay`, `v9_original`, `non_adaptive_reference`) sobre `N = 20` semillas × `180` ticks con cambio de régimen oculto en el tick `90`. | `mean_reward`, `mean_regret`, `action_entropy_norm`, `action_log_loss`, `mean_eps_self`, `calibration_brier`, `calibration_ece`, `euclid_identity_dist` + Holm–Bonferroni vs `v9_1_full` | Reportar **todos** los resultados positivos, neutros y negativos sin omisión |

---

## 2. Regla de No Manipulación Post-Hoc

1. Los umbrales numéricos anteriores **no se ajustarán** después de observar los resultados del benchmark final `N = 20`.
2. Si una prueba no supera el umbral preregistrado, se reportará explícitamente como **`FAIL`** o **`MIXTO`** en la documentación y en la interpretación final.
3. Si se detecta un error real de implementación (bug), se documentará el cambio exacto antes de re-ejecutar las `20` semillas completas.
