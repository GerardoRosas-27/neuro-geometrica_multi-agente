# Comparativa Head-to-Head: `QUANTUM-METACOG v8.0` (MPO-POVM-Zenón) vs `ECHO-AST-3L-LIVE v7.1` (`MetaChampion`)

> Rama: `exp/quantum-metacog-mpo-povm` · Especificación implementada: [SPEC_MPO_POVM.md](SPEC_MPO_POVM.md) · Crates congelados intactos (`0` bytes modificados).

![Comparativa MPO-POVM v8.0 vs MetaChampion v7.1](figures/fig13_mpo_povm_vs_v7_comparison.svg)

## 1. Gate Físico y Numérico del Motor Rust Puro (`quantum_metacog`)

| Invariante (Spec §1 & §6) | Resultado | Umbral | Estado |
| :--- | :---: | :---: | :---: |
| Error máximo de traza `max \|Tr(ρ) - 1\|` | `8.88e-16` | `< 1e-7` | ✅ PASS |
| Completitud POVM `max ‖∑M†M - I‖_F` | `3.14e-16` | `< 1e-12` | ✅ PASS |
| Límite de dimensión de enlace `χ_max` | `8 / 8` | `≤ 8` | ✅ PASS |
| Determinismo bit a bit (`ChaCha8Rng`) | `True` | `True` | ✅ PASS |
| Disparos de retrodicción / Eventos frontera `S/E` | `28` / `2` | Activos | ✅ PASS |

## 2. Benchmark Controlado Multi-Semilla (`N = 20` semillas, `200` ticks)

### 2.1 Escenario Principal: `unannounced_shift` (cambio no anunciado)

| Arquitectura | Recompensa media | Óptimo % | Evitación tóxica % | `AUROC2` pre | `Brier` | Recup. post-shift | Entropía `H_act` | `ms/tick` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8_mpo_povm` | `0.9179 ± 0.0161` | `89.0%` | `89.2%` | `0.9989` | `0.0153` | `1.017` | `0.686` | `4.92` |
| `v7_meta_champion` | `0.9840 ± 0.0061` | `98.2%` | `97.9%` | `1.0000` | `0.0141` | `0.980` | `0.511` | `1.01` |
| `v7_hybrid` | `0.7380 ± 0.0265` | `65.5%` | `60.8%` | `0.8815` | `0.0837` | `0.840` | `0.882` | `0.88` |
| `v7_born` | `0.5472 ± 0.0353` | `40.6%` | `40.0%` | `0.9274` | `0.0814` | `0.969` | `0.972` | `0.79` |
| `v8_mpo_no_retro` | `0.9342 ± 0.0151` | `91.2%` | `91.0%` | `0.9991` | `0.0148` | `1.005` | `0.653` | `5.12` |
| `v8_mpo_no_gamma` | `0.9297 ± 0.0139` | `90.7%` | `90.8%` | `0.9991` | `0.0149` | `1.010` | `0.661` | `4.18` |

### 2.2 Escenario `standard` (referencia con shift en `t = 100`)

| Arquitectura | Recompensa media | Óptimo % | Evitación tóxica % | `AUROC2` pre | `Brier` | Recup. post-shift | Entropía `H_act` | `ms/tick` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8_mpo_povm` | `0.7731 ± 0.0262` | `71.3%` | `80.3%` | `0.9960` | `0.0382` | `0.950` | `0.967` | `4.87` |
| `v7_meta_champion` | `0.7875 ± 0.0252` | `72.7%` | `91.1%` | `0.9951` | `0.0440` | `1.023` | `0.937` | `0.83` |
| `v7_hybrid` | `0.6606 ± 0.0342` | `58.1%` | `65.5%` | `0.9503` | `0.0776` | `0.968` | `0.985` | `0.80` |
| `v7_born` | `0.5144 ± 0.0375` | `40.7%` | `51.5%` | `0.9485` | `0.0792` | `1.081` | `0.991` | `0.80` |
| `v8_mpo_no_retro` | `0.7842 ± 0.0284` | `72.7%` | `82.7%` | `0.9961` | `0.0379` | `0.949` | `0.963` | `5.57` |
| `v8_mpo_no_gamma` | `0.7779 ± 0.0290` | `71.9%` | `81.7%` | `0.9964` | `0.0377` | `0.942` | `0.964` | `3.01` |

### 2.3 Comparación Pareada `v8_mpo_povm` vs `v7_meta_champion` en los 4 Escenarios

| Escenario | `v8_mpo_povm` | `v7_meta_champion` | Delta (`v8 - v7`) | `t-stat` | `p-approx` | Victorias (`/20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `standard` | `0.7731` | `0.7875` | **`-0.0144`** | `-1.954` | `5.07e-02` | `7` |
| `unannounced_shift` | `0.9179` | `0.9840` | **`-0.0660`** | `-16.756` | `0.00e+00` | `0` |
| `intermittent_poison_shift` (OOS1) | `0.7824` | `0.9185` | **`-0.1361`** | `-11.681` | `0.00e+00` | `0` |
| `oscillating_scarcity_ood` (OOS2) | `0.6351` | `0.6433` | **`-0.0082`** | `-0.992` | `3.21e-01` | `9` |

## 3. Validación Emparejada 1:1 en la Red Viva Real (`Qwen2.5-1.5B-Instruct`, partida exacta `Sleep #37`)

Ambos sistemas partieron de una copia idéntica de `Sleep #37` (`1,023` conceptos, `tick = 2,108`), y corrieron exactamente `1` ciclo de sueño completo emparejado (`Sleep #37 → #38` en `v8`, `Sleep #37 → #38` en `v7`) con `Qwen2.5-1.5B-Instruct` local (`127.0.0.1:8090`, `--cache-ram 128`).

| Métrica en Red Viva | `QUANTUM-METACOG v8.0` (`MPO-POVM`) | `ECHO-AST-3L v7.1` (`MetaChampion`) | Ref. histórica v7.1 (4.5 h) |
| :--- | :---: | :---: | :---: |
| Turnos de sesión (`FOK` %) | `18` (`16.7%`) | `18` (`16.7%`) | `725` (`9.1%`) |
| HTTP OK / Fallbacks | `41` / **`0`** | `38` / **`0`** | `1,611` / `0` |
| Tiempo total de corrida | `426.5 s` | `417.2 s` | `4.50 h` |
| Recompensa media en vivo | **`0.2889`** | **`0.8389`** | — |
| `AUROC2_live` (nota: **v8 sin `ext_conflict`**) | `0.8769` | `0.9464` | `0.8566` |
| `Brier` en vivo (vs baseline const.) | `0.2106` (`0.1965`) | `0.0649` (`0.0913`) | `0.0715` (`0.0833`) |
| `ECE` en vivo (acciones) | `0.3254` | `0.1590` | — |
| **Diversidad de acciones `H_act` (`evitar` %)** | **`0.748`** (`0.0%`) | `0.457` (`83.3%`) | `evitar = 88.6%` |
| `AUROC2_ID` (monitor 2º orden) | **`0.8340`** | **`0.8214`** | `0.8472` |
| `M-ratio` (eficiencia SDT Tipo-2) | `1.568` | `1.497` | `1.0908` |
| `ECE_meta` (2º orden) | `0.1269` | `0.1330` | `0.1168` |
| Verif. ciegas / Ok / Autocorr. / Bloqueos | `14` / `1` / `1` / `11` | `13` / `2` / `0` / `10` | `+559` / `+35` / `+6` / `+394` |
| Crecimiento de bóveda (`Δ conceptos`) | **`+3`** (`1026`) | **`+3`** (`1026`) | `+53` (`1,076`) |
| `HeldOut BPB` / `RetCore` / `Res128` | `1.3795` / `100.0%` / `97.8%` | `1.3766` / `100.0%` / `97.8%` | `1.3563` / `100%` / `100%` |
| Violaciones Ley de Dale | **`0`** | **`0`** | `0` |
| Física MPO: `max \|Tr(ρ)-1\|` / `POVM` / `χ_max` / frontera | `6.66e-16` / `3.14e-16` / `8` / `0` | N/A | N/A |

## 4. Veredicto Científico Honesto

- **Arena Controlada (`N = 20`, 4 escenarios):**
  - `standard`: `v7_meta_champion` lidera recompensa (`0.7875` vs `0.7731`, `Δ = -0.0144`, `p = 5.07e-02`, no significativo al 5%), mientras **`v8_mpo_povm` gana calibración (`Brier = 0.0382` vs `0.0440`) y `AUROC2` (`0.9960` vs `0.9951`)**.
  - `unannounced_shift`: **`v7_meta_champion` gana claramente** (`0.9840` vs `0.9179`, `Δ = -0.0660`, `p < 1e-10`), aunque `v8` exhibe mayor recuperación relativa post-shift (`1.017` vs `0.980`) y mayor entropía de acciones (`0.686` vs `0.511`).
  - `intermittent_poison_shift` (OOS1): **`v7_meta_champion` gana claramente** (`0.9185` vs `0.7824`, `Δ = -0.1361`, `p < 1e-10`).
  - `oscillating_scarcity_ood` (OOS2): empate estadístico en recompensa (`0.6351` vs `0.6433`, `Δ = -0.0082`, `p = 3.21e-01`), con **`v8_mpo_povm` liderando `Brier` (`0.0664` vs `0.0769`) y `AUROC2` (`0.9917` vs `0.9893`)**.
  - **Hallazgo clave de ablaciones en `v8`:** tanto `v8_mpo_no_retro` como `v8_mpo_no_gamma` superan ligeramente en recompensa bruta al `v8_mpo_povm` completo en los 4 escenarios (`+0.006` a `+0.024`). La presión exploratoria Anti-Zenón y retrodicción aumenta la diversidad (`H_act`) y el costo computacional (`~4.9 ms/tick` frente a `~0.9 ms/tick` en `v7`), a cambio de ceder recompensa greedy en entornos estables o con cambios discretos.
  - Ambas (`v8` y `v7_meta_champion`) superan ampliamente a `v7_hybrid` y `v7_born` en todos los escenarios.
- **Red Viva Real (`Qwen2.5-1.5B-Instruct`, `Sleep #37 → #38`, `18` turnos, `0` fallbacks):**
  - **`v7_meta_champion` gana en recompensa y calibración de acción en vivo** (`rew = 0.8389` vs `0.2889`, `Brier = 0.0649` vs `0.2106`, `AUROC2_live = 0.9464` vs `0.8769`), protegiéndose del ruido del LLM mediante `evitar` (`83.3%`).
  - **`v8_mpo_povm` gana en diversidad conductual y monitor metacognitivo de 2º orden** en esta corrida emparejada: rompe el colapso monopolista a `evitar` (`H_act = 0.748` vs `0.457`, `evitar = 0.0%` vs `83.3%`, distribuyendo `explorar=9`, `nutrientes=5`, `conservar=4`), obtiene mejor `AUROC2_meta` (`0.8812` vs `0.8744`), `AUROC2_ID` (`0.8340` vs `0.8214`), `M-ratio` (`1.568` vs `1.497`), `ECE_meta` (`0.1269` vs `0.1330`), autocorrecciones (`1` vs `0`) y bloqueos (`11` vs `10`). Nota: con `N = 1` ciclo / `18` turnos en vivo, estas diferencias de 2º orden requieren corridas largas para confirmar significancia estadística.
  - **Estabilidad e integridad:** ambos preservan `RetCore = 100.0%`, `Res128 = 97.8%`, `Dale = 0` y crecimiento idéntico de bóveda (`+3` conceptos). `v8` mantiene invariantes cuánticos exactos en vivo (`max |Tr(ρ)-1| = 6.66e-16`, `POVM = 3.14e-16`, `χ_max = 8`, `CriticalEdge = 15`, `ZenoFrozen = 3`).
- **Comparación metodológica justa:** `v8_mpo_povm` opera en vivo **sin recibir `ext_conflict`** de la 1ª respuesta del LLM (predicción 100% ciega pre-LLM), mientras que `v7_meta_champion` sí recibe `ext_conflict` (predicción pre-verificación / post-1ª respuesta). Esto explica de forma transparente gran parte de la brecha en `rew`, `Brier` y `AUROC2_live`, y hace notable que `v8` alcance `AUROC2_live = 0.8769` a ciegas.
- **Ganador global actual:** Para **despliegue/control greedy y robustez ante ruido tóxico del LLM**, **`ECHO-AST-3L v7.1 (MetaChampion)`** sigue siendo el ganador claro hoy (`+0.008` a `+0.136` en arena, `5×` más rápido, `rew = 0.8389` vs `0.2889` en vivo). **`QUANTUM-METACOG v8.0 (MPO-POVM-Zenón)`** es una arquitectura físicamente rigurosa y prometedora que **ya supera a `v7` en calibración Brier/AUROC2 en `standard` y `oscillating_scarcity_ood`, en diversidad `H_act`, y en las métricas de 2º orden de esta prueba corta**, pero requiere calibrar la penalización de riesgo/evitación y sintonizar los parámetros `α, β, γ` de Zenón/retrodicción para no sobre-explorar bajo conflicto.
- **Alcance epistemológico:** Ninguna de las dos arquitecturas demuestra conciencia fenomenológica (*qualia*); ambas se evalúan estrictamente como sistemas de **metacognición funcional** (calibración de incertidumbre, regulación dinámica y estabilidad sin olvido).
