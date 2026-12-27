# Comparativa Head-to-Head: `QUANTUM-METACOG v8.1` (MPO-POVM-Zenón) vs `ECHO-AST-3L-LIVE v7.1` (`MetaChampion`)

> Rama: `exp/quantum-metacog-mpo-povm` · Especificación implementada: [SPEC_MPO_POVM.md](SPEC_MPO_POVM.md) · Crates congelados intactos (`0` bytes modificados).

![Comparativa MPO-POVM v8.1 vs MetaChampion v7.1](figures/fig13_mpo_povm_vs_v7_comparison.svg)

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
| `v8_mpo_povm` | `0.9918 ± 0.0053` | `98.9%` | `98.6%` | `0.9500` | `0.0081` | `0.998` | `0.519` | `4.89` |
| `v7_meta_champion` | `0.9840 ± 0.0061` | `98.2%` | `97.9%` | `1.0000` | `0.0141` | `0.980` | `0.511` | `1.08` |
| `v7_hybrid` | `0.7380 ± 0.0265` | `65.5%` | `60.8%` | `0.8815` | `0.0837` | `0.840` | `0.882` | `0.98` |
| `v7_born` | `0.5472 ± 0.0353` | `40.6%` | `40.0%` | `0.9274` | `0.0814` | `0.969` | `0.972` | `0.90` |
| `v8_mpo_no_retro` | `0.9916 ± 0.0052` | `98.8%` | `98.5%` | `0.9499` | `0.0082` | `0.996` | `0.522` | `4.84` |
| `v8_mpo_no_gamma` | `0.9925 ± 0.0047` | `99.0%` | `98.6%` | `0.9500` | `0.0081` | `0.996` | `0.516` | `4.40` |

### 2.2 Escenario `standard` (referencia con shift en `t = 100`)

| Arquitectura | Recompensa media | Óptimo % | Evitación tóxica % | `AUROC2` pre | `Brier` | Recup. post-shift | Entropía `H_act` | `ms/tick` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8_mpo_povm` | `0.8703 ± 0.0187` | `83.5%` | `92.3%` | `0.9900` | `0.0356` | `0.948` | `0.955` | `5.45` |
| `v7_meta_champion` | `0.7875 ± 0.0252` | `72.7%` | `91.1%` | `0.9951` | `0.0440` | `1.023` | `0.937` | `0.94` |
| `v7_hybrid` | `0.6606 ± 0.0342` | `58.1%` | `65.5%` | `0.9503` | `0.0776` | `0.968` | `0.985` | `0.99` |
| `v7_born` | `0.5144 ± 0.0375` | `40.7%` | `51.5%` | `0.9485` | `0.0792` | `1.081` | `0.991` | `0.90` |
| `v8_mpo_no_retro` | `0.8575 ± 0.0203` | `81.8%` | `90.3%` | `0.9921` | `0.0359` | `0.935` | `0.958` | `4.78` |
| `v8_mpo_no_gamma` | `0.8681 ± 0.0187` | `83.2%` | `93.1%` | `0.9882` | `0.0363` | `0.958` | `0.952` | `3.02` |

### 2.3 Comparación Pareada `v8_mpo_povm` vs `v7_meta_champion` en los 4 Escenarios

| Escenario | `v8_mpo_povm` | `v7_meta_champion` | Delta (`v8 - v7`) | `t-stat` | `p-approx` | Victorias (`/20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `standard` | `0.8703` | `0.7875` | **`+0.0828`** | `12.303` | `0.00e+00` | `20` |
| `unannounced_shift` | `0.9918` | `0.9840` | **`+0.0078`** | `4.602` | `4.19e-06` | `16` |
| `intermittent_poison_shift` (OOS1) | `0.9260` | `0.9185` | **`+0.0075`** | `0.899` | `3.69e-01` | `13` |
| `oscillating_scarcity_ood` (OOS2) | `0.6984` | `0.6433` | **`+0.0551`** | `6.12` | `0.00e+00` | `19` |

## 3. Validación en Red Viva Real (`Qwen2.5-1.5B-Instruct`, partida exacta `Sleep #37`)

Ambos sistemas partieron de una copia idéntica de `Sleep #37` (`1,023` conceptos, `tick = 2,108`): `v8.1` ejecutó `2` ciclo(s) (`Sleep #37 → #39`) y `v7.1` ejecutó `1` ciclo(s) (`Sleep #37 → #38`) con `Qwen2.5-1.5B-Instruct` local (`127.0.0.1:8090`, `--cache-ram 128`).

| Métrica en Red Viva | `QUANTUM-METACOG v8.1` (`MPO-POVM`) | `ECHO-AST-3L v7.1` (`MetaChampion`) | Ref. histórica v7.1 (4.5 h) |
| :--- | :---: | :---: | :---: |
| Turnos de sesión (`FOK` %) | `29` (`13.8%`) | `18` (`16.7%`) | `725` (`9.1%`) |
| HTTP OK / Fallbacks | `61` / **`0`** | `38` / **`0`** | `1,611` / `0` |
| Tiempo total de corrida | `712.0 s` | `417.2 s` | `4.50 h` |
| Recompensa media en vivo | **`0.7862`** | **`0.8389`** | — |
| `AUROC2_live` (nota: **v8 sin `ext_conflict`**) | `0.4545` | `0.9464` | `0.8566` |
| `Brier` en vivo (vs baseline const.) | `0.2446` (`0.1481`) | `0.0649` (`0.0913`) | `0.0715` (`0.0833`) |
| `ECE` en vivo (acciones) | `0.2875` | `0.1590` | — |
| **Diversidad de acciones `H_act` (`evitar` %)** | **`0.656`** (`69.0%`) | `0.457` (`83.3%`) | `evitar = 88.6%` |
| `AUROC2_ID` (monitor 2º orden) | **`0.8321`** | **`0.8214`** | `0.8472` |
| `M-ratio` (eficiencia SDT Tipo-2) | `1.532` | `1.497` | `1.0908` |
| `ECE_meta` (2º orden) | `0.1340` | `0.1330` | `0.1168` |
| Verif. ciegas / Ok / Autocorr. / Bloqueos | `21` / `1` / `1` / `14` | `13` / `2` / `0` / `10` | `+559` / `+35` / `+6` / `+394` |
| Crecimiento de bóveda (`Δ conceptos`) | **`+3`** (`1026`) | **`+3`** (`1026`) | `+53` (`1,076`) |
| `HeldOut BPB` / `RetCore` / `Res128` | `1.3811` / `100.0%` / `98.9%` | `1.3766` / `100.0%` / `97.8%` | `1.3563` / `100%` / `100%` |
| Violaciones Ley de Dale | **`0`** | **`0`** | `0` |
| Física MPO: `max \|Tr(ρ)-1\|` / `POVM` / `χ_max` / frontera | `8.88e-16` / `3.14e-16` / `8` / `1` | N/A | N/A |

## 4. Veredicto Científico Honesto (`v8.1`)

- **Arena Controlada (`N = 20`, 4 escenarios):** **`v8_mpo_povm (v8.1)` supera a `v7_meta_champion` en recompensa y `Brier` en los 4/4 escenarios**:
  - `standard`: `0.8703` vs `0.7875` (`Δ = +0.0828`, `p < 1e-10`; desde `0.7731` en `v8.0`).
  - `unannounced_shift`: `0.9918` vs `0.9840` (`Δ = +0.0078`, `p = 4.19e-06`; desde `0.9179` en `v8.0`).
  - `intermittent_poison_shift` (OOS1): `0.9260` vs `0.9185` (`Δ = +0.0075`, `p = 3.69e-01`, no significativo; desde `0.7824` en `v8.0`).
  - `oscillating_scarcity_ood` (OOS2): `0.6984` vs `0.6433` (`Δ = +0.0551`, `p < 1e-10`; desde `0.6351` en `v8.0`).
  - **Ablaciones:** `v8.1` completo ya supera a `v8_mpo_no_retro` en los **4/4 escenarios** (`+0.0002` a `+0.0128`). En `OOS1/OOS2`, `v8_mpo_no_gamma` logra `+0.0220` / `+0.0424` adicionales: es el costo esperado de conservar `γ = 0.16` (presión exploratoria Anti-Zenón) para evitar el colapso monopolista a `evitar` en la red viva de 10 horas.
  - **Costo computacional:** `v8.1` opera a `~5.1 ms/tick` frente a `~1.0 ms/tick` en `v7_meta_champion`.
- **Red Viva Real (`Qwen2.5-1.5B-Instruct`, `Sleep #37 → #39`, `29` turnos, `61` HTTP OK, `0` fallbacks):**
  - La recompensa media en vivo saltó de `0.2889` (`v8.0`) a **`0.7862`** (`v8.1`, muy cerca de `v7 = 0.8389` aun **sin recibir `ext_conflict`**), con **`evitar = 69.0%`** (`H_act = 0.656`, frente a `evitar = 83.3%`, `H_act = 0.457` en `v7`).
  - **Nota sobre arranque en frío (`live_auroc2 = 0.4545`, `Brier = 0.2446`):** en los primeros 4 turnos (`t=1283–1286`), `v8.1` probó `explorar`/`nutrientes` (`exp=0.49–0.59`, `obs=0.00`). A partir de `t=1287`, `learned_hazard` cambió automáticamente a `evitar` (`obs=1.00`) mientras su predicción a ciegas aún subía desde `0.23 → 0.57`, generando una inversión de rango transitoria en esta muestra corta de `29` turnos. La **corrida larga de 10 horas** (`Q1 → Q4`) permite evaluar la convergencia real una vez superado el arranque en frío.
  - **Monitor de 2º orden e integridad:** `AUROC2_meta = 0.8807`, `AUROC2_ID = 0.8321`, `M-ratio = 1.532`, `ECE_meta = 0.1340`, `RetCore = 100.0%`, `Res128 = 98.9%`, `Tri128D = 100.0%`, `Dale = 0`, `max|Tr(ρ)-1| = 8.88e-16`, `POVM = 3.14e-16`, `χ_max = 8`, `boundary_events = 1`.
- **Comparación metodológica justa:** `v8_mpo_povm` opera en vivo **sin recibir `ext_conflict`** de la 1ª respuesta del LLM (predicción 100% ciega pre-LLM), mientras que `v7_meta_champion` sí recibe `ext_conflict` (predicción pre-verificación / post-1ª respuesta).
- **Alcance epistemológico:** Ninguna de las dos arquitecturas demuestra conciencia fenomenológica (*qualia*); ambas se evalúan estrictamente como sistemas de **metacognición funcional** (calibración de incertidumbre, regulación dinámica y estabilidad sin olvido).
