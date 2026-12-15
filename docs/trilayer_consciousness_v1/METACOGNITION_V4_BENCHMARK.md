# Benchmark Científico Multi-Semilla de Metacognición Fiable — `ECHO-AST-3L-LIVE v4`

- **Fecha UTC:** `2026-12-15T22:45:39Z`
- **Veredicto:** **`PASS`** (`N = 8` semillas independientes, `1280` evaluaciones ciegas fuera de muestra, `0%` fuga, `0` violaciones Dale)
- **Protocolo anti-fuga:** Entrenamiento T1 (`140`) → Calibración Precuencial T2 (`100`) y T3 (`90`) estrictamente en `train_buckets` → Evaluación Congelada Ciega (`40` familiares + `60` held-out 15% + `30` OOD incontables disjuntas + `30` contradicciones adversariales disjuntas por semilla).

## 1. Resultados Estadísticos Agregados (Media e IC 95% Bootstrap, 2,000 remuestreos)

| Dimensión Metacognitiva / Cortical | Línea Base (Raw 1º-Orden / W₀) | `ECHO-AST-3L-LIVE v4` (IC 95%) | Ganancia / p-valor pareado |
|---|---|---|---|
| **Sensibilidad Tipo-2 (`AUROC2` ↑)** | `0.8987 [0.8852, 0.9111]` | **`0.9518 [0.9448, 0.9594]`** | `+0.0530` (`p=0.003906`) |
| **Error de Calibración (`ECE` 10-bins ↓)** | `0.2613 [0.2466, 0.2726]` | **`0.0934 [0.0812, 0.1061]`** | `-0.1679` (`p=0.003906`) |
| **Puntuación Propia (`Brier` ↓ / `BSS` ↑)** | `0.2177 [0.2095, 0.2265]` | **`0.0867 [0.0800, 0.0926]`** (`BSS=0.602`) | `p=0.003906` |
| **Riesgo–Cobertura (`AURC` ↓ / `E-AURC` ↓)** | `0.2107 [0.1977, 0.2251]` | **`0.1871 [0.1731, 0.2000]`** (`E-AURC=0.0220`) | Reducción estricta de riesgo |
| **Exactitud Selectiva @ 70% cobertura (↑)** | `63.9% [62.1%, 65.8%]` (raw global `48.7%`) | **`67.0% [64.8%, 69.2%]`** (`@50%=85.0%`) | `+18.3 pp` (`p=0.003906`) |
| **Abstención OOD / Incontables (↑)** | `0.0%` (sin gate metacog) | **`98.8% [97.1%, 100.0%]`** | Bloqueo ante ignorancia |
| **Cuarentena Adversarial (↑)** | `0.0%` | **`100.0% [100.0%, 100.0%]`** | Detección sin banderas fijas |
| **Precisión en `FAST_COMMIT` (↑)** | `48.7%` (sin filtro) | **`92.9% [90.5%, 95.2%]`** | Alta fiabilidad al aceptar |
| **Generalización 4-clases Held-Out (0% fuga, ↑)** | `W_0`: `44.6% [37.3%, 51.9%]` | **Tri-Vía (`Res128+Hop128+W_0`):** `63.1% [58.8%, 68.3%]` | `Res128=63.5%` (`p=0.003906`) |
| **Envenenamiento de Memoria (Bucle Cerrado ↓)** | Política ciega: `50.0% [50.0%, 50.0%]` | **Control Cerrado v4:** `0.0% [0.0%, 0.0%]` (recall válido `97.1%`) | `p=0.003906` |

## 2. Figuras Científicas Generadas

![Diagrama de Fiabilidad y Curva Riesgo-Cobertura](figures/fig5_metacog_v4_reliability_and_risk_coverage.svg)

![Resultados Multi-Semilla con IC 95%](figures/fig6_metacog_v4_multiseed_ablations.svg)

## 3. Desglose por Semilla Independiente

| Semilla | `AUROC2_raw` → `AUROC2_v4` | `ECE_raw` → `ECE_v4` | `Brier_v4` (`BSS`) | `Sel70_v4` | `OOD_Abst` | `Adv_Quar` | `FC_Prec` | `HO4_W0` → `HO4_Tri` | `Poison` |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| `0xB730` | `0.921` → **`0.955`** | `0.279` → **`0.103`** | `0.082` (`+0.61`) | `63.4%` | `100.0%` | `100.0%` | `91.7%` | `35.0%` → **`58.3%`** | `0.0%` |
| `0xB731` | `0.925` → **`0.972`** | `0.267` → **`0.099`** | `0.070` (`+0.66`) | `67.0%` | `100.0%` | `100.0%` | `97.1%` | `48.3%` → **`61.7%`** | `0.0%` |
| `0xB732` | `0.903` → **`0.944`** | `0.278` → **`0.089`** | `0.089` (`+0.60`) | `63.4%` | `100.0%` | `100.0%` | `87.5%` | `33.3%` → **`55.0%`** | `0.0%` |
| `0xB733` | `0.866` → **`0.954`** | `0.274` → **`0.130`** | `0.094` (`+0.61`) | `66.1%` | `100.0%` | `100.0%` | `93.3%` | `30.0%` → **`56.7%`** | `0.0%` |
| `0xB734` | `0.896` → **`0.939`** | `0.264` → **`0.091`** | `0.099` (`+0.55`) | `64.3%` | `96.7%` | `100.0%` | `92.0%` | `58.3%` → **`61.7%`** | `0.0%` |
| `0xB735` | `0.887` → **`0.947`** | `0.267` → **`0.097`** | `0.092` (`+0.60`) | `68.8%` | `93.3%` | `100.0%` | `88.1%` | `55.0%` → **`66.7%`** | `0.0%` |
| `0xB736` | `0.881` → **`0.941`** | `0.219` → **`0.067`** | `0.091` (`+0.56`) | `73.2%` | `100.0%` | `100.0%` | `97.1%` | `55.0%` → **`78.3%`** | `0.0%` |
| `0xB737` | `0.911` → **`0.962`** | `0.244` → **`0.071`** | `0.075` (`+0.62`) | `69.6%` | `100.0%` | `100.0%` | `96.4%` | `41.7%` → **`66.7%`** | `0.0%` |

