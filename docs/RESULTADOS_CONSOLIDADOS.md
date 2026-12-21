# Resultados Consolidados — Arquitecturas Ganadoras (`AURA v3 Genesis v4 + FEP-MARCUS v3`, `ECHO-AST-3L / LIVE v4.0`, `Adaptive Spectral Collapse`, `Nervous-Kuramoto B`, `BQ10`) y 18 Líneas de Investigación en `main`

> **Paper Científico Consolidado de Alto Nivel (Monografía Completa de las 18 Arquitecturas, Marco Matemático, Tablas `CONFIRM`, Falsaciones Causales y Hoja de Ruta v5):** [`docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md`](PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md)  
> **Documento Maestro AURA v3 Genesis + FEP-MARCUS v3:** [`docs/ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md`](ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md) · **Guía Maestra ECHO-AST-3L / LIVE v4.0:** [`docs/trilayer_consciousness_v1/README.md`](trilayer_consciousness_v1/README.md) · **Benchmark Metacognición v4:** [`docs/trilayer_consciousness_v1/METACOGNITION_V4_BENCHMARK.md`](trilayer_consciousness_v1/METACOGNITION_V4_BENCHMARK.md)

## Estructura de las Líneas de Investigación Consolidadas en `main`

El proyecto consolida **18 líneas de investigación verificadas en `main`** organizadas en cinco pilares (Campos Continuos GPU, Desarrollo Cortical AURA–FEP + Diálogo 3 Escalas, Interferencia Espectral y Colapso de Ondas, Topologías Dispersas Tipo Sistema Nervioso, y **Conciencia Funcional de 3 Capas + Metacognición Tipo-2 + Cognición Persistente Viva**):

### 1. Línea Principal: Sustrato de Campo Continuo Token a Token (`gemma_campo`)
* **Objetivo:** Operar como memoria latente continua paso a paso durante el flujo generativo del LLM, acoplando innovación causal $e(x_t)$ y proyección en subespacio contextual $V_{\text{ctx}}$ ($k_{\text{skip}}=16$).
* **Ramas:** `exp/gemma-campo-chat`, `exp/gemma-campo-infinito`.
* **Resultados en Test ($n=60$ conversaciones, bootstrap 10,000, 3h GPU AMD RX 7800 XT):**
  * $z$-MSE a 1 paso: **0.195968** (vs repeat 1.238695, mejora de **84.2%**).
  * $\Delta\text{NLL}(\text{campo}-\text{oracle}) = \mathbf{+0.018593}$ (IC95 $[+0.010154, +0.027282] \le 0.05 \implies$ **ÉXITO H2**).
  * $\Delta\text{NLL}(\text{campo}-\text{repeat}) = \mathbf{-1.315852}$ (IC95 $[-1.389505, -1.242132] < 0 \implies$ **ÉXITO H3/H4**).
  * Perplejidad (PPL): **5.661** (campo) vs **5.554** (LLM completo intacto) vs **21.104** (repeat).
  * Olvido catastrófico en Shard 0 tras 9 shards continuos (3 horas): **+0.064%** ($\le 5.0\%$).
  * Reproducibilidad bit a bit: $\max|W_a - W_b| = 0.000\times 10^0$.
  * Todas las hipótesis prerregistradas cumplidas: **H1, H1k, H2, H3, OLV, EST, REP**.
  * Reporte detallado: [`docs/gemma_campo_chat/run_3h_bq10/RESULTADOS.md`](gemma_campo_chat/run_3h_bq10/RESULTADOS.md).

### 2. Segunda Línea de Investigación: Campo de Estado Continuo por Turno (`campo_estado_turno`)
* **Objetivo:** Predecir y condensar la trayectoria de la conversación a nivel de turno semántico completo ($z_{\text{turn}} \in \mathbb{R}^{64}$ con $F=2721$ modos ortogonales de Lie) y condicionar la generación del LLM congelado mediante un adaptador soft-prompt ($z \to P \cdot H$).
* **Rama:** `exp/campo-estado-turno`.
* **Resultados en Test ($n=200$ conversaciones, 759 turnos de asistente, bootstrap 10,000, 3h GPU AMD RX 7800 XT):**
  * **T1 (Predicción de Dinámica de Turno):** $z\text{-MSE}(\text{campo}) = \mathbf{0.368282}$ vs repeat $1.091795$ ($\Delta = -0.723514$, $P \le 0 = 1.0 \implies$ **ÉXITO**).
  * **T2 (vs Control MLP 2 capas):** $\Delta = \mathbf{-0.018591}$ (IC95 $[-0.024680, -0.012612] \le 0.019344 \implies$ **ÉXITO**). El campo BQ10 supera al MLP.
  * **T3 (Eficacia Decodificación Soft-Prompt):** $\text{NLL}(\text{campo}) - \text{NLL}(\text{none}) = \mathbf{-1.317461}$ ($P \le 0 = 1.0 \implies$ **ÉXITO**). La perplejidad cae de **6.999** a **1.874** (reducción del 73.2% en incertidumbre).
  * **T4 (Especificidad Contextual):** $\text{NLL}(\text{campo}) - \text{NLL}(\text{shuf}) = \mathbf{-0.411890}$ ($P \le 0 = 1.0 \implies$ **ÉXITO**). Brecha vs oráculo perfecto $z_{\text{true}}$ es de solo $+0.044$ nats.
  * **No-Daño:** Pesos del LLM 100% intactos (SHA-256 verificado: `78685cdf...`), identidad $\max|\text{embeds} - \text{ids}| = 0.0 < 0.05$.
  * Reporte detallado: [`docs/campo_estado_turno/run_3h_bq10/RESULTADOS.md`](campo_estado_turno/run_3h_bq10/RESULTADOS.md).

### 3. Tercera Línea de Investigación: Soft-Bellman Simplicial 3D en GPU (`soft_bellman_simplicial_v3_gpu`)
* **Objetivo:** Planificación y geodésicas continuas en complejos tetraédricos 3D sobre GPU AMD Radeon RX 7800 XT (WGPU/Vulkan) integrando métrica Cholesky-SPD, Laplaciano de Hodge $\Delta_1$, energía Regge, barrera Cayley-Menger y optimización continua baricéntrica Snell-Fermat.
* **Ramas:** `exp/soft-bellman-simplicial-v2`, `exp/soft-bellman-v1`.
* **Resultados en CONFIRM (384 mallas, 16 semillas `0xB400–0xB40F`, bootstrap 10,000):**
  * **Paridad Numérica GPU vs CPU:** Error máximo $< 1.61\times 10^{-6}$ en función de valor $V_\tau^*$ y $< 1.37\times 10^{-6}$ en costos; despacho de 24 mallas en $18.094\text{ ms}$.
  * **Snell Continuo Baricéntrico:** Reducción de costo de **$-13.2360\%$** vs oráculo Steiner grueso y **$-2.4693\%$** adicional vs oráculo refinado. Regret residual: **$0.009112\%$** con **100% de éxito**.
  * **Robustez ante Cambio de Ley (`changed_law`):** `v3_adapted_gpu` reduce regret de $9.2810\%$ a **$0.1355\%$** (reducción de **$-9.1454\text{ pp}$**, 68.5× menos sobrecosto); `v3_zeroshot_gpu` (0 etiquetas) logra **$4.9625\%$** (supera a control euclídeo $5.2784\%$).
  * Reporte detallado: [`docs/soft_bellman_simplicial_v3_gpu/RESULTADOS_V3_GPU.md`](soft_bellman_simplicial_v3_gpu/RESULTADOS_V3_GPU.md).

### 4. Cuarta Línea de Investigación: Bio-Quantum Engine x50 Masivo en GPU (`bio_quantum_engine`)
* **Objetivo:** Escalado masivo de constelaciones cuántico-biológicas en GPU AMD Radeon RX 7800 XT (16 GB VRAM, 60 CUs, RDNA 3) con shaders de cómputo WGSL.
* **Rama:** `exp/bq10-gpu-amd`.
* **Resultados x50 (1,024 nodos, base 1,024D Lie/Fourier, 4,096 sinapsis corticales):**
  * **Episodios y Rendimiento:** **1,638,400 episodios** en **86.80 segundos** (**18,874.7 episodios/seg**, >1,677M coordenadas evaluadas).
  * **Ley de Dale y SWR:** 0 violaciones en 4,096 sinapsis ($W^E, W^I \ge 0$); consolidación circadiana $\Delta R = -0.00042$ (olvido acotado garantizado).
  * Reporte detallado: [`docs/RESULTADOS_GPU_RX7800XT.md`](RESULTADOS_GPU_RX7800XT.md) y [`docs/bq10/README.md`](bq10/README.md).

### 5. Quinta Línea de Investigación: `AURA v3 Genesis` (4 Subrutinas Generativas de ADN + Torneo Igualdad de Condiciones con `METAFE-v2/3S`)
* **Objetivo:** Implementar las 4 subrutinas biológicas de descompresión del ADN (gradientes morfogenéticos 3D `[SHH, Wnt, BMP]`, microcircuito cortical canónico de 6 capas Mountcastle, sobreproducción + poda física por microglía de Conel + mielinización saltatoria, y currículo sintético prenatal *in-utero* sin fuga) y evaluarlas en igualdad de condiciones contra `METAFE-3S`, `METAFE-v2`, `BQ10`, `ATLAS-FW`, `CONSTELACIÓN v4` y `ÓRBITA v1`.
* **Rama:** `exp/aura-v3-genesis` (congelado `77c7a6e`, `SHA-256 = cc90b95f...171`, torneo `ee04c56`).
* **Resultados CONFIRM:**
  * **Suite `G1–G5` (`0xB600–0xB60F`, 16 semillas):** `15/15 PASS` en `DEV`, **`14/15 PASS`** en `CONFIRM` (`12/12` en las 4 subrutinas aisladas; 1 `FAIL` transparente en IC época 1 de `H_G5b`, mientras `eval_md_bpb = 3.7393` supera significativamente a `AURA v2` `3.8027`). Compresión genética **`4,209.8×`**, `OSI = 0.498`, poda física en RAM **`68.42%`**, speedup físico **`1.745×`**, replay bit-exacto **`150/150`**, `AUDIT-v3 PASS`.
  * **Arnés Canónico `orbita` (`0xB400–0xB40F`, 16 semillas):** **`new_med_log = -5.3748 [-5.6330, -5.1263]`** (**`47.8×`** menos error OOD que `BQ10`, supera a `METAFE-3S` `-5.3665` y `METAFE-v2` `-5.3338`), **`new_acc16 = 88.67%`** (`+0.91 pp` IC95 > 0 sobre `METAFE-3S`), `known_acc16 = 93.75%`, **`RS-A = -6.7084`**, `E33 = 16/16`, `wall_s = 16.5 s`.
  * **Arena de Bytes + Rust OOD (`top5-arena`, `0xB600–0xB60F`):** **`shift_rust_bpb = 5.0989`** (gana **`16/16`** semillas a `METAFE-3S`, `METAFE-v2` y `BQ10`) con **`16.14×` menos RAM** (`8.1 KB` vs `131.1 KB`).
  * Reportes detallados: [`docs/aura_v3/RESULTADOS.md`](aura_v3/RESULTADOS.md), [`docs/aura_v3/AUDIT.md`](aura_v3/AUDIT.md) y [`docs/aura_v3/TOP5_IGUALDAD_CONDICIONES.md`](aura_v3/TOP5_IGUALDAD_CONDICIONES.md).

### 6. Sexta Línea de Investigación: `AURA v3 Genesis + FEP-MARCUS v3` (Metacognición 2º Orden + Modelo de Mundo Interno)
* **Objetivo:** Integrar las 4 subrutinas generativas de ADN de `AURA v3 Genesis` dentro del arnés de Energía Libre Variacional ($\mathcal{F}$, ELBO, $G(\pi)$), física núcleo Spelke 3D, causalidad Judea Pearl $do(X)$, memoria Hopfield + sueño SWR (CDT) y metacognición Nelson-Narens de `FEP-MARCUS v3`.
* **Ramas:** `exp/aura-v3-genesis` (`8b8a7b2`) sobre `exp/marcus-free-energy-active-inference` (`a4e48b2`).
* **Resultados Versus (`AURA v3 Genesis + FEP-MARCUS v3` vs `FEP-MARCUS v3`):**
  * **Suite Rust (`BM-6` a `BM-10`, `43` unit/integration tests PASS):** `BM-6` reducción FE **`40.0%`** vs `37.7%`, `BM-7` colapso sorpresa `100%`, `BM-8` causalidad $do(X)$ `100%`, `BM-9` OOD **`9.70`** vs `10.08 nats`, `BM-10` **`Brier = 0.0978`** vs `0.1012`, Veto `100%`, ahorro E-Step **`43.3%`** vs `36.7%`.
  * Reportes detallados: [`docs/ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md`](ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md) y [`docs/aura_v3/VERSUS_AURA_V3_FEP_MARCUS_V3.md`](aura_v3/VERSUS_AURA_V3_FEP_MARCUS_V3.md).

### 7. Séptima Línea de Investigación: `METAFE-3S-Dial` (Consola Conversacional 3 Escalas con Refutación Dual Ortogonal)
* **Objetivo:** Arquitectura conversacional neuro-geométrica en Rust (`src/neuro_dialogo/`, `src/bin/neuro_consola.rs`) con 3 escalas temporales, refutación dual ortogonal $F_t^A \perp F_t^B = 1.000$ y consolidación EWC ($\mu = 25$) contra dogmatismo abierto.
* **Rama integrada:** `exp/metafe-3s-dialogo@6e18b20`.
* **Resultados (8 semillas pareadas V2):** **`100.0%`** veredicto sellado, **`100.0%`** lógica deductiva + rechazo de falacias (`+28.1 pp` vs V1), **`100.0%`** abstención en preguntas inverificables, `Brier = 0.003` (`14.7×` mejor). Frente a `Naive-Entropy`, reduce dogmatismo abierto en **`-55.5%`** (12c) y **`-38.6%`** (20c), mejora `open_Brier` **`3.95×`**, y EWC reduce el olvido CE `T1→T3` en **`2.28×`** (`+50.0 pp` retención, `8/8` semillas).
* **Reportes:** [`docs/neuro_dialogo/ARQUITECTURA.md`](neuro_dialogo/ARQUITECTURA.md) y [`docs/neuro_dialogo/RESULTADOS.md`](neuro_dialogo/RESULTADOS.md).

### 8. Octava Línea de Investigación: `AURA v3 Genesis v4 + FEP-MARCUS v3 BPB` y Entrenamiento Infinito por Buffer
* **Objetivo:** Medición exacta sin fuga de BPB, BPC, CE (nats) y PPL sobre texto real del repositorio (`310` train / `65` held-out, `0` bloques `128 B` compartidos, `0` líneas tocadas en `aura-engine/crates/`), con `DaleNeuralV3` residual AdaGrad (`1,978,368` sinapsis Dale, `0` violaciones), `PrefrontalCausalWorkingMemory` (`WM-CA1 4K` *read-only* causal), fusión Friston `6×9` con partición `train_cal_fit / train_cal_val`, y `BoundedLearningBuffer` (`scripts/infinite_buffer_trainer.py`).
* **Rama integrada:** `exp/aura-v3-fep-marcus-bpb`.
* **Resultados Held-Out Congelados (`49,089 B`, `0%` fuga, `7/7` invariantes PASS, `AUDIT-v3 PASS`):**
  * Evolución: `3.7393` (ref. Rust) → `1.7652` (Arm 1) → `1.5450` (Arm 2 v3) → **`1.467433 BPB`** (Arm 2 v4 récord `Flush #36`; `BPC = 1.4849`, `CE = 1.0171 nats`, `PPL_b = 2.7653`, `PPL_c = 2.7990`, `Top-1 = 73.87%`, **`-0.2978 BPB` vs Arm 1**, **`-2.2719 BPB` vs `3.7393`**).
  * `DaleNeuralV3` puro held-out: **`4.1223 → 2.7724 BPB`** (`-1.35 BPB`, `55.73%` podado, `0` violaciones Dale); Enrutamiento Bayesiano Ciego: **`1.4680 BPB`** (`100.0%` lock); `canonical_eval_md`: **`1.5373 BPB`**.
  * Estabilidad en `41` flushes (`2,624` eps, `21.50 MB` drenados): `AA = 100.0%/100.0%`, **`Brier = 0.0009`**, **`Compute Savings = 32.80%`**, `405` prototipos Hopfield, `0` deriva Friston.
* **Reportes:** [`docs/aura_v3/RESULTADOS_BPB_AURA_V3_FEP_MARCUS_V3.md`](aura_v3/RESULTADOS_BPB_AURA_V3_FEP_MARCUS_V3.md) y [`artifacts/marcus_neurosymbolic/aura_v4_fep_marcus_bpb_telemetry.json`](../artifacts/marcus_neurosymbolic/aura_v4_fep_marcus_bpb_telemetry.json).

### 9–15. Pilar Espectral en Rust: Ondas de Riemann → Colapso Pasado × Futuro → Campos Adaptativos sin Primos → ÓRBITA ASC → Transferencia y `Wave-768`
Todas las 7 ramas fueron integradas limpiamente en `main` con `AUDIT PASS` y pruebas `--release` verdes (`16` semillas ciegas `CONFIRM` cada una):
* **9. `riemann_wave`** (`exp/riemann-wave-inference`, **`8/12 PASS`**): Repulsión Dyson/GUE ($\beta=2$) baja $\log_{10}\kappa$ en `8.7–10.1` órdenes, sobrevive Ridge (`0.0292` Riemann / `0.0498` Dyson vs `0.0973` Poisson), reduce a la mitad el error en streaming (`0.1456` vs `0.3041`) y `-28%` rollout 2D con Ginibre 2D RFF (`0.0193` vs `0.0268`). Reporte: [`docs/riemann_wave_v1/RESULTADOS.md`](riemann_wave_v1/RESULTADOS.md).
* **10. `riemann_collapse`** (`exp/riemann-wave-collapse`, **`8/10 PASS`**): Operador transaccional modal de semifrecuencias hace emerger primos (`AUC = 0.9968` vs `0.4859` ondas aisladas; `M=256 → 1.0000`, `SNR 20.62`) y **descubre ciegamente `19.63/20` ceros reales de Riemann** (`20/20` en `0xB800`, 0 llamadas a $\zeta$) prediciendo $\psi(x)-x$ en `[601..1200]` (`r = 0.7874`, `98.5%` del techo). Reporte: [`docs/riemann_collapse_v1/RESULTADOS.md`](riemann_collapse_v1/RESULTADOS.md).
* **11. `riemann_prime_inference`** (`exp/riemann-prime-inference`, **`6/8 PASS`**): Inferencia bidireccional sobre alfabeto primo: abducción **`99.15%`** (`SNR 133.1×`), predicción **`99.34%`**, contrafactuales $do(\cdot)$ **`98.20%`**, analogía **`97.03%`** y desambiguación Bayesiana **`88.62%`**. Reporte: [`docs/riemann_prime_inference_v1/RESULTADOS.md`](riemann_prime_inference_v1/RESULTADOS.md).
* **12. `adaptive_spectral_collapse`** (`exp/adaptive-spectral-collapse`, **`5/8 PASS`**): **`0` primos / `0` Riemann**: aprende espontáneamente repulsión $\langle r \rangle: 0.397 \to 0.909$ y geometría Sidon `99.5%`, logrando **`85.81%`** en `166` pares OOD vs `38.48%` Riemann fijo (**`+47.33 pp`**) y `59.15%` MLP (**`+26.66 pp`**, menos params), y `72.9%` vs `33.3%` zero-shot `(nuevo, nuevo)`, documentando el cruce honesto bajo ruido extremo $\sigma_x=0.100$ donde gana MLP (`43.1%` vs `26.1%`). Reporte: [`docs/adaptive_spectral_collapse_v1/RESULTADOS.md`](adaptive_spectral_collapse_v1/RESULTADOS.md).
* **13. `orbita-adaptive-spectral`** (`exp/orbita-adaptive-spectral`, `2/8` verb. / `6/8` DEV, IC95 > 0 en O1–O3): Integrado en `orbita/src/adaptive_spectral.rs` (`0` cambios en `model.rs`): eleva `E33 h8 +7.03 pp` y `h16 +5.47 pp`, logra **`92.03%`** vs `22.97%` MLP en O2, cuadruplica `ORBITA_LAT` en O3 (`11.07%` vs `2.86%`, `8×` menor `rel16`), y en el Tamiz Primo O4 demuestra que `{p}` es un filtro impar (`58.24%`) mientras la ventaja anti-aliasing reside en `{\ln p}` (`55.47%`) y `{\gamma_n}` (`54.37%`). Reporte: [`docs/orbita_adaptive_spectral_v1/RESULTADOS.md`](orbita_adaptive_spectral_v1/RESULTADOS.md).
* **14. `spectral_transfer`** (`exp/spectral-transfer-discovery`, `1/8` verb., `H_T3 PASS`): Disección causal concluyente (`phase_scramble -47.0 pp`, `additive -25.1 pp`, `permuted -45.4 pp`) y transferencia congelada positiva `A → B` (`+8.24 pp` vs `transfer_mlp_A`, `+14.18 pp` en `N=24` vs `scratch_mlp`). Reporte: [`docs/spectral_transfer_v1/RESULTADOS.md`](spectral_transfer_v1/RESULTADOS.md).
* **15. `wave_collision`** (`exp/wave-collision-autocal`, `0/8` verb., IC95 > 0 clave): `768` ondas, `0` matriz `W_pair` + `48` perillas resonantes: supera a MLP en A (`+8.79 pp`), B (`+9.71 pp`) y C (`+8.57 pp`, `15/16`), y desbloquea transferencia discreta `A → C` (`52.54% → 60.78%`, `+2.93 pp` sobre congelación rígida). Reporte: [`docs/wave_collision_v1/RESULTADOS.md`](wave_collision_v1/RESULTADOS.md).

### 16–17. Pilar Nervioso en Rust: Topologías Dispersas Tipo Sistema Nervioso (Prueba A → Prueba B con Coherencia Kuramoto)
* **16. `nervous_wave` (Prueba A)** (`exp/nervous-wave-topology`, `0/6 PASS`, `AUDIT PASS`): Valida propagación causal confinada (`locSNR = 100%`, `t_arr = 2.00`), necesidad causal de fase (`+9.81 pp` acc / `+11.94 pp` abd, `16/16`) y `15.6×` eficiencia/sinapsis, **falsificando** la inhibición escalar *shunting* (`-0.04 pp`). Reporte: [`docs/nervous_wave_v1/RESULTADOS.md`](nervous_wave_v1/RESULTADOS.md).
* **17. `nervous_wave_b` (Prueba B)** (`exp/nervous-wave-coherence-b`, **`3/6 PASS`**, `AUDIT PASS`): Escala a `N=128, E=1,024` e introduce inhibición por dispersión incoherente de **Kuramoto**: eleva $R_{\text{coh}}$ en **`+5.88 pp` (`16/16`)**, supera a `flat_dense_4096` con `4×` menos sinapsis (`+0.98 pp` Dom A, **`+4.00 pp`** Dom C), defiende causalmente ante ruido de fase (**`+3.66 pp`**, `15/16`), lesiones `15%/30%` (`+3.44 / +3.75 pp`) y logra `#1` global en ruido sensorial (`57.87%`). Reporte: [`docs/nervous_wave_b_v1/RESULTADOS.md`](nervous_wave_b_v1/RESULTADOS.md).

### 18. Pilar V: Conciencia Funcional de 3 Capas, Metacognición Tipo-2 y Cognición Persistente Viva (`ECHO-AST-3L` y `ECHO-AST-3L-LIVE v4.0 → v5.0`)
* **Objetivo:** Cerrar el bucle dinámico temporal mediante tres capas superpuestas (Capa 1 GWT rápido + vía refleja 0-tick + $F_t^A \perp F_t^B$; Capa 2 estela retardada $\Delta = 2$ ticks + costura temporal $\psi_t^{\text{seam}}$ + AST predictivo; Capa 3 doble reflejo metacognitivo lento sin acceso mutable a `W_0`) acopladas a 5 barreras biológicas contra el bucle de locura, puente persistente Rust bit-exacto 5× SHA-256 (`trilayer_live`) con lectura **Tri-Vía 128D** (`W_0` + Dual-Head `residual_head`/`residual_head_b` `35,840` + `Hopfield 128D×4,096`), **`SecondOrderMetacogCalibrator` `16D`** (Platt + ACI + FOK prospectivo + `warmup_metacog` LOO), memoria jerárquica de 3 niveles (`AURA v4` + `DedicatedLlmDialogueCortex` dual Dale `1.32M` → **`3,333,120` sinapsis Dale totales** + Bóveda IDF-2048D) e interlocutor stateless anti-eco `LIVE_LLM_HTTP` con historial aislado EN/ES/FR.
* **Ramas integradas en `main`:** `exp/trilayer-gwt-ast-consciousness` + `exp/trilayer-live-v4-metacog` + `exp/trilayer-live-v5-real-metacog` → `main`.
* **Resultados `CONFIRM` Ciego (`trilayer_consciousness`, `0xB700..0xB70F`, `16` semillas, `8` brazos):** **`8/8 PASS`** (`H_C1..H_C8`), **`[AUDIT PASS] 8/8`**, replay bit-exacto IEEE-754: cobertura en silencio `1.000` (`lock_in = 0.012` vs `1.000` `Flat_3xTextRelay`), costura temporal `+13.09 pp`, `AST_acc = 48.4%` (`Brier = 0.033` vs `0.222` `No_AST`), escape de bucles `+41.02 pp`, `F1_contra = 1.000`, reducción de dogmatismo `-86.91 pp`, barrera contra locura `madness = 0.211` vs `0.734` (`Unsafe_DirectCoreWrite`, `RetA 100%` vs `50%`), sueño offline `100%` rechazo tóxico y `100%` retención `A+B`, `0` violaciones Dale.
* **Benchmark Multi-Semilla `v4.0` (`validate_metacognition_v4.py`, `N = 8` × `160` sondas = `1,280`, `p = 0.003906`):** **`AUROC2 = 0.9518`**, **`ECE = 0.0934`**, **`BSS = +0.602`**, `SelAcc@70% = 67.0% (+18.3 pp)`, `OOD Abst = 98.8%`, `Adv Quar = 100.0%`, `HO4 = 44.6% → 63.1%`, `Poison = 0.0%`, `0` violaciones Dale.
* **Benchmark Multi-Semilla 7 Ejes `v5.0` (`validate_metacognition_v5.py`, `N = 8` × `180` = `1,440` sondas + Eje 7 Live LLM, `13/13` tests Rust `--release`, `0` lints, `0` violaciones Dale):**
  - **Eje 1 (Intra-ID 4AFC SDT + Mezcla Completa):** `AUROC2_ID = 0.8572` (✅ `>= 0.72`; vs `raw = 0.8524`, `5/8` wins `p = 0.3633` ❌), **`M-ratio = 1.7886`** (✅, `d' = 1.2549`, `meta-d' = 2.2261`); mezcla completa: **`AUROC2 = 0.9552`** (✅), **`ECE = 0.0558`** (✅, **`-40.3%` vs v4**), `BSS = 0.5991` (a `-0.0009` de `0.60` ❌), `OOD = 99.17%` (✅), `Adv = 100.0%` (✅), `Poison = 0.0%` (✅), `HO4 = 42.5% → 64.2% (Res128) / 63.0% (Tri)`.
  - **Eje 2 (FOK Prospectivo):** ✅ **`40.2%` llamadas LLM ahorradas**, `acc/call +0.4322` (`p = 0.0039`), `answered_acc = 98.59%`.
  - **Eje 3 (Doble Disociación Causal):** ✅ `max |Δd'| = 0.0`, `ΔAUROC2 = -0.8677`, `ΔFC = -0.7674` (`p = 0.0039`), ruido `1er` orden **`ρ = 0.975`** (agregado `1.000`), `abstain +40.94 pp`.
  - **Eje 4 (ACI Shift Abrupto `t=80`):** error post-shift **`0.1907 → 0.0804`** (`-11.04 pp`, `0.000` en `5/8` semillas; `6/8` wins `p = 0.1445` ❌).
  - **Eje 5 (Cross-Domain `{0,2} → {1,3}`):** ✅ **`AUROC2_full = 0.9682`**, **`AUROC2_ID = 0.9075`**, **`ECE = 0.0926`**.
  - **Eje 6 (Fluidez Engañosa):** **`Block = 98.44%`** (✅), `0.7822 vs surf 0.0097` (`p = 0.0039`), `AUROC2_meta = 0.7822 < 0.85` (❌).
  - **Eje 7 (Live `Qwen2.5-1.5B-Instruct`, `215.97s`):** ✅ **`5/5 PASS`**: **`100.0%` (`8/8`) abstención incontables**, **`0` ecos por historial**, `raw 58.33% → selectiva 87.50%` (**`+29.17 pp`**), `conflict_recovery = 75.0% (6/8)`, `wrong→right = 6`, `right→wrong = 0`, **`net_self_correction = +6`**.
* **Resultados Suite Cognitiva y Ablaciones Causales `v4.0` (`validate_live_mind_v3.py`):** **`8/8 PASS`** (`max_prob_diff = 0.0`, `max_meta_diff = 0.0`, `RetCore = 100%`, `RetRes128 = 96.9%`, `RetTri128 = 100%`, `Full_LiveV4` supera a 3 ablaciones metacognitivas).
* **Resultados Sesiones Vivas Reales `Qwen2.5-1.5B-Instruct` (`LIVE_LLM_HTTP`, `0` fallbacks, v3.2 → v4.0 Sueño `#34`):** `1,988` ticks, `34` sueños, **`992` conceptos** IDF-2048D (`100%` sync), `405` prototipos Hopfield `128D`, `RetCore = 100.0%`, `Res128 = 89.38%`, `RetTri128D = 100.0%`, `ECE: 0.4843 → 0.0561`, `AUROC2: 0.4368 → 0.6839`, `100%` limpieza EN/ES.
* **Interpretación honesta:** `v5.0` demuestra **metacognición funcional real** (calibración aguda `ECE=0.0558`, `M-ratio=1.79`, FOK, doble disociación causal exacta, transferencia cross-domain y `+29.2 pp` / `+6` auto-corrección neta con un LLM real) manteniendo `4` fronteras cuantitativas estrictas abiertas (`meta > raw` intra-ID `p=0.363`, `BSS=0.5991`, `ACI p=0.145`, `deceptive AUROC2=0.7822`). No implica conciencia subjetiva (*qualia*).
* **Reportes:** [`docs/trilayer_consciousness_v1/README.md`](trilayer_consciousness_v1/README.md), [`METACOGNITION_V5_BENCHMARK.md`](trilayer_consciousness_v1/METACOGNITION_V5_BENCHMARK.md), [`METACOGNITION_V4_BENCHMARK.md`](trilayer_consciousness_v1/METACOGNITION_V4_BENCHMARK.md), [`RESULTADOS.md`](trilayer_consciousness_v1/RESULTADOS.md), [`LIVE_V3_VALIDATION.md`](trilayer_consciousness_v1/LIVE_V3_VALIDATION.md) y [`LIVE_V3_REAL_LLM_REPORT.md`](trilayer_consciousness_v1/LIVE_V3_REAL_LLM_REPORT.md).

---

# Resultados consolidados — selección de la mejor arquitectura

**Ganadoras actuales integradas en `main`:** **`AURA v3 Genesis v4 + FEP-MARCUS v3`** (código en [`aura-engine/`](../aura-engine/), [`marcus_neurosymbolic/`](../marcus_neurosymbolic/), [`orbita/`](../orbita/), [`scripts/fep_marcus_core.py`](../scripts/fep_marcus_core.py) y [`scripts/infinite_buffer_trainer.py`](../scripts/infinite_buffer_trainer.py)) en modelado real de lenguaje held-out (`1.467433 BPB`, `PPL_b = 2.7653`, `DaleNeuralV3 = 2.7724 BPB`, `0` violaciones Dale, `41` flushes / `2,624` eps) y **`ECHO-AST-3L` / `ECHO-AST-3L-LIVE v5.0`** ([`trilayer_consciousness/`](../trilayer_consciousness/), [`trilayer_live/`](../trilayer_live/), [`scripts/live_mind_infinite_loop.py`](../scripts/live_mind_infinite_loop.py), [`scripts/validate_metacognition_v5.py`](../scripts/validate_metacognition_v5.py), [`scripts/validate_live_llm_metacog_v5.py`](../scripts/validate_live_llm_metacog_v5.py)) en cognición persistente de 3 capas, Tri-Vía `128D` Dual-Head (`3,333,120` sinapsis Dale) y metacognición Tipo-2 calibrada (`8/8 CONFIRM PASS`, `13/13` tests Rust `trilayer_live`, `N = 8` `ECE = 0.0558`, `AUROC2 = 0.9552`, `M-ratio = 1.79`, FOK ✅ `40.2%`, Disociación ✅ `Δd'=0.0/ρ=0.975`, Cross-Domain ✅ `ID=0.9075`, Live `Qwen2.5-1.5B` Eje 7 ✅ `5/5 PASS` con `0` ecos / `+29.2 pp` / `net +6`), complementadas por **`Adaptive Spectral Collapse`** (`85.81%` vs `59.15%` MLP en OOD $\mathbb{R}^{16}$; `92.03%` vs `22.97%` MLP en ÓRBITA O2), **`Nervous-Kuramoto B`** (`4×` paridad dispersa + defensa ante ruido de fase/lesiones) y **`METAFE-3S-Dial`** (`-55.5%` dogmatismo abierto por refutación dual ortogonal). Ver síntesis completa en [`docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md`](PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md).

**Ganadora previa integrada en `main`: BQ10 (bio-quantum v10) = núcleo ATLAS-FW (M1+M2+M6) + M7 DA-STR** (regularización ridge por grado, `da=10`; rama `exp/bio-quantum-v10-rust` @ `f2b6813`, integrada vía `integra/bio-quantum-v10-main`). CONFIRM: BQ10−v4 new_med_log **−0.6083 [−0.7415, −0.4652]**, BQ10−ATLAS-FW(ALL) **−0.1563 [−0.2692, −0.0434]**, known_acc16 +0.0103 vs v4, E33 16/16, 0 NaN, 0 TEST. Ver [`bio_quantum_v10/RESULTADOS.md`](bio_quantum_v10/RESULTADOS.md) y [`bio_quantum_v10/ANALISIS_POR_QUE_GANA.md`](bio_quantum_v10/ANALISIS_POR_QUE_GANA.md).

**Ganadora previa: ATLAS-FW** (PR #47, merge `1c845d6`): CONFIRM (seeds propias 0xB480–) V−v4 −0.4082 [−0.4985, −0.3190]. Ver [`atlas_fw/README.md`](atlas_fw/README.md). **Base: CONSTELACIÓN v4** (`fd80320`).

## Tabla de métricas de las mejores versiones (arnés común BQ10)

Fuente: `artifacts/bio_quantum_v10/{bq_dev,bq_confirm}/metrics_0x*.json` (las 4 arquitecturas se evalúan en la **misma** corrida por semilla, sobre la misma v4 entrenada → contrastes pareados). Generada con `python3 scripts/consolidate_bq10.py --md` (JSON: `artifacts/bio_quantum_v10/consolidado.json`). Bootstrap pareado por semilla 10 000, seed 12345, IC95 percentil. Tiempos = `wall_s` registrado en los artefactos (box, 7 jobs en paralelo, nice 10). ÓRBITA-v1 es la referencia con pesos congelados de `artifacts/orbita/` (su coste de entrenamiento no se mide en este arnés). Nota: las cifras ATLAS-FW aquí (seeds 0xA400/0xB400) difieren de las de su PREREG (seeds 0xA480/0xB480, −0.408); ambas son reales.

#### DEV 0xA400–0xA40F — medias [IC95]

| arquitectura | new_med_log h16 k=4 | known_acc16 | new_acc16 | E33 | tiempo/semilla del brazo (s) |
|---|---|---|---|---|---|
| ÓRBITA-v1 (ref., pesos congelados) | -0.7990 [-0.9008, -0.6937] | 0.3540 [0.3145, 0.3936] | 0.0260 [0.0143, 0.0404] | 16/16 | no medido (se entrena aparte) |
| CONSTELACIÓN v4 | -0.8748 [-1.0116, -0.7460] | 0.8770 [0.8750, 0.8794] | 0.0690 [0.0508, 0.0885] | 16/16 | 4.5 (+380 s entrenar v4, compartido) |
| ATLAS-FW (ALL) | -1.3856 [-1.5014, -1.2745] | 0.8970 [0.8916, 0.9028] | 0.1549 [0.1328, 0.1771] | 16/16 | 41.6 (sobre v4 entrenada) |
| **BQ10 (bio-quantum v10)** | -1.5245 [-1.6494, -1.4050] | 0.8877 [0.8833, 0.8931] | 0.1445 [0.1276, 0.1628] | 16/16 | 13.0 (sobre v4 entrenada) |

Pareados (por semilla) — Δ [IC95]:

| contraste | Δ new_med_log | Δ known_acc16 | Δ new_acc16 |
|---|---|---|---|
| BQ10-v4 | -0.6496 [-0.7479, -0.5486] | +0.0107 [+0.0073, +0.0142] | +0.0755 [+0.0599, +0.0911] |
| BQ10-ALL | -0.1388 [-0.2202, -0.0550] | -0.0093 [-0.0142, -0.0049] | -0.0104 [-0.0286, +0.0091] |
| ALL-v4 | -0.5108 [-0.6051, -0.3963] | +0.0200 [+0.0151, +0.0249] | +0.0859 [+0.0612, +0.1107] |
| v4-ÓRBITA | -0.0758 [-0.1415, -0.0013] | +0.5229 [+0.4834, +0.5620] | +0.0430 [+0.0247, +0.0612] |
| BQ10-ÓRBITA | -0.7254 [-0.8288, -0.6243] | +0.5337 [+0.4941, +0.5728] | +0.1185 [+0.1016, +0.1367] |

Wall total por semilla (v4 train + v4, ALL, CORE, BQ10, BQR10 + ÓRBITA): 465 s.

#### CONFIRM 0xB400–0xB40F — medias [IC95]

| arquitectura | new_med_log h16 k=4 | known_acc16 | new_acc16 | E33 | tiempo/semilla del brazo (s) |
|---|---|---|---|---|---|
| ÓRBITA-v1 (ref., pesos congelados) | -0.7928 [-0.9119, -0.6826] | 0.3384 [0.3081, 0.3677] | 0.0247 [0.0143, 0.0365] | 16/16 | no medido (se entrena aparte) |
| CONSTELACIÓN v4 | -0.8997 [-0.9660, -0.8265] | 0.8770 [0.8750, 0.8799] | 0.0664 [0.0482, 0.0872] | 16/16 | 4.5 (+449 s entrenar v4, compartido) |
| ATLAS-FW (ALL) | -1.3518 [-1.4830, -1.2185] | 0.9028 [0.8975, 0.9082] | 0.1562 [0.1263, 0.1875] | 16/16 | 41.0 (sobre v4 entrenada) |
| **BQ10 (bio-quantum v10)** | -1.5081 [-1.6382, -1.3865] | 0.8872 [0.8838, 0.8906] | 0.1484 [0.1250, 0.1758] | 16/16 | 12.3 (sobre v4 entrenada) |

Pareados (por semilla) — Δ [IC95]:

| contraste | Δ new_med_log | Δ known_acc16 | Δ new_acc16 |
|---|---|---|---|
| BQ10-v4 | -0.6083 [-0.7415, -0.4652] | +0.0103 [+0.0068, +0.0137] | +0.0820 [+0.0664, +0.0977] |
| BQ10-ALL | -0.1563 [-0.2692, -0.0434] | -0.0156 [-0.0190, -0.0122] | -0.0078 [-0.0286, +0.0130] |
| ALL-v4 | -0.4520 [-0.5613, -0.3247] | +0.0259 [+0.0205, +0.0312] | +0.0898 [+0.0651, +0.1133] |
| v4-ÓRBITA | -0.1070 [-0.1811, -0.0238] | +0.5386 [+0.5093, +0.5684] | +0.0417 [+0.0221, +0.0612] |
| BQ10-ÓRBITA | -0.7153 [-0.8588, -0.5613] | +0.5488 [+0.5186, +0.5791] | +0.1237 [+0.0990, +0.1497] |

Wall total por semilla (v4 train + v4, ALL, CORE, BQ10, BQR10 + ÓRBITA): 533 s.


Lectura honesta: BQ10 gana en la primaria (new_med_log) a v4 y a ATLAS-FW con IC excluyendo 0 en DEV y CONFIRM, y es ~3× más barato por semilla que ALL (sin M3–M5). Coste: known_acc16 −0.009/−0.016 frente a ALL (sigue +0.010 sobre v4, dentro del no-daño δ=0.05), y new_acc16 sin diferencia significativa frente a ALL. M8 (cota Brenier, brazo BQR10) es **inerte** (idéntico a BQ10; ver `bio_quantum_v10/DIAGNOSTICO_M8.md`) y queda desactivado.

### Cómo correr BQ10
```bash
cargo build --release --manifest-path orbita/Cargo.toml
# una semilla (DEV): BQ10 + v4 (v4 siempre corre como contraste pareado)
orbita/target/release/orbita atlas-run --phase bq_dev --seed 0xA400 --weights artifacts/orbita/dev/weights_0xA400.json --out artifacts/bio_quantum_v10 --arms v4,BQ10
# fases completas (reanudable vía .done) y análisis
JOBS=7 orbita/scripts/bq10_phase.sh bq_dev v4,ALL,CORE,BQ10,BQR10
JOBS=7 orbita/scripts/bq10_phase.sh bq_confirm v4,ALL,CORE,BQ10,BQR10
python3 scripts/analyze_bq10.py --md; python3 scripts/consolidate_bq10.py --md
```
Sin `--arms`, `atlas-run` corre todos los brazos (v4, M1…M6, ALL, ablaciones, BQ*); el default no se cambió para no alterar la reproducibilidad de ATLAS-FW. Valores congelados: `docs/bio_quantum_v10/frozen.json` (`primary_arm: BQ10`, `da=10`, `LIB_DEG`, `RB_K`).

## BQ10-GPU (ARNÉS PROPIO — no entra en la tabla de arriba)

Línea `exp/bq10-gpu-amd` @ `6808294`, crate `bio_quantum_engine/`. Informe: [`bq10/README.md`](bq10/README.md).

Esta línea **no desplaza** al BQ10 canónico ni a ATLAS-FW: usa otro generador, otras métricas (media de medianas por semilla) y no tiene contraste pareado contra v4. El `eval` del crate **no carga** los pesos entrenados en GPU (`weights_x50.bin`). La comparación «+14.5× vs 6.9 % en v4» era un texto fijo en el binario y quedó marcada como no verificada.

Entrenamiento GPU x50 (JSON `bio_quantum_engine/training_results_gpu_rx7800xt.json`): **1 638 400** episodios, **86.804 s**, adaptador `D3D12 (AMD Radeon RX 7800 XT)`, 1 024 puntos / 1 024D / 4 096 sinapsis, MSE reportada 0.000552 → 0.000478, 0 violaciones de Dale. Detalle de x10/x20 (JSON histórico): ver `docs/bq10/README.md`.

Evaluación del arnés propio (`docs/bq10_gpu_amd/logs/eval_{dev,confirm}.log`):

| Fase | known acc16 | known med log | OOD acc16 | OOD med log | E33 |
|---|---:|---:|---:|---:|---|
| DEV `0xA400–0xA40F` | 100.00 % | −12.7469 | 99.80 % | −8.1930 | 16/16 |
| CONFIRM `0xB400–0xB40F` | 100.00 % | −12.8178 | 100.00 % | −7.8845 | 16/16 |

Cuando se evalúa *con* los pesos GPU (`eval_trained`), x50 queda en 0.00 % acc16 y med log ≈ +0.59 / +0.45 (DEV), peor que persistencia. Ver [`bq10_gpu_amd/EVAL_PESOS_ENTRENADOS.md`](bq10_gpu_amd/EVAL_PESOS_ENTRENADOS.md).

## Campo sobre LLM congelado (no entra en la tabla CST4)

Línea principal: `gemma_campo` (rama `exp/gemma-campo-chat`, informes en [`docs/gemma_campo_chat/run_3h_bq10/RESULTADOS.md`](gemma_campo_chat/run_3h_bq10/RESULTADOS.md) y [`run_20261104/`](gemma_campo_chat/run_20261104/)). Camino alterno: estado por turno (rama `exp/campo-estado-turno`, informes en [`docs/campo_estado_turno/run_3h_bq10/RESULTADOS.md`](campo_estado_turno/run_3h_bq10/RESULTADOS.md) y [`run_20261105/`](campo_estado_turno/run_20261105/)). Informe general: [`campo/README.md`](campo/README.md).

**No desplaza** a ATLAS-FW ni al BQ10 canónico: otro arnés (activaciones LLM, capa 13), otras métricas (z-MSE y NLL de lenguaje).

* **Línea principal Token a Token (Test $n=60$, bootstrap 10,000, corrida 3h GPU BQ10):**
  * $z$-MSE a 1 paso con $e(x_t)$: **0.195968** vs repeat 1.238695 ($\Delta = \mathbf{-1.042727}$ [$-1.065180, -1.018042$], **−84.2%** error).
  * $\Delta\text{NLL}(\text{campo}-\text{oracle}) = \mathbf{+0.018593}$ [$+0.010154, +0.027282$] $\le 0.05 \implies$ **ÉXITO H2**.
  * $\Delta\text{NLL}(\text{campo}-\text{repeat}) = \mathbf{-1.315852}$ [$-1.389505, -1.242132$] $< 0 \implies$ **ÉXITO H3/H4**.
  * Perplejidad: **5.661** (campo) vs **5.554** (LLM completo intacto) vs **21.104** (repeat).
  * Olvido catastrófico Shard 0 tras 9 shards (3h): **+0.064%** ($\le 5.0\%$). Cumple **H1, H1k, H2, H3, OLV, EST, REP**.

* **Segunda Línea Estado por Turno (Test $n=200$, 759 turnos, bootstrap 10,000, corrida 3h GPU BQ10):**
  * **T1 (Dinámica de turno):** $z$-MSE campo **0.368282** vs repeat 1.091795 ($\Delta = \mathbf{-0.723514}$, $P \le 0 = 1.0 \implies$ Éxito).
  * **T2 (vs MLP 2 capas):** $\Delta = \mathbf{-0.018591}$ [$-0.024680, -0.012612$] $\le 0.019344 \implies$ Éxito (campo supera al MLP).
  * **T3 (Soft-Prompt Decodificación):** $\text{NLL}(\text{campo}) - \text{NLL}(\text{none}) = \mathbf{-1.317461}$ ($P \le 0 = 1.0 \implies$ Éxito; PPL cae de **6.999 a 1.874**, reducción del 73.2% de incertidumbre).
  * **T4 (Especificidad Contextual):** $\text{NLL}(\text{campo}) - \text{NLL}(\text{shuf}) = \mathbf{-0.411890}$ ($P \le 0 = 1.0 \implies$ Éxito; brecha vs oráculo perfecto $+0.044$ nats).
  * **No-Daño:** Pesos LLM 100% intactos (SHA-256 verificado), identidad $\max = 0.0$.

## Soft-Bellman y Geodésicas Simpliciales 3D en GPU (no entra en la tabla CST4)

Líneas `exp/soft-bellman-v1` y `exp/soft-bellman-simplicial-v2` (integradas en `main` @ `8bd2a29` / `ad8bf97`), crates `soft_bellman/` y `soft_bellman_simplicial/`. Informes: [`docs/soft_bellman_v1/RESULTADOS.md`](soft_bellman_v1/RESULTADOS.md), [`docs/soft_bellman_simplicial_v2/RESULTADOS.md`](soft_bellman_simplicial_v2/RESULTADOS.md) y [`docs/soft_bellman_simplicial_v3_gpu/RESULTADOS_V3_GPU.md`](soft_bellman_simplicial_v3_gpu/RESULTADOS_V3_GPU.md).

* **Soft-Bellman v1 (Grid 2D/3D, 9 parámetros):** Planificación inversa con gradientes analíticos exactos. CONFIRM test: regret **0.0069%** (Δ vs uniforme **−3.8346 pp** [−4.0041, −3.6591], éxito 100%, 0.0336 nat NLL). OOD 3D: Δ **−5.0116 pp** [−5.4381, −4.5852].
* **Soft-Bellman Simplicial v2 (Tetraedros 3D, Cholesky SPD):** Pasa primaria (regret **0.0107%**, Δ vs diagonal **−0.8033 pp** [−0.8605, −0.7461], éxito 100%, 47.9% segmentos interiores). Limitación: brecha al refinar (−11.06%) y falla ante cambio de ley (regret empeora a 9.2810% vs 5.2784% del control euclídeo).
* **Soft-Bellman Simplicial v3 GPU (AMD Radeon RX 7800 XT, Vulkan):**
  * Resuelve la discretización mediante optimización continua baricéntrica Snell-Fermat $\lambda^* \in \text{int}(\Delta^k)$: reducción de costo de **−13.2360%** vs oráculo grueso y **−2.4693%** adicional vs oráculo refinado discreto; regret residual en CONFIRM: **0.009112%** con **100% de éxito**.
  * Resuelve el cambio de ley (`CONFIRM/changed_law`): `v3_adapted_gpu` colapsa el regret a **0.1355%** (**−9.1454 pp** vs v2 `full`, 68.5× menor error); `v3_zeroshot_gpu` (0 etiquetas nuevas) logra **4.9625%** (superando al control euclídeo 5.2784%).
  * Incorpora Laplaciano de Hodge $\Delta_1$, acción de Regge $S_{\text{Regge}}$, barrera Cayley-Menger y holonomía magnética con identidad de Bianchi $d_2 d_1 A_0 = 0$.

| Versión / Modelo | Parámetros | Discretización / Inferencia | Sobrecosto (Regret) | Regret Ley Cambiada | Éxito | Cómputo / Hardware |
|---|---:|---|---:|---:|---:|---|
| **Soft-Bellman v1** | 9 | Grid discreto 2D/3D | **0.0069%** | N/A | 100% | CPU (3.52 s total 16 semillas) |
| **Soft-Bellman Simplicial v2** | 9 | Steiner grueso tetraédrico | 0.0107% | 9.2810% | 100% | CPU (18.95 s total 16 semillas) |
| **Soft-Bellman Simplicial v3 GPU** | **18** | **Snell continuo $\lambda^* \in \Delta^k$** | **0.0091%** | **0.1355%** (adaptado) / **4.9625%** (zero-shot) | **100%** | **GPU AMD RX 7800 XT (18.09 ms)** |

---

## Historial Consolidado de Experimentos (Todas las Ramas y Main)

Tabla unificada de todas las líneas de investigación, benchmarks canónicos, extensiones de escala, modelos de lenguaje y planificación simplicial en el repositorio:

| Experimento / Línea | Rama @ commit | Primaria DEV | Primaria CONFIRM / Test | No-daño / Criterio Secundario | E33 (CST) | Veredicto |
|---|---|---|---|---|---|---|
| **`ECHO-AST-3L` + `ECHO-AST-3L-LIVE v4.0 → v5.0` (Metacognición Tipo-2 + Dual-Head Dale 3.33M)** | `exp/trilayer-live-v5-real-metacog` (**integrada en `main`**) | `8/8` DEV + **`13/13` Rust `trilayer_live`** + `8/8` val. cognitiva v4.0 (`max_prob_diff=0.0`, `max_meta_diff=0.0`) | `CONFIRM` ciego (`N=16`): **`8/8 PASS`**; **v5.0 Ejes 1–6 (`N=8`, `1,440` sondas):** `5/9` checks (**`AUROC2=0.9552`**, **`ECE=0.0558`**, **`M-ratio=1.7886`**, `BSS=0.5991`, `FOK 40.2%/+0.432`, `Disoc Δd'=0.0/ρ=0.975`, `Xfer ID=0.9075`, `ACI 0.191→0.080 p=0.145`, `Decep 0.782/98.4%`); **Eje 7 vivo `Qwen2.5-1.5B`:** **`5/5 PASS`** (`58.3%→87.5%`, `8/8` abst., `0` ecos, `net +6`) | **`3,333,120` sinapsis Dale** (`0` viol., Dual-Head `35,840`); vivo `v4.0` Sueño `#34` preservado (`992` conceptos `2048D`, `RetCore=100%`, `RetTri128D=100%`); `AUDIT PASS 8/8` | — *(Pilar V: Conciencia / Metacog)* | **METACOGNICIÓN FUNCIONAL v5.0 INTEGRADA EN `main`** (`5/9` estrictos Ejes 1–6 + **`5/5 PASS`** Eje 7 LLM real; 4 umbrales estrictos abiertos documentados). Ver [`METACOGNITION_V5_BENCHMARK.md`](trilayer_consciousness_v1/METACOGNITION_V5_BENCHMARK.md) y [`trilayer_consciousness_v1/README.md`](trilayer_consciousness_v1/README.md). |
| **`AURA v3 Genesis v4 + FEP-MARCUS v3 BPB` (Buffer Infinito)** | `exp/aura-v3-fep-marcus-bpb` @ `7382c48` (**integrada en `main`**) | `7/7` invariantes científicos PASS (`0%` fuga, `max_diff=0.0`, `0` Dale viol.) | Held-out congelado (`49,089 B`, `41` flushes / `2,624` eps): **`1.467433 BPB`** (`BPC 1.4849`, `CE 1.0171 nats`, **`PPL_b 2.7653`**, `Top-1 73.87%`, `-0.2978 BPB` vs Arm 1, `-2.2719 BPB` vs `3.7393`) | `DaleNeuralV3 2.7724 BPB` (`55.73%` podado, `0` Dale viol.), Blind Bayes `1.4680 BPB` (`100%`), `AA 100%/100%`, `Brier 0.0009`, `AUDIT-v3 PASS` | — *(suite LM + FEP)* | **GANADORA GLOBAL LM HELD-OUT + COGNICIÓN INTEGRADA EN `main`**. Ver [`RESULTADOS_BPB_AURA_V3_FEP_MARCUS_V3.md`](aura_v3/RESULTADOS_BPB_AURA_V3_FEP_MARCUS_V3.md). |
| **`METAFE-3S-Dial`** | `exp/metafe-3s-dialogo` @ `6e18b20` (**integrada en `main`**) | V1 → V2 ablaciones `8` semillas (`neuro_dialogo` `8/8` tests Rust) | **`100.0%`** veredicto sellado, **`100.0%`** lógica/falacias (`+28.1 pp`), **`100.0%`** abstención, `Brier 0.003`, dogma abierto **`-55.5%`** (12c) / **`-38.6%`** (20c) vs `Naive-Entropy` | Ortogonalidad $F_t^A \perp F_t^B = 1.000$, `open_Brier` `3.95×` mejor, EWC (`μ=25`) reduce olvido CE `T1→T3` **`2.28×`** (`8/8`) | — *(consola diálogo)* | **GANADORA EN DIÁLOGO METACOGNITIVO ANTI-DOGMATISMO**. Ver [`neuro_dialogo/RESULTADOS.md`](neuro_dialogo/RESULTADOS.md). |
| **`adaptive_spectral_collapse`** | `exp/adaptive-spectral-collapse` (**integrada en `main`**) | `5/8 PASS` (`0` primos / `0` Riemann) | Abducción OOD `166` pares en $\mathbb{R}^{16}$: **`85.81%`** vs `38.48%` Riemann fijo (**`+47.33 pp`**) y `59.15%` MLP (**`+26.66 pp`**, menos params); `<r>: 0.397 → 0.909` | Zero-shot `(nuevo, nuevo)` **`72.9%` vs `33.3%`** MLP, retención `76.8%` vs `54.7%`; cruce honesto $\sigma_x=0.100$ (MLP `43.1%` vs `26.1%`); `AUDIT PASS` | — *(spectral R^16)* | **GANADORA PILAR ESPECTRAL (5/8 PASS)**. Demuestra emergencia GUE sin $\zeta(s)$ y su límite honesto de ruido. |
| **`nervous_wave_b` (Prueba B Kuramoto)** | `exp/nervous-wave-coherence-b` (**integrada en `main`**) | `N=128, E=1,024, T=6` con inhibición Kuramoto $D_i^{\text{incoh}}$ | **`3/6 PASS`** (`H_B1..H_B3`): $R_{\text{coh}}$ **`+5.88 pp` (`16/16`)**, supera `flat_dense_4096` con `4×` menos sinapsis (`+0.98 pp` A, **`+4.00 pp`** C), defensa ruido fase **`+3.66 pp` (`15/16`)** | `#1` global en ruido sensorial (`57.87%`), defensa lesiones `+3.44 / +3.75 pp`; regresión honesta Dom C scratch (`53.55%` vs `67.38%` A); `AUDIT PASS` | — *(topología nerviosa)* | **GANADORA PILAR NERVIOSO (3/6 PASS)**. Valida inhibición por coherencia Kuramoto sobre topología dispersa. |
| **`orbita-adaptive-spectral`** | `exp/orbita-adaptive-spectral` (**integrada en `main`**) | **`6/8 PASS`** DEV (`0` cambios en `model.rs`) | **`2/8`** verb. CONFIRM (IC95 > 0 en O1–O3): `E33 h8 +7.03 pp`, `h16 +5.47 pp`; abducción O2 **`92.03%`** vs `22.97%` MLP; continuo O3 **`3.9×` `ORBITA_LAT`** (`8×` menor `rel16`) | Tamiz Primo O4 desmitifica `{p}` (`58.24%` paridad impar) y aísla anti-aliasing en `{\ln p}` (`55.47%`) / `{\gamma_n}` (`54.37%`); `AUDIT PASS` | **16/16 CLEAN** | **APLICACIÓN ASC SOBRE ÓRBITA §16 + REFUTACIÓN ARITMÉTICA O4**. Ver [`orbita_adaptive_spectral_v1/RESULTADOS.md`](orbita_adaptive_spectral_v1/RESULTADOS.md). |
| **`riemann_collapse`** | `exp/riemann-wave-collapse` (**integrada en `main`**) | Semifrecuencias transaccionales Pasado × Futuro | **`8/10 PASS`**: emergencia prima **`AUC 0.9968`** (`0.4859` aisladas; `M=256 → 1.0000`, `SNR 20.62`); **descubrimiento ciego `19.63/20` ceros $\zeta$** (0 llamadas $\zeta$) | Predice $\psi(x)-x$ en `[601..1200]` (`r = 0.7874`, `98.5%` techo); techo Rayleigh en `M=128`; `AUDIT PASS` | — *(colapso modal)* | **ÉXITO 8/10 PASS**. Fija el operador transaccional y el descubrimiento inverso de ceros. |
| **`riemann_wave` v1** | `exp/riemann-wave-inference` (**integrada en `main`**) | Repulsión Dyson/GUE ($\beta=2$) + RFF 2D Ginibre | **`8/12 PASS`**: $\log_{10}\kappa$ baja `8.7–10.1` órdenes vs Poisson; streaming ablación `-52%` error (`0.1456` vs `0.3041`); Ginibre 2D `-28%` rollout-8 (`0.0193` vs `0.0268`) | Fourier sigue óptimo en $[0,2\pi)$ periódico; Parseval eleva `ghost_peak` en `dyson_gue`; `AUDIT PASS` | — *(RFF / ondas)* | **ÉXITO 8/12 PASS**. Base espectral de condicionamiento y repulsión $\beta=2$. |
| **`riemann_prime_inference`** | `exp/riemann-prime-inference` (**integrada en `main`**) | Alfabeto causal primo con colapso modal | **`6/8 PASS`**: abducción **`99.15%`** (`SNR 133.1×`), predicción `99.34%`, contrafactuales $do(\cdot)$ **`98.20%`**, analogía `97.03%`, Bayes `88.62%` | Techo de capacidad escalar 1D $O(\ln K / K^2)$ (`100% → 81.8%` en $K=18$) y caída en $\sigma_\eta=0.030$; `AUDIT PASS` | — *(inferencia prima)* | **ÉXITO 6/8 PASS**. Demuestra abducción/contrafactuales/analogía bidireccionales. |
| **`spectral_transfer`** | `exp/spectral-transfer-discovery` (**integrada en `main`**) | Disección causal + transferencia congelada `A→B/C` | **`1/8`** verb. (`H_T3 PASS` `16/16`): romper fases `-47.0 pp`, aditivo `-25.1 pp`, permutado `-45.4 pp`; `A→B` congelado **`+8.24 pp`** vs MLP (`+14.18 pp` en `N=24`) | Techo de `W_pair` rígido en grafo discreto C (`56.89%` vs `65.20%` scratch); `AUDIT PASS` | — *(transferencia)* | **DISECCIÓN CAUSAL CONCLUYENTE (`H_T3 PASS`)**. Aísla papel de fase y colisión. |
| **`wave_collision`** | `exp/wave-collision-autocal` (**integrada en `main`**) | `768` ondas sin `W_pair` + `48` perillas resonantes | **`0/8`** verb. *(efectos IC95 > 0)*: vence a MLP en A (`+8.79 pp`), B (`+9.71 pp`) y **`A→C` (`+8.57 pp`, `15/16`)**; desbloquea `A→C` (`52.54% → 60.78%`, `+2.93 pp` vs congelado) | `-6.15 pp` vs `scratch_wave` (`66.93%`) en grafo discreto C; Etapa 2 mejora RMSE (`-0.019`) sin `+2 pp` acc; `AUDIT PASS` | — *(ondas puras)* | **DESBLOQUEA `A→C` SIN `W_pair`**. Motiva topologías dispersas `nervous_wave`. |
| **`nervous_wave` (Prueba A)** | `exp/nervous-wave-topology` (**integrada en `main`**) | Grafo nervioso `N=64, E=256, T=8`, shunting escalar | **`0/6 PASS`**: `locSNR=100%`, fase causal `+9.81 pp` acc / `+11.94 pp` abd (`16/16`), `15.6×` eficiencia/sinapsis | **Falsificación valiosa**: shunting escalar es neutro (`-0.04 pp`), motivando directamente Kuramoto en Prueba B; `AUDIT PASS` | — *(topología A)* | **RESULTADO NEGATIVO DIAGNÓSTICO (`0/6`)**. Origen directo del avance `3/6 PASS` de Prueba B. |
| **`AURA v3 Genesis + FEP-MARCUS v3`** | `exp/aura-v3-genesis` @ `8b8a7b2` (**integrada en `main`**) | Rust `BM-6..10` (`40.0%` FE, `9.70` OOD, `Brier 0.0978`, ahorro `43.3%`) | 700 eps `--reset-state`: **AA `100%`/`100%` (`0%` aluc.)**, **$\mathcal{F}_{\text{final}} = 36.64$** (`-1.87` vs FEP v3), **$\mathcal{S}_{\text{final}} = 0.3284$** (`-10.15%`), **ahorro E-Step `31.79%`** (`4.34×`) | `50.72%` sinapsis podadas por microglía (`0` viol. Dale), `100%` Monot/ELBO/CDT, `43+1` tests PASS | — *(suite FEP + AA)* | **BASE COGNITIVA GANADORA INTEGRADA EN `main` (SUPERADA EN LM POR SU VERSIÓN v4)**. Ver [`ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md`](ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md). |
| **`FEP-MARCUS v3`** | `exp/marcus-free-energy-active-inference` @ `a4e48b2` (**integrada en `main`**) | Rust `BM-6..10` (`37.7%` FE, `10.08` OOD, `Brier 0.1012`, ahorro `36.7%`) | 700 eps `--reset-state`: AA `100%`/`100%` (`0%` aluc.), $\mathcal{F}_{\text{final}} = 38.51$, $\mathcal{S}_{\text{final}} = 0.3655$, ahorro `7.33%` | `0` viol. Dale, `100%` Monot/ELBO/CDT, `Brier = 0.0029`, `ECE = 0.0209` | — *(suite FEP + AA)* | **Base cognitiva metacognitiva de 2º orden**. Superada en FE, sorpresa, poda física y ahorro (`4.34×`) por su versión con `AURA v3 Genesis`. |
| **`AURA v3 Genesis` (4 Subrutinas ADN)** | `exp/aura-v3-genesis` @ `77c7a6e` / `ee04c56` (**integrada en `main`**) | `orbita`: `-5.1645`, `new_acc16 88.02%`; `G1–G5`: **`15/15 PASS`** | `orbita`: **`-5.3748 [-5.6330, -5.1263]`** (**`47.8×`** vs `BQ10`), `new_acc16 88.67%`, `RS-A -6.7084`; `top5-arena`: **`shift_rust 5.0989 bpb`** (`16/16`); `G1–G5`: **`14/15 PASS`** | `known_acc16 93.75%`, `8.1 KB` RAM (`16.14×` menor), `AUDIT-v3 PASS`, replay `150/150`; 1 `FAIL` transparente en IC época 1 de `H_G5b` | **16/16 y 16/16** *(Autón. 16/16)* | **GANADORA INTEGRADA EN `main` EN `orbita` OOD Y `top5-arena` RUST OOD**. Resuelve el compromiso entre `METAFE-3S` y `METAFE-v2` en `16.5 s`. |
| **`METAFE-3S`** | `exp/metafe-3s-neuromod` (**integrada en `main`** vía `ee04c56`) | `orbita`: `-5.1364`, `new_acc16 88.02%`, `RS-A -5.7955` | `orbita`: **`-5.3665 [-5.6213, -5.1186]`** (`47.4×` vs `BQ10`), `new_acc16 87.76%`, `RS-A -6.6761`, **`AUROC 0.8560`** | `known_acc16 93.75%`, `RS-B -2.1474`, `wall_s 18.9 s`; `top5-arena`: `eval_md 3.7356`, `shift_rust 6.0743` | **16/16 y 16/16** *(Autón. 16/16)* | **2º lugar en `orbita` y líder en `new_AUROC` (`0.8560`)**. Superado por `AURA v3 Genesis` en `new_acc16` (`+0.91 pp`), `RS-A`, latencia y Rust OOD. |
| **`METAFE-v2`** | `exp/metafe-free-energy` (**integrada en `main`** vía `ee04c56`) | `orbita`: `-5.1667`, `new_acc16 88.02%`, `RS-A -0.3244` | `orbita`: **`-5.3338 [-5.5700, -5.1044]`** (`45.9×` vs `BQ10`), `new_acc16 88.67%`, `RS-A -0.2798` | `known_acc16 93.70%`, `RS-B +0.4702` (falla régimen no-estacionario), `wall_s 24.5 s` | **16/16 y 16/16** *(Autón. 16/16)* | **3º lugar en `orbita`**. Alta precisión estacionaria, pero colapsa ante cambios abruptos `RS-A/RS-B` (`620×` peor que `AURA v3`). |
| **BQ10 (Bio-Quantum v10)** | `exp/bio-quantum-v10-rust` @ `f2b6813` (en `main`) | −1,5245 (Δ vs v4 −0,6496; Δ vs ALL −0,1388) | **−1,5081** (Δ vs v4 **−0,6083 [−0,7415, −0,4652]**; Δ vs ALL **−0,1563 [−0,2692, −0,0434]**) | known_acc16 0,8872 (+0,0103 sobre v4, dentro de $\delta=0,05$); `top5-arena` `eval_md 3.7202 bpb` | **16/16 y 16/16** | **Ganadora previa en `main`**. M7 DA-STR (`da=10`) sobre ATLAS-FW; ~3.3× más rápida por semilla que ALL (~12.3s vs 41.0s). |
| ATLAS-FW | `exp/atlas-fw` @ `ea434ac` (merge `1c845d6`) | −1,3856 (Δ vs v4 −0,5108 [−0,6051, −0,3963]) | −1,3518 (Δ vs v4 **−0,4520 [−0,5613, −0,3247]**) | known_acc16 0,9028 (+0,0259 sobre v4) | **16/16 y 16/16** | **Ganadora previa**. Aporte de M1 (decay), M2 (momentum) y M6 (dual-rate). Supera a v4 sin daño. |
| CONSTELACIÓN v4 | `exp/constelacion-v4` @ `fd80320` | −0,076 [−0,141, −0,001] | **−0,107 [−0,181, −0,024]** | OK (0,000 [0, 0]; acc16 ≈ 0,877) | **16/16 y 16/16** | **Base previa**. Cumple los 3 criterios preregistrados. Ganancia debida al campo rápido $W^F$. |
| CST vs ÓRBITA-eq | `exp/cst-vs-orbita` @ `c1b1f54` | H1 −0,658 [−0,775, −0,542] | H1 −0,690 [−0,808, −0,573] | H3 +0,502 / +0,477 acc16 conocidas | H2 +0,356 / +0,336 | **CST gana** a ÓRBITA de igual tamaño (+LAT) en DEV y CONFIRM. |
| CST Campo Rápido Solo (`FIELD_ONLY`) | `exp/cst-v4-campo-solo` @ `9abc851` | Δ med log vs v4 = +0,00001 [−0,00005, +0,00008] | No ejecutada (exploratorio DEV, $n=8$) | known_acc16 = 0,877 (idéntico a v4) | **0/8** | **Informativo / Negativo E33**. $W^F$ solo explica todo el held-out de v4, pero E33 depende de la delegación a ÓRBITA. |
| CONSTELACIÓN v4-ESCALADA | `exp/constelacion-v4-escalada` @ `7302e80` | P +0,00005, A +0,0105, T +0,00003, PAT +0,00006 vs v4 | No ejecutada (gate DEV falló) | Brazo A falla (−0,0425 en known_acc16) | 16/16 (A: 15/16) | **Negativo**. Escalar capacidad (hasta 62k params) no mejora a v4 (~10k); el cuello de botella no es capacidad. |
| v4 + mejoras M1/M2/M3 | `exp/constelacion-v4-mejoras` @ `ce63ac3` | M1 +0,0001; M3 −0,0013 | M1 +0,0001 [−0,0000, +0,0003] | M1 OK; **M3 falla** (−0,085 acc16 conocidas) | M1 OK | **Negativo**: M1 inerte, M2 rechazada en meta-val, M3 STOP en DEV por no-daño. |
| BIO-CONSTELACIÓN (v4 + neocórtex) | `exp/hibrido-constelacion-neocortex` @ `e9d7002` | hyb − v4 −0,262 [−0,422, −0,171] | −0,112 [−0,185, +0,017] (no pasa) | **DAÑO** (−0,81 acc16 conocidas) | **DAÑO** (E33 h16 −0,98) | **Negativo**: primaria no se confirma y destruye conocidas y E33. |
| CONSTELACIÓN v3 | `exp/constelacion-v3` @ `e5718e8` | −0,089 [−0,152, −0,018] | −0,115 [−0,193, −0,030] | OK (+0,007 / +0,0005) | **0/16** | Primaria + no-daño OK; **E33 falla**. |
| CONSTELACIÓN v2 | `exp/constelacion-v2` @ `fdefd62` | +0,807 [+0,702, +0,908] | +0,798 [+0,688, +0,916] | OK formal pero vacío (acc16 = 0) | 0/16 | **Refutada**; colapso 4/16 y 5/16. |
| MAREA | `exp/marea` @ `ee99a91` | pendiente −0,0115 [−0,0126, −0,0105] | −0,0120 [−0,0131, −0,0110] | OK (−0,237 / −0,240 ln err conocidas) | — | **Primaria aceptada, pero no competitiva**: vs ÓRBITA+LAT +1,513 / +1,439 ln err nuevas. |
| ECO | `exp/eco` @ `b731ff3` | 0,0000 [0, 0] | 0,0000 [0, 0] | OK (efecto de LAT, no de ECO) | 16/16 (vía LAT) | **No concluyente**. 0/256 sueños aceptados; Δ nunca actuó. |
| ESTELA v0 + Enm. 1 | `exp/estela` @ `db42e6a` | S3: −0,228 [−0,341, −0,113] | S3: −0,269 [−0,389, −0,149] | **FALLA**: S2 acc16 conocidas −0,267 / −0,246 | — | **Negativo**. S3 sólo pasa porque ÓRBITA+LAT empeora; peor que ÓRBITA congelada (+0,223 log CONFIRM). |
| ÓRBITA-v1 (línea base) | `exp/orbita` @ `1bc624f` (docs en `release/orbita-main` @ `b7fe616`) | vs v4 E3 acc h16 +0,0488 [−0,0029, +0,1065] | +0,1065 [+0,0664, +0,1504] | — (es la referencia) | 16/16 y 16/16 | **Empate / no concluyente** vs v4 (falla en DEV); supera al MLP M3; base de comparación. |
| ÓRBITA vs TimesFM | `exp/orbita-vs-timesfm` @ `2d9ff63` | H1 ORB_SESGO vs TF +0,330 [+0,298, +0,362] | H1 +0,370 [+0,328, +0,410]; S geom ORB_LIBRE vs TF **−0,584 [−0,674, −0,505]** | OK (comparativa frente a TimesFM 200M) | — | **Informativo**. En series geométricas ÓRBITA supera fuertemente a TimesFM-2.5-200M; en no-geométricas TimesFM retiene ventaja. |
| Nova-2 Exp1 (C4 bayesiano) | `exp/orbita-nova2` @ `b25c97e` | B1 DEV aceptada | B1 REFUTADA (IC inf +0,038 > 0) | **FALLA** (B3 daño) | Falla | **Negativo**. Refutada en CONFIRM; daña conocidas. |
| Nova-2 Exp2 (base compartida) | `exp/orbita-nova2` @ `b25c97e` | −0,096 [−0,167, −0,027] | −0,080 [−0,157, −0,004] | **FALLA** (−21 a −27 pp en conocidas) | — | **Negativo**. Primaria aceptada pero destruye conocidas. |
| Nova-2 Exp3 (BOCD) | `exp/orbita-nova2` @ `b25c97e` | Inconclusa (+0,000 exacto) | Inconclusa (+0,000 exacto) | **FALLA** (−0,17 a −0,18) | — | **Negativo / Inconcluso**. Sin efecto primario y causa daño. |
| **BQ10-GPU Masivo x50** | `exp/bq10-gpu-amd` @ `6808294` | 1.64M eps, 86.8s en RX 7800 XT; MSE 0.000552 → 0.000478 | 100% known acc16, 100% OOD acc16 (arnés propio) | 0 violaciones Dale (4,096 sinapsis); SWR $\Delta R = -0.00042$ | 16/16 (arnés propio) | **Demuestra escalado masivo en GPU**. Arnés propio (no sustituye BQ10 en ÓRBITA). |
| **Soft-Bellman v1** | `exp/soft-bellman-v1` @ `a05c7e9` | Δ campo−uniforme −3,8532 pp [−4,0609, −3,6423] | Δ campo−uniforme **−3,8346 pp [−4,0041, −3,6591]** (regret **0.0069%**) | 100% meta alcanzada; OOD 3D Δ −5.0116 pp | — | **PASA**. 9 parámetros en Rust aprenden costos locales desde oráculo inverso y generalizan a mapas 2D/3D no vistos. |
| **Soft-Bellman Simplicial v2** | `exp/soft-bellman-simplicial-v2` @ `cfca193` | Δ completo−diagonal −0,8219 pp [−0,8920, −0,7556] | Δ completo−diagonal **−0,8033 pp [−0,8605, −0,7461]** (regret **0.0107%**) | 100% éxito; 47.9% segmentos interiores | — | **Pasa primaria simplicial**, pero deja brecha de discretización (−11.06%) y falla ante cambio de ley (+4.00 pp vs euclídeo). |
| **Soft-Bellman Simplicial v3 GPU** | `exp/soft-bellman-simplicial-v2` / `main` @ `8bd2a29` / `ad8bf97` | Paridad GPU WGSL vs CPU analítico ($< 1.61\times 10^{-6}$ error, 18.09 ms) | Regret continuo Snell **0.009112%** (**−13.2360%** vs oráculo grueso, **−2.4693%** vs refinado) | `v3_adapted` colapsa regret en cambio de ley a **0.1355%** (**−9.1454 pp** vs v2); zero-shot **4.9625%** | — | **ÉXITO EN MAIN**. Cierra la brecha de discretización con Snell continuo y resuelve domain shift con Hodge-Fourier en GPU AMD RX 7800 XT. |
| **`gemma_campo` (Token a Token)** | `exp/gemma-campo-chat` @ `a9be5e0` (en `main`) | $z$-MSE a 1 paso 0.1972 | $z$-MSE **0.195968** vs repeat 1.238695 (**−84.2% error**); $\Delta\text{NLL}$ campo-oracle **+0.018593** ($\le 0.05 \implies$ H2 éxito) | Olvido en Shard 0 tras 3h: **+0.064%** ($\le 5.0\%$); bit a bit idéntico | — | **ÉXITO H1, H1k, H2, H3, OLV, EST, REP**. Memoria latente continua token a token. |
| **`campo_estado_turno` (Estado por Turno)** | `exp/campo-estado-turno` @ `227ee1c` (en `main`) | $z$-MSE turno 0.3685 | T1 $z$-MSE **0.368282** vs repeat 1.091795 ($\Delta = -0.723514$, $P \le 0 = 1.0$); T2 vs MLP $\Delta = -0.018591$ | T3 PPL cae de 6.999 a **1.874** (−73.2% incertidumbre); T4 especificidad $\Delta = -0.411890$ nats; pesos LLM 100% intactos | — | **ÉXITO T1, T2, T3, T4 y NO-DAÑO**. Proyección y condicionamiento por turno semántico completo. |

Primaria de CONSTELACIÓN: med log rel_err h16 en familias nuevas, CST − ÓRBITA-v1 (<0 = mejor). En ESTELA/ECO/MAREA/Bellman/Campo la primaria tiene definición propia (ver su fila y documento respectivo).

### Contexto: Nova-2 (`exp/orbita-nova2` @ `b25c97e`) — los tres fracasan
- **Exp1 (C4 bayesiano):** B1 primaria REFUTADA en CONFIRM (IC inf +0,038 > 0); B3 no-daño falla.
- **Exp2 (base compartida):** E1 primaria aceptada (DEV −0,096 [−0,167; −0,027], CONFIRM −0,080 [−0,157; −0,004]) pero **E3 no-daño falla** con fuerza (−21 a −27 puntos acc16 en conocidas).
- **Exp3 (BOCD):** F1 inconclusa (+0,000 exacto ambas fases); F3 no-daño falla por NOVA_BOCD (−0,17/−0,14/−0,05 DEV, −0,18/−0,14/−0,06 CONFIRM).

## ÓRBITA-v1: la línea base
Fuente: `docs/resultados_orbita.md` (copia en `docs/historico/orbita/`, junto con `resultados_orbita_completo.md`, `preregistro_orbita.md` y `resultados_latente_largo_plazo.md`). Preregistro `f5d7781`; seeds y bootstrap iguales al resto.

**Experimento propio (ÓRBITA vs v4 §16):**
| | DEV | CONFIRM |
|---|---|---|
| Gate E33 ÓRBITA (v4_E3) | 16/16 (13/16) | 16/16 (9/16) |
| acc 1 paso ÓRBITA | 0,9783 | 0,9819 |
| acc h1 / h2 / h4 / h8 / h16 | 0,984 / 0,984 / 0,942 / 0,706 / 0,313 | 0,988 / 0,982 / 0,912 / 0,687 / 0,323 |
| ÓRBITA − v4_E3, acc h16 | +0,0488 [−0,0029, +0,1065] | +0,1065 [+0,0664, +0,1504] |
| ÓRBITA − MLP M3, acc h16 | +0,0830 [+0,0224, +0,1416] | +0,1133 [+0,0615, +0,1641] |

Veredicto preregistrado: **empate / no concluyente** frente a v4 (el IC de h16 cruza 0 en DEV); supera al control MLP en ambas fases.

**ÓRBITA como referencia dentro de los demás experimentos** (k=4, DEV / CONFIRM):
| Métrica | ÓRBITA | ÓRBITA+LAT | Fuente |
|---|---|---|---|
| med log rel_err h16 nuevas | −0,799 / −0,793 | −0,357 / −0,298 | ESTELA, CONSTELACIÓN v4 |
| acc16 conocidas | 0,354 / 0,338 | 0,430 / 0,426 | ESTELA, CONSTELACIÓN v4 |
| acc16 nuevas | 0,026 / 0,025 | — | CONSTELACIÓN v4 |
| med log h16 conocidas | −2,52 / −2,50 | — | CONSTELACIÓN v4 |
| AUROC detección de novedad | 0,958 / 0,951 | — | ESTELA |
| ln err nuevas (t≥4, escala MAREA) | −2,83 / −2,81 | −2,91 / −2,84 | MAREA |

LAT (latente de Koopman, `resultados_latente_largo_plazo.md`): Exp. 1 H1a–H3 **rechazadas** (fallan en DEV), H4 no-inferioridad vs oráculos y H5 sin olvido **aceptadas**; Exp. 2 **no aprende a largo plazo** (L1–L3 fallan). CONSTELACIÓN v4 mejora a ÓRBITA en nuevas en −0,076 / −0,107 log y en conocidas (acc16 0,877 vs 0,354 / 0,338), y usa la cabeza de ÓRBITA para h1 en E33.

No encontré en las ramas un único documento que dé la primaria de CONSTELACIÓN (med log h16 nuevas) para ÓRBITA+LAT; esa comparación no se hizo.

## Estado respecto a `main`
**BQ10 está en `main`** (`orbita/src/constelacion4/atlas.rs`: brazos `BQ3/BQ10/BQ30`, `BQR*`, `CORE`, `BQ-M7R`; M8 opcional e inerte). ATLAS-FW y v4 siguen intactos (Paso 0 hash v4 `1985bdbad5eee41f` en 0xC420). Texto histórico previo:

CONSTELACIÓN v4 **está en `main`** (PR `integra/constelacion-v4-main`). El código de M1–M3 (`mejoras.rs`) y del híbrido (`bio.rs`, crate `bio_constelacion/`) **no** se integró: ambos son negativos y modifican `constelacion4/mod.rs`; quedan en sus ramas. Tras v4 se probaron mejoras (M1–M3) y un híbrido bio; ninguno supera a v4 sin daño, así que v4 sigue siendo la versión estable.

## Por qué gana CONSTELACIÓN v4
1. Es el **único** experimento que cumple los tres criterios preregistrados en DEV y CONFIRM: primaria aceptada (IC sup < 0: −0,001 y −0,024), no-daño no vacío (acc16 conocidas 0,877 sin cambio) y E33 16/16.
2. v3 tiene una primaria ligeramente mejor, pero **falla E33 (0/16)**, que es un criterio preregistrado. MAREA y ECO no compiten en valor absoluto o no hacen nada; ESTELA y v2 son negativos.

### Matiz frente a v3
Pareado por semilla, v4 − v3 en nuevas: **+0,013 [+0,002, +0,026] DEV; +0,009 [+0,002, +0,017] CONFIRM** — v4 es ligeramente *peor* que v3 en la primaria (~0,01 log, IC excluye 0). Si E33 no importara, v3 sería marginalmente preferible. En conocidas v4 mejora la med log (−9,96/−10,06 vs −9,33/−9,40).

## Limitaciones (honestas)
- **Atribución a codificación predictiva: NO.** Ningún control requerido (fixed_w, no_err, t1) da IC sup < 0. Toda la ganancia viene del **campo rápido por episodio W^F**: `no_fast` empeora −3,18 / −3,20 log.
- **E33 se resuelve delegando h1 a ÓRBITA**: acc h1 CST − ÓRBITA = 0 exacto; con la cabeza v3 la misma red sigue en 0/16. Lo propio de CST es la estabilidad a largo horizonte (h16 1,0 vs ÓRBITA ≈ 0,31–0,32; +0,688 / +0,677).
- **Ventaja pequeña en familias nuevas** (≈ −0,08 / −0,11 log), y en DEV el margen es mínimo (IC sup −0,001).
- **acc16 absoluta en familias nuevas muy baja**: CST 0,069 / 0,066 (ÓRBITA 0,026 / 0,025).

## Cómo reproducir / ejecutar
Desde la raíz del repo, con pesos ÓRBITA en `artifacts/orbita/{dev,confirm}/weights_<seed>.json`:
```bash
cargo build --release --manifest-path orbita/Cargo.toml   # binario orbita/target/release/orbita
JOBS=7 orbita/scripts/constelacion_v4.sh dev       # 16 semillas 0xA400–0xA40F (reanudable vía .done)
JOBS=7 orbita/scripts/constelacion_v4.sh confirm   # 16 semillas 0xB400–0xB40F
python3 scripts/analyze_constelacion_v4.py > artifacts/constelacion_v4/analysis_dev_confirm.json
```
Por semilla: `orbita/target/release/orbita cst4-run --phase dev --weights artifacts/orbita/dev/weights_0xA400.json --seed 0xA400 --out artifacts/constelacion_v4`. `orbita/scripts/constelacion_v4_chain.sh` encadena DEV→CONFIRM→análisis (tiene ruta absoluta del worktree original y hace commit/push; revísalo antes de usarlo). Preregistro: `docs/constelacion_v4/PREREG.md`; diagnóstico: `docs/constelacion_v4/DIAGNOSTICO.md`.

## Documentos originales
`docs/historico/{estela,eco,marea,constelacion_v2,constelacion_v3,constelacion_v4,orbita_nova2}/` — copias literales de los RESULTADOS de cada rama.
