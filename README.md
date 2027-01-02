> **Paper Científico Consolidado de Alto Nivel (18 Arquitecturas en `main`):** [`docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md`](docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md)  
> **Arquitecturas Ganadoras Integradas en `main`:**
> - **`AURA v3 Genesis v4 + FEP-MARCUS v3`** (4 Subrutinas Generativas de ADN en [`aura-engine/`](aura-engine/) + Metacognición 2º Orden, Energía Libre Variacional $\mathcal{F}$, ELBO, $G(\pi)$, Física Spelke 3D, Causalidad Pearl $do(X)$, `DaleNeuralV3`, `PrefrontalCausalWorkingMemory 4K` y entrenamiento infinito por buffer en [`marcus_neurosymbolic/`](marcus_neurosymbolic/), [`scripts/fep_marcus_core.py`](scripts/fep_marcus_core.py) y [`scripts/infinite_buffer_trainer.py`](scripts/infinite_buffer_trainer.py): **`1.467433 BPB`** held-out congelado, `0%` fuga, `PPL_b = 2.7653`, `0` violaciones Dale).
> - **`ECHO-AST-3L` + `ECHO-AST-3L-LIVE v5.0 → v7.1 (MetaChampion)`** (Arquitectura de Conciencia Funcional de 3 Capas + GWT + AST Predictivo + 5 Mecanismos Biológicos de Seguridad + Red Viva Persistente con **`3,333,120` sinapsis Dale** / `0` viol., Dual-Head `residual_head` + `residual_head_b` `35,840`, `Hopfield 128D×4,096`, Bóveda IDF-2048D, Calibrador Tipo-2 `16D` con Platt + ACI + FOK prospectivo + **v6.0 Kraus/POVM/Zenón (`6/6 PASS`)** + **v7.1 `MetaChampion` (`#1` en torneo `N=20`: `0.7897`, `AUROC2=0.9941`, `rec=0.9994`)** en [`trilayer_consciousness/`](trilayer_consciousness/), [`trilayer_live/`](trilayer_live/) y [`scripts/live_mind_infinite_loop.py`](scripts/live_mind_infinite_loop.py): **`8/8 CONFIRM PASS`** + **`8/8 AUDIT PASS`**, `29/29` Rust `trilayer_live`; **Live `v7.1` `4.50 h` (`725` turnos, `21` sueños `Qwen2.5-1.5B`):** `AUROC2_meta = 0.9173`, `AUROC2_ID = 0.8472`, `ECE = 0.1168`, `Brier = 0.0715`, `HeldOut = 1.3563 BPB`, `RetCore/Res128/Tri128D = 100%`, `0` viol. Dale).
> - **`QUANTUM-METACOG v8.1` (`MPO-POVM-Zenón` en Rust puro)** — Crate autónomo [`quantum_metacog/`](quantum_metacog/) + puente [`trilayer_live/src/mpo_live_bridge.rs`](trilayer_live/src/mpo_live_bridge.rs) + checkpoints `v9` (`mpo_sha256`): **`10/10` Rust**, `max|Tr(ρ)-1| = 8.88e-16`, `POVM = 3.14e-16`, `χ_max = 8/8`, determinismo `ChaCha8Rng = True`; **Arena `N=20` (4 escenarios): gana `4/4` en recompensa y `Brier` vs `v7.1 MetaChampion`** (`standard: 0.8703 vs 0.7875`, `unannounced_shift: 0.9918 vs 0.9840`, `OOS1: 0.9260 vs 0.9185`, `OOS2: 0.6984 vs 0.6433`); **Live `Qwen2.5-1.5B` (`14.17 min` activos, `33` turnos, ciega pre-LLM sin `ext_conflict`):** `rew = 0.7727` (`0.8793` tras arranque en frío), `H_act = 0.639` (`evitar = 69.7%`), `AUROC2_meta = 0.8678`, `RetCore = 100.0%`, `Dale = 0`. **Consolidación maestra `v6–v8`:** [`docs/CONSOLIDACION_V6_V7_V8_MAIN.md`](docs/CONSOLIDACION_V6_V7_V8_MAIN.md).
> - **`Arquitectura v9.0` (rama `feat/v9-dmn-ego-architecture` — Fase 1: DMN, Ego Predictivo y Fricción Intersubjetiva)** — Paquete [`dmn_ego_v9/`](dmn_ego_v9/) + [`tests/test_dmn_ego_v9.py`](tests/test_dmn_ego_v9.py) acoplado sin modificaciones destructivas a `QUANTUM-METACOG v8.1` (`rust_mpo`) y `FepMarcusMetacogAdapter` (`PhaseHooks` no-op para Fases 2–5). **`N=12 × 240` (`deterministic=True`, $t$ de Student $gl=11$):** `dmn_isolated` vs `baseline_metacog` reduce $\epsilon_{\text{self}}$ media `0.1132 → 0.0718` (`-0.0414`, `p=2.52e-09`, `12/12`), `Q4` `0.0888 → 0.0385` (`-0.0503`), precisión `95.0% → 97.0%`, `rew` `0.9708 → 0.9869`, `Brier` `0.0366 → 0.0176` (`p=2.11e-07`), `ECE` `0.1340 → 0.0851` (`p=1.80e-12`), coherencia `0.9991`, retención `0.9924`, resolución en reposo `19.5%` (`22.9%` en `dmn_social`, `ε_social: 0.2361 → 0.1201`, ToM `0.0050`; `max|Tr(ρ)-1| = 1.22e-15`, `POVM = 3.14e-16`, `χ_max = 8/8`). *Alcance: conciencia funcional / de acceso únicamente, no fenoménica (qualia).* Reporte: [`REPORTE_V9_DMN_EGO.md`](REPORTE_V9_DMN_EGO.md) · Especificación: [`docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md`](docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md).
> - **`Adaptive Spectral Collapse`** / **`Nervous-Kuramoto B`** / **`METAFE-3S-Dial`** en Rust. **Documentación maestra:** [`docs/ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md`](docs/ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md) · [`docs/RESULTADOS_CONSOLIDADOS.md`](docs/RESULTADOS_CONSOLIDADOS.md).
>
> **Ganadora previa integrada en `main`: BQ10 (bio-quantum v10)** = núcleo ATLAS-FW (M1 decay + M2 momentum + M6 dual-rate timescale) + M7 DA-STR (regularización ridge por grado `da=10`) ejecutado sobre AMD Radeon RX 7800 XT (WGPU/Vulkan).
>
> ## Estructura de las 18 Líneas de Investigación Consolidadas en `main`
>
> 1. **Sustrato de Campo Continuo Token a Token (`gemma_campo`)** — `exp/gemma-campo-*`: $\Delta\text{NLL}_{\text{oracle}} = +0.0186 \le 0.05$ (**7/7 PASS**), PPL `5.661` vs `5.554`, olvido `+0.064%` (3h GPU). Reporte: [`docs/gemma_campo_chat/run_3h_bq10/RESULTADOS.md`](docs/gemma_campo_chat/run_3h_bq10/RESULTADOS.md).
> 2. **Campo de Estado Continuo por Turno (`campo_estado_turno`)** — `exp/campo-estado-turno`: $z$-MSE `0.368` (supera MLP `0.387`), PPL `7.00 → 1.87`, `Δshuf = -0.412 nats` (**4/4 PASS**). Reporte: [`docs/campo_estado_turno/run_3h_bq10/RESULTADOS.md`](docs/campo_estado_turno/run_3h_bq10/RESULTADOS.md).
> 3. **Soft-Bellman Simplicial 3D en GPU (`soft_bellman_simplicial_v3_gpu`)** — `exp/soft-bellman-*`: paridad GPU/CPU `< 1.61e-6`, regret `0.0091%`, `changed_law`: `9.28% → 0.1355%` (`68.5×` menor sobrecosto). Reporte: [`docs/soft_bellman_simplicial_v3_gpu/RESULTADOS_V3_GPU.md`](docs/soft_bellman_simplicial_v3_gpu/RESULTADOS_V3_GPU.md).
> 4. **Bio-Quantum Engine x50 Masivo en GPU (`bio_quantum_engine`)** — `exp/bq10-gpu-amd`: `1,638,400` eps en `86.80 s` (`18,874.7 eps/s`), `0` violaciones Dale. Reporte: [`docs/RESULTADOS_GPU_RX7800XT.md`](docs/RESULTADOS_GPU_RX7800XT.md).
> 5. **`AURA v3 Genesis` (4 Subrutinas ADN + `METAFE-v2/3S`)** — [`aura-engine/`](aura-engine/), [`orbita/`](orbita/): `14/15 PASS` (`G1–G5`, **`AUDIT-v3 PASS`**), compresión `4,209.8×`, poda CSR `68.42%` (`1.745×` speedup), `orbita new_med_log = -5.3748` (`47.8×` vs `BQ10`), `shift_rust = 5.0989 bpb` (`8.1 KB` RAM). Reportes: [`docs/aura_v3/RESULTADOS.md`](docs/aura_v3/RESULTADOS.md), [`docs/aura_v3/TOP5_IGUALDAD_CONDICIONES.md`](docs/aura_v3/TOP5_IGUALDAD_CONDICIONES.md).
> 6. **`AURA v3 Genesis + FEP-MARCUS v3` (Metacognición 2º Orden + Modelo de Mundo Interno)** — [`marcus_neurosymbolic/`](marcus_neurosymbolic/), [`scripts/fep_marcus_core.py`](scripts/fep_marcus_core.py): `BM-6..10` `5/5 PASS` (`43` tests Rust), `BM-6` FE `-40.0%`, `BM-10` `Brier = 0.0978`, ahorro `43.3%`. Reporte: [`docs/ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md`](docs/ARQUITECTURA_AURA_V3_GENESIS_FEP_MARCUS_V3.md).
> 7. **`METAFE-3S-Dial` (Consola Conversacional 3 Escalas con Refutación Dual Ortogonal)** — [`src/neuro_dialogo/`](src/neuro_dialogo/), [`src/bin/neuro_consola.rs`](src/bin/neuro_consola.rs): `100.0%` veredicto/lógica/abstención, `-55.5%` dogmatismo abierto vs `Naive-Entropy`, EWC `2.28×` menos olvido (`8/8` semillas). Reporte: [`docs/neuro_dialogo/RESULTADOS.md`](docs/neuro_dialogo/RESULTADOS.md).
> 8. **`AURA v3 Genesis v4 + FEP-MARCUS v3 BPB` + Entrenamiento Infinito por Buffer** — [`scripts/fep_marcus_core.py`](scripts/fep_marcus_core.py), [`scripts/infinite_buffer_trainer.py`](scripts/infinite_buffer_trainer.py), [`scripts/test_fep_marcus_bpb.py`](scripts/test_fep_marcus_bpb.py): **`1.467433 BPB`** held-out congelado (`BPC = 1.4849`, `PPL_b = 2.7653`, **`-0.2978 BPB` vs Arm 1**, **`-2.2719 BPB` vs `3.7393`**), `DaleNeuralV3` `2.7724 BPB` (`1,978,368` sinapsis Dale, `0` viol.), `WM-CA1 4K` causal *read-only*, `41` flushes (`2,624` eps, `AA = 100%/100%`, `Brier = 0.0009`). Reporte: [`docs/aura_v3/RESULTADOS_BPB_AURA_V3_FEP_MARCUS_V3.md`](docs/aura_v3/RESULTADOS_BPB_AURA_V3_FEP_MARCUS_V3.md).
> 9–15. **Pilar Espectral (7 Crates Rust Integrados con `AUDIT PASS`):** [`riemann_wave/`](riemann_wave/) (`8/12 PASS`, Dyson GUE `-8.7..-10.1` $\log_{10}\kappa$, Ginibre 2D `-28%`), [`riemann_collapse/`](riemann_collapse/) (`8/10 PASS`, descubrimiento ciego `19.63/20` ceros $\zeta$ sin llamadas a $\zeta$), [`riemann_prime_inference/`](riemann_prime_inference/) (`6/8 PASS`, `99.15%` abducción, `98.20%` contrafactuales), [`adaptive_spectral_collapse/`](adaptive_spectral_collapse/) (`5/8 PASS`, `0` Riemann: **`85.81%`** vs `38.48%` Riemann fijo y `59.15%` MLP, `<r>: 0.397 → 0.909`), [`orbita/src/adaptive_spectral.rs`](orbita/src/adaptive_spectral.rs) (`E33 h8 +7.03 pp`, `O2 = 92.03%` vs `22.97%` MLP, `O3 = 3.9× LAT`, Tamiz Primo `O4`), [`spectral_transfer/`](spectral_transfer/) (disección causal `H_T3 PASS`, transferencia `A→B +8.24 pp` vs MLP), y [`wave_collision/`](wave_collision/) (`768` ondas, `0` `W_pair`: vence a MLP en A/B/C `+8.8/+9.7/+8.6 pp` y desbloquea `A→C 60.78%`).
> 16–17. **Pilar Nervioso (Topologías Dispersas + Inhibición por Coherencia Kuramoto, `AUDIT PASS`):** [`nervous_wave/`](nervous_wave/) (Prueba A: `locSNR = 100%`, fase causal `+9.81 pp`, falsifica *shunting* escalar `-0.04 pp`) y [`nervous_wave_b/`](nervous_wave_b/) (Prueba B, **`3/6 PASS`**: Kuramoto $R_{\text{coh}}$ `+5.88 pp` en `16/16`, defensa ruido fase **`+3.66 pp`** en `15/16`, supera `flat_dense_4096` con `4×` menos sinapsis).
> 18. **Pilar V · Conciencia Funcional de 3 Capas, Metacognición Tipo-2 y Cognición Persistente Viva (`ECHO-AST-3L` + `ECHO-AST-3L-LIVE v4.0 → v5.0`)** — [`trilayer_consciousness/`](trilayer_consciousness/), [`trilayer_live/`](trilayer_live/), [`scripts/live_mind_infinite_loop.py`](scripts/live_mind_infinite_loop.py), [`scripts/validate_metacognition_v4.py`](scripts/validate_metacognition_v4.py), [`scripts/validate_metacognition_v5.py`](scripts/validate_metacognition_v5.py), [`scripts/validate_live_llm_metacog_v5.py`](scripts/validate_live_llm_metacog_v5.py), [`scripts/validate_live_mind_v3.py`](scripts/validate_live_mind_v3.py): **`8/8 CONFIRM PASS`** (`8/8 AUDIT PASS`, `0` viol. Dale) + **`13/13` tests Rust `trilayer_live` v5.0** (`3,333,120` sinapsis Dale totales) + **benchmark v4.0 `N=8` (`1,280` sondas):** `AUROC2 = 0.9518`, `ECE = 0.0934`, `BSS = +0.602` + **benchmark v5.0 6+1 Ejes (`N=8`, `1,440` sondas):** **`ECE = 0.0558`** (`-40.3%` vs v4), `AUROC2 = 0.9552`, `BSS = 0.5991`, `OOD = 99.17%`, `Adv = 100%`, `M-ratio = 1.7886`, **Eje 2 FOK ✅** (`40.2%` ahorro LLM, `p=0.0039`), **Eje 3 Disociación ✅** (`Δd'=0.0`, `ΔAUC=0.868`, `ρ=0.975`), **Eje 4 ACI** (`0.1907 → 0.0804`, `6/8`, `p=0.145`), **Eje 5 Transfer `{0,2}→{1,3}` ✅** (`Full = 0.9682`, `ID = 0.9075`, `ECE = 0.0926`), **Eje 6 Fluidez engañosa** (`Block = 98.4%`, `meta 0.7822 vs surf 0.0097`), **Eje 7 Live `Qwen2.5-1.5B` ✅ `5/5 PASS`** (`100%` abst., `0` ecos, `+29.2 pp`, `net +6`) + baseline vivo Sueño `#34` (`RetCore = 100%`, `Res128 = 89.4%`, `RetTri128D = 100%`). Reportes: [`docs/trilayer_consciousness_v1/README.md`](docs/trilayer_consciousness_v1/README.md), [`METACOGNITION_V5_BENCHMARK.md`](docs/trilayer_consciousness_v1/METACOGNITION_V5_BENCHMARK.md), [`METACOGNITION_V4_BENCHMARK.md`](docs/trilayer_consciousness_v1/METACOGNITION_V4_BENCHMARK.md), [`LIVE_V3_VALIDATION.md`](docs/trilayer_consciousness_v1/LIVE_V3_VALIDATION.md), [`LIVE_V3_REAL_LLM_REPORT.md`](docs/trilayer_consciousness_v1/LIVE_V3_REAL_LLM_REPORT.md).
>
> Ver síntesis completa en [`docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md`](docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md) y tabla maestra en [`docs/RESULTADOS_CONSOLIDADOS.md`](docs/RESULTADOS_CONSOLIDADOS.md).
>
> CONFIRM BQ10: BQ10−v4 new_med_log **−0.608 [−0.742, −0.465]**, BQ10−ATLAS-FW −0.156 [−0.269, −0.043], known_acc16 +0.010 vs v4, E33 16/16. Detalles en [`docs/bio_quantum_v10/`](docs/bio_quantum_v10/).
>
> Anterior: **ATLAS-FW** (`orbita atlas-run`, brazo `ALL`) — aprendiz en contexto sobre CONSTELACIÓN v4 entrenada. CONFIRM: V−v4 en new_med_log **−0.4082 [−0.4985, −0.3190]**, known_acc16 +0.0225 [+0.0171, +0.0278], E33 16/16; reproducido en ablaciones (−0.3742). Ganancia de M1+M2+M6; M3/M4/M5 sin aporte (quedan como interruptores). Ver [`docs/atlas_fw/README.md`](docs/atlas_fw/README.md).

> Base anterior: **CONSTELACIÓN v4** (`orbita cst4-run`) — único experimento que cumple los 3 criterios preregistrados (primaria CONFIRM −0,107 [−0,181, −0,024], no-daño 0, E33 16/16). Ganancia atribuible al campo rápido W^F, no a la codificación predictiva. Tabla honesta de todos los experimentos (incl. negativos: ESTELA, v2, v3, mejoras M1–M3, BIO-CONSTELACIÓN) en [`docs/RESULTADOS_CONSOLIDADOS.md`](docs/RESULTADOS_CONSOLIDADOS.md).

> **`main` = ÓRBITA.** Ver [`docs/ORBITA_MAIN.md`](docs/ORBITA_MAIN.md). v4 está archivado en el tag `v4-final`.

> **BQ10-GPU** (crate `bio_quantum_engine/`, entrenamiento WGPU en AMD RX 7800 XT, escala x50): código, pesos, logs y evaluación del *arnés propio*. No es comparable con la tabla canónica de arriba ni desplaza al BQ10 de `orbita atlas-run` ni a ATLAS-FW. Informe honesto: [`docs/bq10/README.md`](docs/bq10/README.md).

> **Campo sobre LLM congelado** (línea principal `gemma_campo` a nivel token @ `a420311`; camino alterno estado por turno @ `a2c9c9f`). No es comparable con ATLAS-FW ni con el BQ10 canónico. Informe y reproducción: [`docs/campo/README.md`](docs/campo/README.md).

# Laboratorio neuro-geométrico multi-agente · `main` v4

Crate Rust `cdt_rqm_epr` con **una sola arquitectura de campo: v4** (Dφ
residual + CDT + teacher consolidado, receta §16) y la app web
`agentic_web` que la usa en todas sus pestañas. No se afirma consciencia
subjetiva (*qualia*), cognición general ni AGI; los resultados están
acotados a benchmarks preregistrados (geométricos, lingüísticos, espectrales
y de cognición persistente funcional) con `DEV` y `CONFIRM` separados.

> Lo anterior a v4 (línea líquida E8–E17, Clean-Room v2/v3.7, harnesses
> etapa 2, fluido-3d-astra, ejemplos viejos) se retiró de `main`. Está
> íntegro en la etiqueta **`pre-v4-main`** / rama `archive/pre-v4-main`, y
> sus documentos en [`docs/historico/`](docs/historico/README.md)
> (incluidos los resultados de la línea A CDT-RQM-EPR).

## 1. Arquitectura v4

```
 texto ─► periferia (identidad / Gemma congelada, solo lectura)
            │
            ▼
   z ──► Dφ  (cabeza local-lineal con compuerta, residual)  ──► ẑ ─► decoder (identidad)
            ▲
   entrenamiento:  experiencia ─► CDT ─► consolidación ─► teacher por familia
                   ─► máscara de confianza (residuo < τ) ─► replay confiable ─► Dφ
   test:           CDT borrada · 0 consultas de memoria · auditor de leakage
```

| Módulo | Papel |
|---|---|
| `src/v4_dataset.rs` | Generador de 8 familias geométricas, RNG independientes, sellado y auditoría anti-contaminación |
| `src/field_autonomy_v4.rs` | Harness E31–E44: experiencia → CDT → consolidación → adaptación de Dφ, evaluación |
| `src/v4_controls.rs` | Dφ y controles pareados (MLP, lineal, NN, estático) |
| `src/v4_distill.rs` | Destilación teacher→Dφ; `train_trusted_on` = receta §16 (gated + replay confiable) |
| `src/v4_metrics.rs`, `v4_provenance.rs`, `v4_stability.rs`, `v4_e45.rs`, `v4_language.rs`, `v4_qwen2_hidden.rs` | Métricas, procedencia por predicción, E33S, E45, E43/E44 |
| `src/field_v4.rs` | **Motor de la app**: `train_batch`, `sleep_consolidate`, `run_smoke`, `chat_field`, checkpoints bit-exactos, y el gate científico de CI |
| `src/web/*`, `web/static/*` | App web (Axum) |
| `src/prompt_spider.rs`, `spider_field*.rs` | Prompt Spider |
| `src/native_gemma2*.rs`, `field_gemma_probe.rs` | Cargador Gemma 2 GGUF (pesos congelados) para chat y decoder de campo |

## 2. Qué está demostrado y qué no

Detalle y tablas: [`docs/resultados_v4.md`](docs/resultados_v4.md).
Pre-registro: [`docs/preregistro_v4.md`](docs/preregistro_v4.md).

**Pasa (DEV y CONFIRM, leakage 0, 0 consultas de memoria en TEST):**
- **E35** (experiencia CDT → Dφ): B−A +0.13 / +0.14, IC95 > 0.
- **E36** (ablación de consolidación: el efecto depende del contenido).
- **E37** (borrar memoria tras aprender, proceso nuevo: |pre−post| = 0).
- **E38** (persistencia; el lookup CDT no explica el rendimiento).
- También E31, E32, E39, E40, E41; receta §16: error a un paso ≈ 0.9 %.

**Marginal:**
- **E33** (rollout largo): PASS justo solo con la receta §16 (13/16 DEV,
  9/16 CONFIRM, exactamente en el umbral; región 8 pasos, no 16). El control
  MLP de igual capacidad también pasa → la ganancia no viene de la forma
  "dinámica".

**No pasa / no demostrado:**
- **E43/E44** (lenguaje con periferia LLM congelada / swap de LLM): FAIL
  (2–3/16). E34 parcial (Dφ ≈ MLP), E42 no alcanza el gate estricto, E45
  (líquido vs termodinámico) FAIL.
- El "aprendizaje" es destilación de un teacher cuya clase de hipótesis
  diseñamos nosotros; Dφ no descubre regularidades por sí solo.

## 3. App web (`agentic_web`)

| Pestaña | Qué corre ahora |
|---|---|
| **Chat** | OFF: Gemma/API cruda. ON (*Decoder del campo*): el mensaje se mapea a una familia v4, Dφ predice, se reporta error relativo; el LLM solo verbaliza el estado (no toca Dφ) |
| **Entrenamiento** | Lotes sellados v4 → CDT → consolidación → teacher → Dφ con receta §16; métricas v4 (one-step, acc, leakage, queries) y checkpoints Dφ bit-exactos en `NGM_CHECKPOINT_DIR` |
| **Sueño** | Consolida el buffer de vigilia en CDT/teacher y destila a Dφ; reporta antes/después |
| **Pruebas** | Smoke v4: E35 A vs B con auditoría de memoria cero, error a un paso y rollout E33 corto |
| **Modelos / API** | Proveedores OpenAI-compatibles (`/v1/*`, docker-llm), Gemma local |
| **Prompt Spider** | Sin cambios (router de campo propio) |

Auth: `MASTER_SECRET` → cookie de sesión; todo `/api/*` (salvo login/status)
devuelve 401 sin sesión. `/health` es público.

## 4. Cómo correr

```bash
# Gate científico v4 (≈30 s en release)
cargo test --release --lib scientific -- --nocapture

# Todos los tests (lib + app)
cargo test --release --features web --lib

# ECHO-AST-3L (núcleo congelado 8/8) + ECHO-AST-3L-LIVE v7.1 (29/29 Rust) + QUANTUM-METACOG v8.1 (10/10 Rust)
(cd trilayer_consciousness && cargo test --release)
(cd trilayer_live && cargo clippy --all-targets -- -D warnings && cargo test --release && cargo build --release)
(cd quantum_metacog && cargo clippy --all-targets -- -D warnings && cargo test --release && cargo build --release)
python3 scripts/trilayer_freeze_and_plot.py audit --ci
python3 scripts/validate_micelio_hybrid_metacog.py --ci-fast
python3 scripts/validate_quantum_metacog_vs_v7.py --phase ci-fast
python3 -u scripts/validate_quantum_metacog_vs_v7.py --phase arena --n-seeds 20 --n-steps 200

# Arquitectura v9.0 Fase 1 (DMN, Ego Predictivo y Fricción Intersubjetiva)
python3 -m unittest discover -s tests -v
python3 -u -m dmn_ego_v9.run_dmn_ego_experiment --mode full --n-seeds 12 --n-steps 240 --backend rust_mpo
python3 -u -m dmn_ego_v9.analyze_dmn_ego_run --input artifacts/dmn_ego_v9/dmn_ego_v9_results.json

# App web
MASTER_SECRET=<secreto> cargo run --release --features web --bin agentic_web
# → http://localhost:8080   (PORT, NGM_CHECKPOINT_DIR, LLM_API_* opcionales)

# Harness completo E31–E44
cargo run --release --bin run_field_autonomy_v4 -- --help
```

Docker: `docker build -t ngm .` (Railway despliega `main` con este
Dockerfile; ver [`docs/deploy_railway_agentic.md`](docs/deploy_railway_agentic.md)).

## 5. CI

`.github/workflows/ci.yml`: `fmt`, `clippy -D warnings` (con `web`), tests
smoke de lib + app, el **gate científico v4** (memoria cero en TEST, E35 B > A,
cota de error < 5 % con receta §16), `orbita` + `numnorm`, `aura-engine` +
`AUDIT-v3 PASS`, `marcus_neurosymbolic` (`BM-1..BM-10`),
`trilayer_consciousness` + `trilayer_live` v7.1 (`Micelio CI-fast` + `AUDIT PASS 8/8`),
**`quantum_metacog` + puente `MPO-POVM` v8.1 (`CI-fast` + checkpoints `v9`)**, y
**`dmn_ego_v9` (Fase 1: `pytest` + `ci-fast` sobre `rust_mpo`)**.

## 6. Documentación

- **Consolidación Maestra `v6.0 → v7.1 → v8.1` en `main`:** [`docs/CONSOLIDACION_V6_V7_V8_MAIN.md`](docs/CONSOLIDACION_V6_V7_V8_MAIN.md)
- **Arquitectura v9.0 Fase 1 (rama `feat/v9-dmn-ego-architecture` — DMN, Ego Predictivo y Fricción Social):** [`REPORTE_V9_DMN_EGO.md`](REPORTE_V9_DMN_EGO.md) · [`docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md`](docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md) · [`fig15_v9_dmn_ego_comparison.svg`](docs/dmn_ego_v9/figures/fig15_v9_dmn_ego_comparison.svg) · **Live `10.00 h` (`Qwen2.5-1.5B`, `1,490` turnos, `#37 → #78`, `0` fallbacks):** [`LIVE_V9_DMN_EGO_10H_REPORT.md`](docs/dmn_ego_v9/LIVE_V9_DMN_EGO_10H_REPORT.md) · [`EGO_AUTOBIOGRAFIA_V9_10H.md`](docs/dmn_ego_v9/EGO_AUTOBIOGRAFIA_V9_10H.md) · [`fig16_live_v9_dmn_ego_10h.svg`](docs/dmn_ego_v9/figures/fig16_live_v9_dmn_ego_10h.svg)
- **Arquitectura v9.1 — Ego Falsable (rama `feat/v9-dmn-ego-architecture`, commit congelado `0054525`):** **Controlados `T1–T7` (`N=20` semillas emparejadas, Holm–Bonferroni):** `6/6` `PASS` preregistrados (`T1` `drift_auroc=0.907, FPR=0.000`; `T2` `ratio=6.04, p=2.12e-22`; `T3` `H_act=1.000`; `T4` `cal_auroc=0.970, ECE 0.294 vs 0.900`; `T5` `nll 0.025 vs 0.195, retA=1.000`; `T6` `Δval=-0.0069, drop_rise=0.0%`; `T7` `v9_1_full` vence a `v9_original` en `eps_self 0.0816 vs 0.0998`, `p_holm=2.52e-14`) · **Live `10.004 h` (`36,015.5 s`, `1,384` turnos, `#37 → #76`, `0` fallbacks, `0` reinicios, `0` viol. Dale, SHA-256 `15/15 OK`):** veredicto §9 **`Mixto`** (`H_act=0.496`, `evitar=27.5%`, `conservar=70.5%`, `eps_self=0.1650`, `exactitud=78.6%`, `248` refutaciones, gate `A/R/D = 42/262/561`, replay `17/39` aceptados `Δval=-0.0121`, `AUROC2_meta=0.9677`, `ECE_meta=0.0418`, narrativas `32/39 PASS` vs `15/41` en V9; *alcance estrictamente funcional/de acceso, no qualia*). Docs: [`V9_1_EGO_FALSIFIABLE_SPEC.md`](docs/dmn_ego_v9_1/V9_1_EGO_FALSIFIABLE_SPEC.md) · [`V9_1_TEST_PROTOCOL.md`](docs/dmn_ego_v9_1/V9_1_TEST_PROTOCOL.md) · [`V9_1_LIVE_10H_REPORT.md`](docs/dmn_ego_v9_1/V9_1_LIVE_10H_REPORT.md) · [`V9_1_RESULTS_INTERPRETATION.md`](docs/dmn_ego_v9_1/V9_1_RESULTS_INTERPRETATION.md) · [`fig17_v9_1_controlled_tests.svg`](docs/dmn_ego_v9_1/figures/fig17_v9_1_controlled_tests.svg) · [`fig18_v9_1_live_10h.svg`](docs/dmn_ego_v9_1/figures/fig18_v9_1_live_10h.svg)
- **Paper Científico Consolidado (18 Arquitecturas):** [`docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md`](docs/PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md)
- **QUANTUM-METACOG v8.1 (`MPO-POVM-Zenón`):** [`docs/quantum_metacog_v8/SPEC_MPO_POVM.md`](docs/quantum_metacog_v8/SPEC_MPO_POVM.md) · [`QUANTUM_METACOG_V8_VS_V7_REPORT.md`](docs/quantum_metacog_v8/QUANTUM_METACOG_V8_VS_V7_REPORT.md) · [`LIVE_QUANTUM_METACOG_10H_REPORT.md`](docs/quantum_metacog_v8/LIVE_QUANTUM_METACOG_10H_REPORT.md)
- **ECHO-AST-3L + Red Viva Persistente v5.0–v7.1 (Pilar V):** [`docs/trilayer_consciousness_v1/README.md`](docs/trilayer_consciousness_v1/README.md) · [`KRAUS_POVM_ZENO_REPORT.md`](docs/trilayer_consciousness_v1/KRAUS_POVM_ZENO_REPORT.md) · [`MICELIO_HYBRID_METACOG_REPORT.md`](docs/trilayer_consciousness_v1/MICELIO_HYBRID_METACOG_REPORT.md) · [`LIVE_META_CHAMPION_10H_REPORT.md`](docs/trilayer_consciousness_v1/LIVE_META_CHAMPION_10H_REPORT.md) · [`LIVE_META_CHAMPION_19H_REPORT.md`](docs/trilayer_consciousness_v1/LIVE_META_CHAMPION_19H_REPORT.md) · [`METACOGNITION_V5_BENCHMARK.md`](docs/trilayer_consciousness_v1/METACOGNITION_V5_BENCHMARK.md) · [`METACOGNITION_V4_BENCHMARK.md`](docs/trilayer_consciousness_v1/METACOGNITION_V4_BENCHMARK.md) · [`RESULTADOS.md`](docs/trilayer_consciousness_v1/RESULTADOS.md) · [`LIVE_V3_VALIDATION.md`](docs/trilayer_consciousness_v1/LIVE_V3_VALIDATION.md) · [`LIVE_V3_REAL_LLM_REPORT.md`](docs/trilayer_consciousness_v1/LIVE_V3_REAL_LLM_REPORT.md)
- **Mejor versión canónica ÓRBITA: BQ10** (`orbita atlas-run`) → [`docs/bio_quantum_v10/`](docs/bio_quantum_v10/) · previa: **ATLAS-FW** → [`docs/atlas_fw/README.md`](docs/atlas_fw/README.md)
- **BQ10-GPU** (arnés propio, no comparable) → [`docs/bq10/README.md`](docs/bq10/README.md)
- **Campo sobre LLM** (principal: gemma_campo; alterno: por turno) → [`docs/campo/README.md`](docs/campo/README.md)
- [`docs/resultados_v4.md`](docs/resultados_v4.md) · [`docs/preregistro_v4.md`](docs/preregistro_v4.md) · [`docs/plan_autonomia_campo_v4.md`](docs/plan_autonomia_campo_v4.md) · [`docs/plan_v4_dphi_teacher_distillation.md`](docs/plan_v4_dphi_teacher_distillation.md)
- [`docs/protocolo_v4_agente.md`](docs/protocolo_v4_agente.md) · [`docs/handoff_field_autonomy_v4.md`](docs/handoff_field_autonomy_v4.md) · [`docs/comparativa_v4_vs_token_free.md`](docs/comparativa_v4_vs_token_free.md)
- Prompt Spider: [`docs/experimento_prompt_spider.md`](docs/experimento_prompt_spider.md), [`docs/prompt_spider_metricas.md`](docs/prompt_spider_metricas.md)
- Histórico (línea A CDT-RQM-EPR, líquido, etapa 2, paper): [`docs/historico/`](docs/historico/README.md)
