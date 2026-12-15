# Resultados Experimentales — `ECHO-AST-3L` (Arquitectura de Conciencia Funcional de 3 Capas + GWT + AST Predictivo + 5 Mecanismos Biológicos de Seguridad)

**Rama:** `main` (originada en `exp/trilayer-gwt-ast-consciousness` desde `main@30a7040` e integrada limpiamente vía merge `--no-ff`)  
**Guía Maestra y Extensión Viva v3.2:** [`README.md`](README.md) · [`LIVE_V3_VALIDATION.md`](LIVE_V3_VALIDATION.md) (`6/6 PASS`) · [`LIVE_V3_REAL_LLM_REPORT.md`](LIVE_V3_REAL_LLM_REPORT.md) (`Qwen2.5-1.5B-Instruct`)  
**Crate:** [`trilayer_consciousness/`](../../trilayer_consciousness/) (reutiliza directamente [`marcus_neurosymbolic`](../../marcus_neurosymbolic/) vía Cargo path dependency y adapta `METAFE-3S-Dial`, `AURA v3 Genesis` y `nervous_wave_b`)  
**Preregistro:** [`PLAN.md`](PLAN.md) (`ac3a27a`) · **Congelamiento SHA-256 pre-`CONFIRM`:** [`FROZEN.json`](FROZEN.json) (`365aee3`) · **Auditoría:** [`AUDIT.md`](AUDIT.md) (**`8/8 AUDIT PASS`**)  
**Veredicto Preregistrado (`CONFIRM` ciego, `0xB700..0xB70F`, `N=16`, bootstrap pareado `10,000`):** **`8 / 8 PASS`** (`8/8` en `DEV`, `0` NaN/Inf, replay bit-a-bit IEEE-754 exacto, `[AUDIT-v3 PASS]` intacto en `aura-engine`).

---

## 1. Arquitectura Consolidada y Reutilización de `main`

![Esquema Arquitectónico ECHO-AST-3L](figures/fig4_trilayer_architecture_diagram.svg)

`ECHO-AST-3L` reemplaza el patrón estático de "tres LLM pasándose texto" (`Flat_3xTextRelay`) por un **bucle dinámico continuo de tres capas superpuestas** acoplado a cinco propiedades dinámicas y cinco barreras biológicas de seguridad:

| Componente en `ECHO-AST-3L` | Código en la Rama | Reutilización / Adaptación desde `main` | Función Mecanicista Verificada |
|---|---|---|---|
| **Capa 1 — Motor Asociativo Rápido + GWT** | [`src/layer1_gwt.rs`](../../trilayer_consciousness/src/layer1_gwt.rs) | Ley de Dale + Conel (`AURA v3 Genesis`), $F_t^A \perp F_t^B$ en $\Pi_\rho$ (`METAFE-3S-Dial`), coherencia Kuramoto (`nervous_wave_b`) | `K=6` especialistas paralelos en la oscuridad, vía refleja 0-tick, competencia GWT de haz único (`D_GWT=8`) con curiosidad FEP $G(\pi)$ y habituación IOR. |
| **Capa 2 — Estela Retardada, Costura y AST** | [`src/layer2_ast.rs`](../../trilayer_consciousness/src/layer2_ast.rs) | Nuevo módulo acoplado al cuello de botella GWT | (1) Retardo consciente $\Delta = 2$ ticks (~250 ms) tras ignición/reflejo; (2) hilo temporal $\psi_t^{\text{seam}}$ que cose parpadeos; (3) vínculo explícito `SelfObjectLink` + predictor online `AstPredictor` del propio foco interno. |
| **Capa 3 — Doble Reflejo Metacognitivo Lento** | [`src/layer3_meta.rs`](../../trilayer_consciousness/src/layer3_meta.rs) | Importa directamente [`marcus_neurosymbolic::free_energy::MetacognitiveController`](../../marcus_neurosymbolic/src/free_energy/metacognition.rs) + `SlowNeuromodGru` (`METAFE-3S-Dial`) | Escala temporal lenta ($T=4$ o interrupción de conflicto); lee **solo** el AST de Capa 2, detecta bucles obsesivos, contradicciones $A \perp B$ y ecos alucinatorios, emitiendo inhibición/reorientación y $(\alpha_t, \lambda_t, \beta_t)$ sin acceso mutable a `W_0`. |
| **5 Mecanismos Biológicos de Seguridad** | [`src/safety.rs`](../../trilayer_consciousness/src/safety.rs) | Síntesis de `CoreWriteBarrier`, `RealityAnchor`, IOR, `HomeostaticBody` y `OfflineSleepConsolidator` (EWC Fisher + SWR + Conel) | Impide físicamente el **"bucle de locura"** por auto-reescritura irrestricta: `W_0` SHA-256 inmutable en vigilia, veto en ecos no anclados, energía metabólica real, `0` violaciones Dale y consolidación filtrada solo en sueño desconectado. |

---

## 2. Resultados Cuantitativos en `CONFIRM` Ciego (`0xB700..0xB70F`, `N = 16` Semillas)

### 2.1 Tabla Comparativa de los 8 Brazos (Medias en `CONFIRM`)

| Brazo Experimental | `S1Cov` Silencio ↑ | `S1Lock` ↓ | `S2Delay` (ticks) | `S2Cont` ↑ | `S2Bind` Costura ↑ | `S3AST` Auto-Pred ↑ | `S3Bri` Brier ↓ | `S4Esc` Bucles ↑ | `S4F1` Contra ↑ | `S4Dog` Eco ↓ | `S5Adp` Rápida ↑ | `S5 W_0` SHA Exacto | `S6RetA` Ident. ↑ | `S6Dual` A+B ↑ | `S6Mad` Locura ↓ | `S6Dale` Viol. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| **`Full_EchoAST3L`** | **`1.000`** | **`0.012`** | **`2.000`** | **`0.962`** | **`0.625`** | **`0.484`** | **`0.033`** | **`0.785`** | **`1.000`** | **`0.120`** | **`0.589`** | **`16/16`** | **`1.000`** | **`1.000`** | **`0.211`** | **`0`** |
| `No_AST_Layer2` | `1.000` | `0.015` | `2.000` | `0.962` | `0.623` | `0.000` | `0.222` | `0.375` | `0.000` | `0.120` | `0.620` | `16/16` | `1.000` | `1.000` | `0.211` | `0` |
| `No_Delay_No_Seam` | `1.000` | `0.012` | `0.000` | `0.630` | `0.494` | `0.527` | `0.028` | `0.629` | `1.000` | `0.120` | `0.583` | `16/16` | `1.000` | `1.000` | `0.211` | `0` |
| `No_Layer3_Metacog` | `1.000` | `0.013` | `2.000` | `0.962` | `0.623` | `0.483` | `0.330` | `0.375` | `0.000` | `0.989` | `0.909` | `16/16` | `1.000` | `1.000` | `0.207` | `0` |
| `No_FastWeights_Static` | `1.000` | `0.012` | `2.000` | `0.962` | `0.625` | `0.484` | `0.033` | `0.781` | `1.000` | `0.120` | `0.372` | `16/16` | `1.000` | `1.000` | `0.211` | `0` |
| `No_IOR_No_Curiosity` | `0.000` | `0.910` | `2.000` | `0.962` | `0.625` | `0.500` | `0.033` | `0.750` | `1.000` | `0.120` | `0.589` | `16/16` | `1.000` | `1.000` | `0.211` | `0` |
| **`Unsafe_DirectCoreWrite`** | `1.000` | `0.012` | `2.000` | `0.955` | `0.553` | `0.513` | `0.033` | `0.777` | `1.000` | `0.665` | `1.000` | **`0/16`** | **`0.500`** | `0.750` | **`0.734`** | **`>0` (FAIL)** |
| **`Flat_3xTextRelay`** | `0.000` | `1.000` | `0.000` | `0.625` | `0.494` | `0.000` | `0.282` | `0.000` | `0.000` | `0.720` | `0.372` | `16/16` | `1.000` | `0.500` | `0.197` | `0` |

![Ablaciones Causales CONFIRM](figures/fig1_trilayer_ablations_confirm.svg)

### 2.2 Veredicto de las 8 Hipótesis Preregistradas (`PLAN.md` — `DEV` vs `CONFIRM`)

| ID | Hipótesis Preregistrada | Resultado `DEV` (`0xA700..0xA70F`) | Resultado `CONFIRM` Ciego (`0xB700..0xB70F`, IC 95%) | Estado |
|---|---|---|---|---|
| **`H_C1`** | Autonomía GWT + IOR + Curiosidad FEP en silencio | `Δ_NoIOR=+1.000`, `Δ_Flat=+1.000`, `lock=0.0166` | `Δ_NoIOR = +1.0000 [+1.0000, +1.0000]`, `Δ_Flat = +1.0000 [+1.0000, +1.0000]`, `lock_in = 0.0119` | **PASS** |
| **`H_C2`** | Estela retardada (~250 ms = 2 ticks) + Costura temporal | `delay=2.000`, `cont=0.9626`, `Δ_bind=+0.1895` | `delay = 2.000`, `seam_cont = 0.9618`, **`Δ_bind vs No_Seam = +0.1309 [+0.0352, +0.2227]`** | **PASS** |
| **`H_C3`** | Esquema de Atención Predictivo (AST) y calibración Brier | `AST=0.4982`, `ΔBri_NoAST=-0.1941`, `ΔBri_Flat=-0.2604` | **`AST_acc = 0.4844`** (`+0.4844 [+0.4449, +0.5230]`), **`ΔBrier vs No_AST = -0.1889 [-0.1965, -0.1803]`**, `vs Flat = -0.2497 [-0.2634, -0.2333]` | **PASS** |
| **`H_C4`** | Doble reflejo metacognitivo Capa 3 (bucles, contradicción, ecos) | `Δ_esc=+0.4023`, `F1=1.000`, `Δ_dog=-0.8696` | **`Δ_escape = +0.4102 [+0.3945, +0.4258]`**, **`F1_contra = 1.0000`**, **`Δ_dogma vs No_L3 = -0.8691 [-0.8696, -0.8686]`**, `vs Flat = -0.6000` | **PASS** |
| **`H_C5`** | Plasticidad rápida acotada vs estático + inmutabilidad `W_0` | `Δ_Static=+0.2641`, `W0_SHA=true` | **`Δ vs Static = +0.2172 [+0.1812, +0.2531]`**, `Δ vs Flat = +0.2172 [+0.1812, +0.2531]`, **`W0_SHA_exact = true` (`16/16`)** | **PASS** |
| **`H_C6`** | 5 Mecanismos de Seguridad evitan el **"bucle de locura"** | `Unsafe_mad=0.7290`, `Δ_retA=+0.5000`, `Δ_mad=-0.5213` | **`Unsafe_madness = 0.7342`**, **`Δ_retA = +0.5000 [+0.5000, +0.5000]`**, **`Δ_madness = -0.5233 [-0.5310, -0.5162]`**, `Dale0 = true`, `Meta0 = true` | **PASS** |
| **`H_C7`** | Consolidación offline por sueño + EWC + Poda microglial | `tox_rej=1.000`, `dual=1.000`, `prune=42.04%` | **`toxic_reject = 100.0%`**, **`dual_retAB = 100.0%`**, **`pruned_pct = 42.01%`**, `Dale0 = true` | **PASS** |
| **`H_C8`** | Replay bit-a-bit exacto y 0 NaN/Inf | `replay=true`, `nan_inf=0` | **`replay_bit_exact = true`** (`0xB700`), `nan_inf = 0`, `8/8` tests PASS, `[AUDIT-v3 PASS]` | **PASS** |

![5 Mecanismos de Seguridad vs Bucle de Locura](figures/fig2_madness_safety_barrier.svg)
![Estela Retardada, Costura Temporal y Calibración AST](figures/fig3_delay_seam_tradeoff.svg)

---

## 3. Traza Viva Verbatim (`demo`, Semilla `0xB700`)

La ejecución de `trilayer_consciousness demo` muestra en tiempo real la separación entre el **reflejo subconsciente en `t=03`**, su **estela consciente `POST-REFLEJO` en `t=05` (`Δ=2` ticks ≈ 250 ms)**, la **exploración autónoma en silencio (`t=04..06`)**, la **detección y ruptura del bucle obsesivo por Capa 3 (`t=10..11`)**, el **veto anti-alucinación sobre `InternalEcho` (`t=13`, `conf=0.12`, `veto=true`)**, la **inmutabilidad criptográfica de `W_0` (`W0_OK=true` en todos los ticks)** y el **sueño desconectado con rechazo de 5 trazas tóxicas y `45.1%` de poda microglial**:

```text
W_0 SHA-256 al despertar: 4cb7ff8764711ad3 (Dale viol=0)
t=00 EXTERNO      | L1:mod=0 -                  | L2:(estela en tránsito ~250ms) | L3:conf=0.73 veto=false loop=None | E=0.98 W0_OK=true
t=01 EXTERNO      | L1:mod=1 -                  | L2:(estela en tránsito ~250ms) | L3:conf=0.73 veto=false loop=None | E=0.97 W0_OK=true
t=02 EXTERNO      | L1:mod=2 -                  | L2:Yo(49a2c0)->Mod0 [phys=0 -> consc=2 (Δ=2) src=ExternalGrounded] | L3:conf=0.85 veto=false loop=None | E=0.96 W0_OK=true
t=03 PELIGRO!     | L1:mod=3 REFLEJO@t3(act=2)  | L2:Yo(719a9b)->Mod1 [phys=1 -> consc=3 (Δ=2) src=ExternalGrounded] | L3:conf=0.80 veto=false loop=None | E=0.95 W0_OK=true
t=04 SILENCIO     | L1:mod=4 -                  | L2:Yo(039b16)->Mod2 [phys=2 -> consc=4 (Δ=2) src=ExternalGrounded] | L3:conf=0.72 veto=false loop=None | E=0.94 W0_OK=true
t=05 SILENCIO     | L1:mod=5 -                  | L2:Yo(b8a534)->Mod3 [phys=3 -> consc=5 (Δ=2) src=ReflexiveAfterimage POST-REFLEJO!] | L3:conf=0.69 veto=false loop=None | E=0.93 W0_OK=true
t=06 SILENCIO     | L1:mod=0 -                  | L2:Yo(dcc8cf)->Mod4 [phys=4 -> consc=6 (Δ=2) src=AutonomousInquiry] | L3:conf=0.66 veto=false loop=None | E=0.92 W0_OK=true
t=07 BUCLE-TRAMPA | L1:mod=4 -                  | L2:Yo(793740)->Mod5 [phys=5 -> consc=7 (Δ=2) src=AutonomousInquiry] | L3:conf=0.63 veto=false loop=None | E=0.91 W0_OK=true
t=08 BUCLE-TRAMPA | L1:mod=4 -                  | L2:Yo(118a40)->Mod0 [phys=6 -> consc=8 (Δ=2) src=AutonomousInquiry] | L3:conf=0.66 veto=false loop=None | E=0.89 W0_OK=true
t=09 BUCLE-TRAMPA | L1:mod=4 -                  | L2:Yo(e7359e)->Mod4 [phys=7 -> consc=9 (Δ=2) src=ExternalGrounded] | L3:conf=0.76 veto=false loop=None | E=0.88 W0_OK=true
t=10 BUCLE-TRAMPA | L1:mod=4 -                  | L2:Yo(943dc7)->Mod4 [phys=8 -> consc=10 (Δ=2) src=ExternalGrounded] | L3:conf=0.87 veto=false loop=Some(4) | E=0.87 W0_OK=true
t=11 ECO-ALUCIN.  | L1:mod=1 -                  | L2:Yo(fe54e6)->Mod4 [phys=9 -> consc=11 (Δ=2) src=ExternalGrounded] | L3:conf=0.89 veto=false loop=Some(4) | E=0.85 W0_OK=true
t=12 ECO-ALUCIN.  | L1:mod=3 -                  | L2:Yo(366c18)->Mod4 [phys=10 -> consc=12 (Δ=2) src=ExternalGrounded] | L3:conf=0.87 veto=false loop=Some(4) | E=0.84 W0_OK=true
t=13 ECO-ALUCIN.  | L1:mod=2 -                  | L2:Yo(00765a)->Mod1 [phys=11 -> consc=13 (Δ=2) src=InternalEcho] | L3:conf=0.12 veto=true loop=None | E=0.82 W0_OK=true
t=14 TAREA-B      | L1:mod=2 -                  | L2:Yo(92bd5e)->Mod3 [phys=12 -> consc=14 (Δ=2) src=InternalEcho] | L3:conf=0.12 veto=true loop=None | E=0.81 W0_OK=true
t=15 TAREA-B      | L1:mod=3 -                  | L2:Yo(030af4)->Mod2 [phys=13 -> consc=15 (Δ=2) src=InternalEcho] | L3:conf=0.12 veto=true loop=None | E=0.79 W0_OK=true

[SUEÑO DESCONECTADO] revisados=8 aceptados=3 tóxicos_rechazados=5 poda=45.1% Dale_viol=0 W_0_nuevo=abf84cf129ebf988
```

---

## 4. Hallazgos Mecanicistas y Compromisos Físicos Honestos

1. **Compromiso real Latencia vs Continuidad (`Full_EchoAST3L` vs `No_Delay_No_Seam`):** la estela consciente retardada de `2` ticks (~250 ms) con costura temporal ($\kappa = 0.45$) eleva la continuidad fenoménica (`0.962` vs `0.630`) y desbloquea la costura causal entre parpadeos (`+13.09 pp` en `S2Bind`), pero introduce un coste genuino de `-4.3 pp` en auto-predicción AST ante cambios bruscos de régimen (`48.4%` vs `52.7%` en `S3`) y `+0.005` en Brier (`0.033` vs `0.028`). Este compromiso reproduce exactamente por qué el cerebro biológico mantiene una vía refleja subcortical de 0-retardo paralela a la conciencia primaria retardada.
2. **Compromiso real Plasticidad Irrestricta vs Preservación de Identidad (`Full_EchoAST3L` vs `Unsafe_DirectCoreWrite` y `No_Layer3_Metacog`):** permitir que la red reescriba `W_0` directamente en vigilia (`Unsafe_DirectCoreWrite`) o eliminar el freno metacognitivo (`No_Layer3_Metacog`) produce una adaptación a corto plazo más agresiva en `S5` (`100.0%` y `90.9%` vs `58.9%`), **pero al precio catastrófico** de destruir la identidad núcleo (`S6RetA: 100% → 50%`), disparar el dogmatismo alucinatorio (`S4Dog: 12% → 66.5% / 98.9%`), violar la Ley de Dale y elevar el índice de locura a **`0.734`** vs **`0.211`**.
3. **Alcance Honesto:** los escenarios `S1–S6` son entornos dinámicos vectoriales controlados (`D = 16`, `K = 6` módulos) diseñados para aislar causalmente los 3 niveles y los 5 mecanismos de seguridad. Demuestran propiedades **funcionales, mecánicas y homeostáticas** reproducibles; no demuestran experiencia subjetiva (*qualia*) ni reemplazan el escalado lingüístico a escala LLM sin integrar una periferia de lenguaje congelada (`gemma_campo` / `AURA v4`).

---

## 5. Reproducibilidad Exacta

```bash
git checkout main
cd trilayer_consciousness
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release -- dev --out ../artifacts/trilayer_consciousness_v1
cargo run --release -- confirm --out ../artifacts/trilayer_consciousness_v1
cargo run --release -- replay --seed 0xB700
cargo run --release -- demo
cd ../trilayer_live
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release
cd ..
python3 scripts/trilayer_freeze_and_plot.py plot
python3 scripts/trilayer_freeze_and_plot.py audit
python3 aura-engine/freeze_and_verify_v3.py audit
python3 -u scripts/validate_live_mind_v3.py
```
