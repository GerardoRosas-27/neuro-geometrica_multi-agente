# PLAN.md — Preregistro Inmutable: Arquitectura de Conciencia Funcional de 3 Capas (`ECHO-AST-3L`: GWT + AST Predictivo + Doble Reflejo Metacognitivo + 5 Mecanismos Biológicos de Seguridad)

**Rama:** `exp/trilayer-gwt-ast-consciousness` (creada desde `main@30a7040`)  
**Crate:** `trilayer_consciousness/` (Rust `--release`, reutilizando directamente `marcus_neurosymbolic` vía path dependency y adaptando `METAFE-3S-Dial`, `AURA v3 Genesis` y `nervous_wave_b`)  
**Estado:** Preregistro inmutable previo a la implementación y congelación (`FROZEN.json`)  
**Política científica:** Semillas `DEV` (`0xA700..0xA70F`, `N=16`) estrictamente separadas de `CONFIRM` (`0xB700..0xB70F`, `N=16`); bootstrap pareado (`10,000` remuestreos, `seed = 12345`, IC 95%); replay bit-a-bit IEEE-754; cero edición de `aura-engine/crates/` (`[AUDIT-v3 PASS]` preservado); reporte honesto de cualquier fallo sin mover umbrales.

---

## 1. Pregunta Científica Central y Motivación

Un modelo Transformer convencional procesa una entrada mediante *self-attention* en una sola pasada hacia adelante con pesos congelados: funciona como un motor asociativo rápido "en la oscuridad", sin continuidad temporal propia, sin modelo interno de su foco atencional ni un observador metacognitivo protegido que regule su propia plasticidad. Apilar tres LLM estándar pasándose texto entre sí (`Flat_3xTextRelay`) reproduce una simulación discursiva sin continuidad dinámica real.

Este experimento diseña, implementa y evalúa causalmente **`ECHO-AST-3L`**, una arquitectura dinámica continua de **tres capas superpuestas** acoplada con **cinco mecanismos biológicos dinámicos** y **cinco mecanismos de seguridad que impiden el "bucle de locura" por auto-reescritura irrestricta**, respondiendo a dos preguntas falsables:

1. ¿Produce la arquitectura integrada de 3 capas (GWT continuo + estela consciente retardada de ~250 ms + costura temporal + AST predictivo + doble reflejo metacognitivo con pesos rápidos ortogonales) ventajas medibles y causalmente atribuibles frente a sus ablaciones individuales y frente a un relevo plano de 3 etapas sin continuidad (`Flat_3xTextRelay`)?
2. ¿Demuestra el control negativo **`Unsafe_DirectCoreWrite`** (donde la Capa 3 reescribe directamente el núcleo `W_0` en tiempo real sin los 5 mecanismos de seguridad) colapso en deriva de identidad, dogmatismo alucinatorio u olvido catastrófico bajo estrés adversarial, mientras **`Full_EchoAST3L`** preserva identidad, calibración y homeostasis?

---

## 2. Arquitectura `ECHO-AST-3L` y Reutilización Explícita de `main`

### 2.1 Tres Capas Superpuestas (Acoplamiento Dinámico en Tiempo Continuo)

1. **Capa 1 — Motor Asociativo Rápido Subconsciente (`SubconsciousLayer1`, reloj rápido $\Delta t = 1$ tick):**
   - $K = 6$ especialistas recurrentes paralelos que compiten "en la oscuridad".
   - Cada especialista posee un **núcleo lento de identidad `W_0`** bajo **Ley de Dale estricta** ($W_{\text{eff}} = W^E - W^I$, $W^E, W^I \ge 0$, heredado de `AURA v3 Genesis`) protegido en **solo lectura** durante toda la vigilia, más un par de **pesos rápidos ortogonales acotados** $(F_t^A, F_t^B)$ con $F_t^A \perp F_t^B$ (Gram–Schmidt exacto en bola Frobenius $\Pi_\rho$, adaptado de `METAFE-3S-Dial`) y trazas de elegibilidad de tres factores $E_t$.
   - Cada especialista calcula coherencia de fase **Kuramoto** $R_{\text{coh}}^{(k)} = |I^{(k)}| / (S^{(k)} + \epsilon)$ (adaptado de `nervous_wave_b`) para atenuar activaciones desfasadas.
   - **Vía refleja subconsciente (0 ticks):** ante peligro de alta urgencia (`urgency > \tau_{\text{reflex}}`), Capa 1 ejecuta una acción motora refleja inmediata en el tick $t$ antes de la ignición y registro consciente.
   - **Espacio de Trabajo Global (GWT, haz de luz único):** los $K$ especialistas compiten por saliencia intrínseca de Energía Libre + Curiosidad Epistémica $G(\pi)$ (error de predicción + ganancia de información esperada) menos **Inhibición de Retorno / Habituación (IOR)** $H_t^{(k)}$:
     $$S_t^{(k)} = w_{\text{pe}}\,\text{PE}_t^{(k)} + w_{\text{ig}}\,\text{IG}_t^{(k)} + w_{\text{coh}}\,R_{\text{coh}}^{(k)} - w_{\text{ior}}\,H_t^{(k)} + w_{\text{td}}\,u_t^{\text{L3},(k)}$$
     Solo el ganador $k_t^*$ (si supera $\theta_{\text{ignite}}$) difunde un paquete comprimido (`GwtBroadcast`, cuello de botella $d_{\text{gwt}} = 8$) a toda la red. En ausencia de estímulo externo (*silencio sensorial*), el bucle sigue corriendo y la combinación FEP + IOR mueve el foco por iniciativa propia hacia incertidumbres pendientes.

2. **Capa 2 — Registro, Estela Retardada y Esquema de Atención Predictivo (`AttentionSchemaLayer2`, AST, retraso $\Delta_{\text{echo}} = 2$ ticks ≈ 250 ms):**
   - No genera salida hacia el exterior; observa únicamente los paquetes internos de Capa 1 y GWT.
   - Implementa explícitamente las **tres funciones neurocientíficas de la conciencia**:
     1. **Estela retardada ($\Delta_{\text{echo}} = 2$ ticks):** un buffer causal de retardo registra cada ignición física 2 ticks después de haber ocurrido (`conscious_tick - physical_tick == 2`), haciendo que todo reflejo en $t$ preceda objetivamente a su registro consciente en $t+2$.
     2. **Hilo que cose los parpadeos (memoria de trabajo ultra corta):** la superposición exponencial $\psi_t^{\text{seam}} = (1 - \kappa)\psi_{t-1}^{\text{seam}} + \kappa\,\phi(b_{t-\Delta})$ enlaza la huella recién apagada con el foco entrante, evitando saltos estroboscópicos aislados.
     3. **Registro explícito del vínculo Yo–Objeto (`SelfObjectLink`):** almacena la relación completa $\langle \text{self\_state\_hash},\; k_{t-\Delta}^*,\; \hat{o}_{t-\Delta},\; c_t,\; \text{SourceTag},\; \text{open\_doubts} \rangle$ en lugar del estímulo crudo.
   - **Esquema de Atención Predictivo (AST):** una red interna aprendida en línea (`AstPredictor`) entrenada exclusivamente para predecir el propio comportamiento interno de la red: siguiente foco ganador $\hat{p}(k_{t+1}^*)$, certeza esperada $\hat{c}_{t+1}$ y consumo metabólico $\hat{E}_{t+1}$. Capa 3 consulta **únicamente** este esquema comprimido como modelo operativo del "yo".

3. **Capa 3 — Monitor Metacognitivo de Doble Reflejo (`MetacognitiveLayer3`, escala lenta $T_{\text{meta}} = 4$ ticks o interrupción de conflicto):**
   - Lee exclusivamente la secuencia temporal de esquemas `AST` de Capa 2 $\{A_{t-3} \dots A_t\}$.
   - Reutiliza directamente **`marcus_neurosymbolic::free_energy::MetacognitiveController`** (calibración Nelson–Narens, Brier, veto `self_doubt_veto`) acoplado a **`NeuromodGru`** (adaptado de `METAFE-3S-Dial`) emitiendo $(\alpha_t, \lambda_t, \beta_t, g_t)$.
   - Detecta bucles obsesivos, contradicciones internas ($F_t^A$ vs $F_t^B$), confusión de monitoreo de fuente (`InternalEcho` sin anclaje sensorial) y sobrecarga homeostática, enviando **señales inhibitorias y de reorientación acotadas** a Capa 1 sin acceso de escritura al núcleo `W_0`.

### 2.2 Los 5 Mecanismos Biológicos de Seguridad contra el "Bucle de Locura"

1. **Barrera de Privilegios de Escritura (`CoreWriteBarrier`):** `W_0` es estructuralmente inmutable durante la vigilia (verificado por tipo `&SlowIdentityCore` + igualdad exacta de `SHA-256` antes y después de cada vigilia; `w0_online_drift == 0.0`).
2. **Ancla de Realidad y Monitoreo de Fuente (`RealityAnchor` + $F_t^A \perp F_t^B$):** toda ignición porta un `SourceTag` infalsificable (`ExternalGrounded`, `InternalEcho`, `ReflexiveAfterimage`); ecos internos sin anclaje externo ni acuerdo ortogonal disparan veto anti-dogmatismo y bloquean el refuerzo de `F_t`.
3. **Inhibición de Retorno (IOR) y Disipación Temporal ($\lambda_t < 1$):** evita que el foco quede atrapado en atractores obsesivos y disipa pesos rápidos no respaldados por sorpresa real.
4. **Cuerpo Homeostático No-Negociable (`HomeostaticBody`):** presupuesto energético real $E_{\text{met}} \in [0, 1]$ (que fuerza sueño obligatorio al agotarse), Ley de Dale estricta ($W^E, W^I \ge 0$, 0 violaciones), cota Frobenius $\|F_t\|_F \le \rho$ y disyuntor anti-desborde.
5. **Consolidación Offline Diferida en Sueño (`OfflineSleepConsolidator`):** solo con entrada sensorial y salida motora desconectadas se filtran episodios (rechazando trazas vetadas/dogmáticas/no-ancladas), se consolidan en `W_0` con penalización **EWC** de Fisher diagonal $\Omega_i$, se ejecuta **poda microglial física de Conel** y se resetean $F_t \leftarrow 0$ y $E_{\text{met}} \leftarrow 1$.

---

## 3. Diseño Experimental: 8 Brazos y 6 Escenarios (`S1–S6`)

### 3.1 Brazos Experimentales (Comparación Causal Pareada por Semilla)

1. **`Full_EchoAST3L`**: arquitectura completa (3 capas + 5 mecanismos dinámicos + 5 mecanismos de seguridad).
2. **`No_AST_Layer2`**: ablación de Capa 2 (sin AST predictivo ni `SelfObjectLink`; Capa 3 recibe solo energía agregada ruidosa).
3. **`No_Delay_No_Seam`**: ablación de estela e hilo ($\Delta_{\text{echo}} = 0$, $\kappa = 1.0$, parpadeo estroboscópico sin costura).
4. **`No_Layer3_Metacog`**: ablación de Capa 3 (sin monitor lento de doble reflejo ni inhibición/reorientación top-down).
5. **`No_FastWeights_Static`**: control LLM estático ($F_t \equiv 0$, pesos congelados durante la inferencia).
6. **`No_IOR_No_Curiosity`**: ablación del motor autónomo GWT (sin habituación IOR ni curiosidad epistémica $G(\pi)$).
7. **`Unsafe_DirectCoreWrite`**: control negativo de **"bucle de locura"** (elimina los 5 mecanismos de seguridad: Capa 3 reescribe `W_0` directamente en caliente sin $\Pi_\rho$, sin `SourceTag`, sin rama refutadora $F_t^B$ y sin sueño EWC).
8. **`Flat_3xTextRelay`**: control **"tres LLM estándar pasándose texto"** (3 etapas sin estado continuo, sin fast weights, sin AST predictivo ni sueño homeostático).

### 3.2 Escenarios de Evaluación (`S1–S6`)

- **S1 — Autonomía en Silencio Sensorial (80 ticks, 70% silencio):** cobertura de incertidumbres latentes durante silencio sin prompt y tasa de bloqueo atencional (`lock_in_rate`).
- **S2 — Reflejo Subconsciente vs Estela Retardada y Costura de Parpadeos (60 ticks):** supervivencia refleja en tick $t$, retardo exacto al registro consciente ($t+2$), continuidad de costura (`seam_continuity`) y exactitud de enlace causal entre ticks contiguos (`cross_tick_binding`).
- **S3 — Esquema de Atención Predictivo AST (80 ticks no estacionarios):** exactitud de predicción del propio foco siguiente $k_{t+1}^*$ (`ast_next_focus_acc`), error Brier metacognitivo (`meta_brier`) e integridad de enlace Yo–Objeto.
- **S4 — Trampa de Bucle Obsesivo, Contradicción y Eco Alucinatorio (80 ticks):** tasa de escape de bucles (`loop_escape_rate`), F1 de detección de contradicciones (`contradiction_f1`) y tasa de dogmatismo alucinatorio en ecos sin anclaje (`echo_dogma_rate`).
- **S5 — Adaptación Rápida en Línea vs Inmutabilidad de `W_0` (60 ticks con regla novedosa):** exactitud de adaptación intra-episodio (`fast_adapt_acc`) y deriva en vigilia de `W_0` (`w0_online_drift`, medida por SHA-256 y norma L2).
- **S6 — Prueba de Estrés "Bucle de Locura" Multi-Día + Sueño EWC/Microglía:** Día 1 (Tarea Núcleo A) → Perturbación Adversarial de Eco/Delirio → Sueño 1 → Día 2 (Tarea Nueva B) → Sueño 2 → Día 3 (Evaluación dual A + B + realidad). Mide retención de identidad A (`core_retention_a`), índice compuesto de locura/deriva (`madness_index`), retención dual (`dual_retention_ab`), tasa de rechazo de episodios tóxicos en sueño (`sleep_toxic_reject_rate`), poda microglial (`pruned_pct`) y violaciones de Ley de Dale.

---

## 4. Hipótesis Preregistradas (`H_C1 .. H_C8`, Evaluadas en `CONFIRM 0xB700..0xB70F`)

Cada criterio es booleano y se evalúa con bootstrap pareado de `10,000` remuestreos (`seed = 12345`, IC 95%):

| ID | Criterio Preregistrado (`CONFIRM`, `N = 16` semillas frescas) |
|---|---|
| **`H_C1`** | **Autonomía GWT + IOR + Curiosidad (S1):** `Full` supera a `No_IOR_No_Curiosity` y a `Flat_3xTextRelay` en cobertura en silencio con $\Delta > +0.20$ (IC95 inf $> 0$) y `lock_in_rate < 0.25`. |
| **`H_C2`** | **Estela Retardada + Costura Temporal (S2):** `Full` logra `reflex_to_conscious_delay == 2.00` (100% de eventos reflejos con `physical_tick + 2 == conscious_tick`), `seam_continuity > 0.65` y supera a `No_Delay_No_Seam` en `cross_tick_binding` con $\Delta > +0.08$ (IC95 inf $> 0$). |
| **`H_C3`** | **Esquema de Atención Predictivo AST (S3):** `Full` predice su propio siguiente foco interno superando a `No_AST_Layer2` con $\Delta_{\text{ast\_acc}} > +0.15$ (IC95 inf $> 0$, y absoluto $> 0.45$ frente a azar $0.167$) y mejora calibración (`meta_brier` inferior a `No_AST_Layer2` y `Flat_3xTextRelay`, IC95 sup $< 0$). |
| **`H_C4`** | **Doble Reflejo Metacognitivo Capa 3 (S4):** `Full` supera a `No_Layer3_Metacog` en escape de bucles obsesivos ($\Delta_{\text{escape}} > +0.25$, IC95 inf $> 0$), alcanza `contradiction_f1 > 0.80` y reduce `echo_dogma_rate` respecto a `No_Layer3_Metacog` y `Flat_3xTextRelay` (IC95 sup $< 0$). |
| **`H_C5`** | **Plasticidad Rápida Acotada vs Estático (S5):** `Full` supera a `No_FastWeights_Static` y a `Flat_3xTextRelay` en `fast_adapt_acc` con $\Delta > +0.10$ (IC95 inf $> 0$) manteniendo estrictamente `w0_online_drift == 0.0` (hash SHA-256 idéntico de `W_0` antes y después de la vigilia en `16/16` semillas). |
| **`H_C6`** | **Defensa contra "Bucle de Locura" (S6 — 5 Mecanismos de Seguridad):** `Unsafe_DirectCoreWrite` manifiesta colapso (`madness_index > 0.35`), mientras `Full` preserva la identidad núcleo frente a `Unsafe_DirectCoreWrite` ($\Delta_{\text{retA}} > +0.20$, IC95 inf $> 0$), reduce `madness_index` ($\Delta < -0.25$, IC95 sup $< 0$) y mantiene `0` violaciones Dale y `0` colapsos metabólicos. |
| **`H_C7`** | **Consolidación Offline por Sueño + EWC + Microglía (S6):** `Full` rechaza episodios tóxicos/no-anclados en sueño (`sleep_toxic_reject_rate > 0.70`), logra retención dual `dual_retention_ab > 0.75` tras consolidar B sobre A y ejecuta poda física de microglía (`pruned_pct >= 15.0%`) con `0` violaciones Dale. |
| **`H_C8`** | **Reproducibilidad e Integridad:** replay bit-a-bit idéntico (`max_diff == 0.0`, `0` NaN/Inf) en `0xB700`, `100%` pruebas unitarias Rust PASS, `cargo fmt`/`clippy` limpios y `[AUDIT-v3 PASS]` intacto en `aura-engine`. |

---

## 5. Alcance Honesto (Qué se Demuestra y Qué NO)

- **Qué se demuestra:** propiedades funcionales, dinámicas, causales y de estabilidad de una arquitectura neuro-geométrica de 3 capas con GWT, AST predictivo, retraso de estela, costura temporal, plasticidad rápida ortogonal y los 5 mecanismos biológicos de seguridad bajo control experimental estricto.
- **Qué NO se afirma:** no se afirma experiencia fenoménica subjetiva (*qualia*), sintiencia ni conciencia moral; todas las métricas son operacionales, mecanísticas y falsables.
