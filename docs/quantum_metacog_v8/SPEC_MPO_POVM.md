# Especificación Técnica de Arquitectura: Motor de Metacognición Causal Basado en MPO, POVM y Control Zenón (Rust)

> **Instrucciones para el Agente de Implementación:**  
> Este documento define la arquitectura completa, las invariantes matemáticas, las estructuras de datos y los criterios de verificación para implementar un simulador/motor computacional en **Rust** de un subsistema metacognitivo finito ($S$) embebido en un sustrato causal unitario ($S \otimes E$). Implementa cada módulo respetando estrictamente las invariantes numéricas (hermiticidad, positividad, preservación de traza y causalidad local).

---

## 1. Visión General e Invariantes del Sistema

El sistema modela un universo discreto sin supervisor externo ni función de pérdida global. Dentro de este sustrato unitario, un subsistema finito ejecuta un bucle de inferencia interna mediante mediciones débiles (POVM/Kraus), compresión tensorial (MPO), retrodicción diferida y control homeostático de tasa de medición (régimen Zenón / Anti-Zenón).

### Invariantes Arquitectónicas Obligatorias
1. **Unitaridad del Sustrato:** La evolución global de fondo se realiza mediante puertas unitarias estrictamente locales $U$ ($U^\dagger U = I$) respetando un grafo causal (cono de luz discreto).
2. **Compresión de Estado (Anti-Explosión):** Nunca se instanciará una matriz de densidad densa completa de tamaño $d^N \times d^N$. El estado del subsistema $S$ se representa como un **Operador de Producto de Matrices (MPO)** con dimensión de enlace acotada $\chi \le \chi_{\max}$.
3. **Validez de Matriz de Densidad:** Tras cada actualización de Kraus y truncamiento SVD, el estado $\rho$ debe preservar $\mathrm{Tr}(\rho) = 1$ (tolerancia $10^{-9}$), hermiticidad ($\rho = \rho^\dagger$) y semidefinición positiva dentro del margen de truncamiento.
4. **Causalidad Estricta en Retrodicción:** La retrodicción no altera el pasado físico del sustrato; opera exclusivamente como un suavizado bayesiano/cuántico diferido sobre un búfer acotado de trazas débiles en la ventana $[t - \Delta, t]$.

---

## 2. Stack Tecnológico y Estructura del Proyecto (Rust)

Para evitar problemas de enlazado nativo con OpenBLAS/LAPACK en distintos entornos, se recomienda álgebra lineal en Rust puro de alto rendimiento.

### Dependencias recomendadas (`Cargo.toml`)
* `faer` (o `nalgebra` / `ndarray` + `faer-ext`): Álgebra lineal rápida en Rust puro con soporte para números complejos (`Complex<f64>`) y descomposición SVD eficiente.
* `num-complex`: Tipo base `Complex64`.
* `petgraph`: Representación del grafo causal dinámico y vecindarios locales.
* `rand` + `rand_chacha`: Generación determinista y reproducible de resultados de medición (regla de Born).
* `serde` + `serde_json`: Serialización de telemetría, trazas y configuraciones.
* `thiserror`: Manejo explícito de errores numéricos (p. ej., traza nula o divergencia SVD).

### Árbol de Módulos
```text
quantum_metacog/
├── Cargo.toml
└── src/
    ├── lib.rs
    ├── config.rs          # Hiperparámetros físicos y del árbitro (alpha, beta, gamma, chi_max)
    ├── substrate/
    │   ├── mod.rs
    │   ├── causal_graph.rs # Grafo causal dinámico y conos de luz locales
    │   └── unitary_qca.rs  # Puertas unitarias locales (evolución reversible)
    ├── state/
    │   ├── mod.rs
    │   ├── mpo.rs          # Estructura MPO, contracciones y cálculo de traza
    │   └── svd_truncate.rs # Compresión por SVD y cálculo de entropía de entrelazamiento
    ├── observation/
    │   ├── mod.rs
    │   ├── boundary.rs     # Partición S / E y auto-individuación (manta de Markov)
    │   ├── povm.rs         # Operadores de Kraus débiles M_m y actualización de estado
    │   └── retrodiction.rs # Búfer circular y suavizado sobre diamantes causales
    ├── arbiter/
    │   ├── mod.rs
    │   └── zeno_control.rs # Controlador (alpha, beta, gamma) Zenón / Anti-Zenón
    └── runtime/
        ├── mod.rs
        └── engine.rs       # Bucle principal de ejecución por ticks y telemetría
```

---

## 3. Especificación Matemática y de Módulos

### 3.1. Sustrato Causal y Evolución Unitaria (`substrate/`)
* **Grafo:** Cada nodo $i \in V$ posee una dimensión física local $d$ (por defecto $d = 2$, equivalente a un qubit/bit complejo).
* **Evolución:** En cada paso temporal $t \to t+1$, se aplica una capa de puertas unitarias locales de dos cuerpos $U_{ij} \in U(d^2)$ sobre aristas disjuntas (esquema *brickwork* / Trotter-Suzuki de segundo orden) para garantizar propagación estrictamente local con velocidad máxima $c = 1$ arista/tick.
* **Regla sobre el MPO:** Aplicar $U_{ij}$ sobre los sitios $i, j$ del estado equivale a la conjugación:
  $$\rho \mapsto U_{ij} \rho U_{ij}^\dagger$$

### 3.2. Representación de Estado MPO (`state/mpo.rs`)
Un MPO sobre $N$ sitios activos del subsistema $S$ se almacena como un vector de tensores de rango 4:
$$W^{[k]} \in \mathbb{C}^{\chi_{k-1} \times d \times d \times \chi_k}$$
donde:
* $\chi_{k-1}, \chi_k$ son las dimensiones de enlace (*bond dimensions*) izquierda y derecha (con $\chi_0 = \chi_N = 1$).
* Los dos índices internos de tamaño $d$ corresponden al índice físico *ket* ($s_k$) y *bra* ($s'_k$).

**Compresión SVD (`svd_truncate.rs`):**
Tras aplicar una puerta de dos sitios o un operador POVM no local, la dimensión de enlace crece. Se debe aplicar una descomposición SVD sobre el tensor combinado y truncar reteniendo como máximo $\chi_{\max}$ valores singulares $\sigma_r$ tales que $\sigma_r > \epsilon_{\text{svd}}$ (p. ej. $10^{-10}$).
* **Métrica clave:** Los valores singulares normalizados en el corte entre $S$ y $E$ proporcionan directamente la entropía de entrelazamiento (proxy del "rastro térmico" perdido en la frontera):
  $$S_{\text{ent}} = -\sum_r \tilde{\sigma}_r^2 \ln(\tilde{\sigma}_r^2)$$

### 3.3. Lámpara de Atención: POVM Débil y Actualización de Kraus (`observation/povm.rs`)
Para evitar colapsos proyectivos destructivos, la observación sobre un nodo focal $k$ utiliza operadores de Kraus parametrizados por una **fuerza de medición** $\lambda \in [0, 1]$:
* $\lambda \to 0$: Medición ultradébil (casi nula perturbación, mínima extracción de información).
* $\lambda \to 1$: Medición proyectiva fuerte (colapso clásico).

Para $d = 2$ y dos resultados $m \in \{0, 1\}$, los operadores de Kraus débiles se definen como:
$$M_0(\lambda) = \sqrt{\frac{1 + \lambda}{2}} |0\rangle\langle 0| + \sqrt{\frac{1 - \lambda}{2}} |1\rangle\langle 1|$$
$$M_1(\lambda) = \sqrt{\frac{1 - \lambda}{2}} |0\rangle\langle 0| + \sqrt{\frac{1 + \lambda}{2}} |1\rangle\langle 1|$$
*(Verificación obligatoria: $M_0^\dagger M_0 + M_1^\dagger M_1 = I$).*

**Paso de actualización:**
1. Calcular probabilidades locales: $p(m) = \mathrm{Tr}(M_m^\dagger M_m \rho)$.
2. Muestrear el resultado $m$ con el RNG determinista según $p(m)$.
3. Calcular la sorpresa informacional: $\mathcal{S}_m = -\ln(p(m))$.
4. Actualizar el tensor local $W^{[k]}$ y renormalizar:
   $$\rho' = \frac{M_m \rho M_m^\dagger}{p(m)}$$

### 3.4. Árbitro Metacognitivo Zenón / Anti-Zenón (`arbiter/zeno_control.rs`)
El árbitro regula la atención sin supervisión externa manteniendo al subsistema en el borde crítico entre el congelamiento (Zenón) y la disolución en ruido (Anti-Zenón).

Mantiene un vector de pesos de atención por nodo $k$ y tres parámetros de control:
* $\alpha$ (**Sensibilidad a la sorpresa**): Incrementa la fuerza de medición $\lambda_k$ y la prioridad de foco cuando $\mathcal{S}_m$ supera el umbral basal.
* $\beta$ (**Acoplamiento de estabilización / Zenón**): Aumenta la frecuencia de muestreo sobre nodos cuya coherencia interna se desea preservar en memoria de trabajo.
* $\gamma$ (**Inhibición de retorno / Anti-Zenón**): Penalización acumulativa $I_k(t)$ que crece cada vez que el nodo $k$ es medido consecutivamente y decae exponencialmente cuando no se mide:
  $$I_k(t+1) = (1 - \delta) I_k(t) + \gamma \cdot \mathbb{I}[\text{medido}(k, t)]$$

La fuerza de medición efectiva para el siguiente tick en el nodo $k$ se modula como:
$$\lambda_k(t+1) = \mathrm{clamp}\!\left(\lambda_{\text{base}} + \alpha \mathcal{S}_k(t) + \beta C_k(t) - I_k(t),\ \lambda_{\min},\ \lambda_{\max}\right)$$
donde $C_k(t)$ es la coherencia/estabilidad local del nodo.

### 3.5. Búfer de Retrodicción Diferida (`observation/retrodiction.rs`)
Implementa un `VecDeque<CausalRecord>` de capacidad fija $\Delta$ (ventana temporal del diamante causal).
* En cada tick $t$, guarda una instantánea comprimida: `(t, nodo_k, lambda, resultado_m, sorpresa, traza_local)`.
* Al ocurrir una observación fuerte o de alta sorpresa en $t$, ejecuta un pase hacia atrás sobre $[t - \Delta, t]$ usando un operador de efecto retrodictivo $E_t$ (análogo al formalismo de dos estados / suavizado de Rauch-Tung-Striebel cuántico) para estimar el peso de las trayectorias intermedias y ajustar los parámetros $(\alpha, \beta, \gamma)$ del árbitro en el siguiente ciclo.

### 3.6. Frontera Dinámica $S / E$ (`observation/boundary.rs`)
Para no fijar de forma estática qué nodos pertenecen al subsistema $S$, el módulo evalúa periódicamente la información mutua o entropía de enlace entre los nodos del borde de $S$ y sus vecinos en $E$:
* Si un nodo de $E$ supera un umbral de correlación con $S$ (y no excede el presupuesto computacional $N_{\max}$), se absorbe en el MPO.
* Si un nodo interno de $S$ cae en decoherencia total (entropía máxima, acoplamiento nulo con el foco), se aplica una **traza parcial** sobre ese sitio y se expulsa de vuelta a $E$.

---

## 4. Interfaces y Firmas Principales en Rust

El agente debe adherirse a los siguientes *traits* y estructuras base para mantener el desacoplamiento entre el álgebra tensorial y la lógica metacognitiva:

```rust
use num_complex::Complex64;

pub type NodeId = usize;

/// Tensor de rango 4 para un sitio del MPO: [chi_left, d_ket, d_bra, chi_right]
pub struct MpoSite {
    pub chi_left: usize,
    pub d: usize,
    pub chi_right: usize,
    pub data: Vec<Complex64>,
}

pub struct MpoState {
    pub sites: Vec<MpoSite>,
    pub max_bond_dim: usize,
    pub svd_cutoff: f64,
}

pub trait QuantumState {
    fn trace(&self) -> Complex64;
    fn apply_local_unitary(&mut self, site_a: usize, site_b: usize, gate: &[Complex64]);
    fn apply_kraus(&mut self, site: usize, op: &[Complex64]) -> Result<f64, StateError>;
    fn entanglement_entropy(&self, bond_index: usize) -> f64;
    fn partial_trace_site(&mut self, site: usize) -> Result<(), StateError>;
}

pub struct ArbiterParams {
    pub alpha: f64, // Peso de sorpresa
    pub beta: f64,  // Peso de estabilización Zenón
    pub gamma: f64, // Inhibición de retorno (Anti-Zenón)
    pub decay: f64, // Tasa de decaimiento de inhibición
}

pub struct MeasurementDecision {
    pub target_site: usize,
    pub strength_lambda: f64,
}

pub trait MetacognitiveArbiter {
    fn select_focus(&mut self, state: &dyn QuantumState, tick: u64) -> MeasurementDecision;
    fn update_from_outcome(&mut self, site: usize, surprise: f64, entropy_delta: f64);
    fn apply_retrodiction_correction(&mut self, trajectory_error: f64);
}
```

---

## 5. Ciclo de Ejecución por Tick (`runtime/engine.rs`)

Cada iteración `engine.step()` debe ejecutar exactamente esta secuencia determinista:

1. **Evolución Unitaria de Fondo:** Aplicar la capa de puertas unitarias locales del sustrato sobre el MPO (con compresión SVD inmediata).
2. **Selección de Foco:** Consultar a `arbiter.select_focus(&state, tick)` para obtener `(target_site, strength_lambda)`.
3. **Construcción del POVM:** Instanciar $\{M_0(\lambda), M_1(\lambda)\}$ según $\lambda$.
4. **Medición Débil y Actualización:** Calcular $p(m)$, muestrear $m$, aplicar $M_m$ al MPO, renormalizar y registrar la sorpresa $\mathcal{S}_m$ y el cambio de entropía $\Delta S_{\text{ent}}$.
5. **Registro y Retrodicción:** Insertar el evento en el `RetrodictionBuffer`. Si $\mathcal{S}_m > \mathcal{S}_{\text{umbral}}$ o el búfer completó una ventana $\Delta$, ejecutar el pase retrodictivo y notificar al árbitro.
6. **Actualización del Árbitro y Frontera:** Actualizar $I_k(t)$ (inhibición $\gamma$) y, cada $K$ ticks, evaluar la frontera $S / E$ para absorber o trazar nodos.
7. **Telemetría:** Emitir métricas estructuradas (`tick`, `trace_err`, `max_bond_dim`, `entanglement_entropy`, `surprise`, `lambda`, `regime_metric`).

---

## 6. Suite de Pruebas e Invariantes de Verificación

El agente no debe considerar completa la implementación hasta que pasen todas estas pruebas unitarias y de integración (`cargo test`):

1. **`test_povm_completeness`:** Verificar que para todo $\lambda \in [0, 1]$, $\sum_m M_m^\dagger(\lambda) M_m(\lambda) = I$ con error $< 10^{-12}$.
2. **`test_mpo_trace_and_hermiticity`:** Tras 100 ticks aleatorios de puertas unitarias + mediciones débiles + truncamientos SVD, verificar $|\mathrm{Tr}(\rho) - 1.0| < 10^{-7}$ y $\|\rho - \rho^\dagger\|_F < 10^{-7}$ en instancias pequeñas ($N \le 4$) donde se puede reconstruir la matriz densa de referencia.
3. **`test_zeno_freezing_regime`:** Configurar $\gamma = 0$ y $\lambda \to 0.95$ sobre un sitio sometido a rotación unitaria continua $R_x(\theta)$. Verificar que la probabilidad de permanecer en el estado inicial se congela (tasa de transición tiende a $0$).
4. **`test_antizeno_escape_regime`:** Activar $\gamma > 0$ con decaimiento moderado. Verificar que el foco abandona el sitio congelado y la entropía/exploración del subsistema aumenta sin colapsar a ruido máximo.
5. **`test_svd_truncation_bound`:** Verificar que la dimensión de enlace nunca excede `max_bond_dim` ($\chi_{\max}$) y que el error de truncamiento acumulado se reporta correctamente.
6. **`test_retrodiction_determinism`:** Ejecutar dos simulaciones con la misma semilla `ChaCha8Rng` y comprobar bit a bit la identidad de las trazas y decisiones del árbitro.

---

## 7. Hoja de Ruta de Implementación (Para el Agente)

Ejecutar en el siguiente orden estricto, validando con `cargo test` al finalizar cada fase:

* **Fase 1 (Núcleo Tensorial):** Implementar `MpoSite`, `MpoState`, contracción de traza, aplicación de operadores de 1 y 2 sitios, y `svd_truncate.rs`. Validar contra matrices densas para $N = 2, 3, 4$.
* **Fase 2 (Sustrato y POVM):** Implementar `unitary_qca.rs` y `povm.rs` con operadores de Kraus débiles y muestreo determinista.
* **Fase 3 (Árbitro y Retrodicción):** Implementar `zeno_control.rs` ($\alpha, \beta, \gamma$) y `retrodiction.rs`. Validar los regímenes Zenón y Anti-Zenón.
* **Fase 4 (Frontera Dinámica y Motor):** Implementar `boundary.rs` (traza parcial y absorción) y `engine.rs` con salida de telemetría JSON para graficar la dinámica de fase.