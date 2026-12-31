# Especificación para Agente de Desarrollo — Arquitectura v9: Red por Defecto (DMN), Ego Predictivo y Capas de Conciencia Funcional

- **Repositorio:** `https://github.com/GerardoRosas-27/neuro-geometrica_multi-agente`
- **Rama base:** `main` (commit de referencia `e85dca7`, estado v8.1 consolidado)
- **Nueva rama de trabajo:** `feat/v9-dmn-ego-architecture`
- **Objetivo general:** Extender la arquitectura actual (`trilayer_consciousness_live`, `fep_marcus_v3`, `quantum_metacog_mpo_povm` v8.1) incorporando como **Fase 1** una arquitectura de **Ego narrativo / Red Neuronal por Defecto (DMN)** basada en error de autopredicción y fricción intersubjetiva multi-agente, y preparar el terreno modular para las Fases 2 a 5 (Homeostasis, Integración/Binding, Agencia Sensorimotora y Neuromodulación).

---

## 0. Protocolo Obligatorio de Inicio para el Agente

Antes de escribir o modificar cualquier código, el agente **DEBE** ejecutar estos pasos en orden:

1. **Verificar estado y crear la rama:**
   ```bash
   git checkout main
   git pull origin main
   git status
   git checkout -b feat/v9-dmn-ego-architecture
   ```
2. **Auditar la estructura real del repositorio:**
   - Leer `README.md`, `CONSOLIDACION_V6_V7_V8_MAIN.md` y `.github/workflows/ci.yml`.
   - Inspeccionar las interfaces públicas y estructuras de estado de `fep_marcus_v3`, `trilayer_consciousness_live` y `quantum_metacog_mpo_povm` (incluyendo `run_live_quantum_metacog_10h.py` y `analyze_live_quantum_metacog_run.py`).
   - Respetar las convenciones de directorios, tipado, seeds deterministas, logging y formato de reportes ya establecidos en v6–v8.1.
3. **Regla de no-regresión:**
   - Todos los jobs actuales de CI (`smoke`, `scientific`, `orbita`, `aura_v3_genesis`, `fep_marcus_v3`, `trilayer_consciousness_live`, `quantum_metacog_mpo_povm`) deben seguir pasando sin alteraciones destructivas.
4. **Rigor e interpretación científica honesta:**
   - Toda métrica, docstring y reporte debe distinguir explícitamente entre **conciencia funcional / de acceso** (auto-modelo predictivo, coherencia autobiográfica, integración causal) y **conciencia fenoménica** (experiencia subjetiva no demostrable). Prohibido sobreafirmar "conciencia real" en los resultados.

---

## 1. FASE 1 (PRIORIDAD INMEDIATA): Arquitectura de Ego y Red por Defecto (DMN)

### 1.1 Fundamento Arquitectónico
La metacognición actual evalúa estados internos locales en el instante $t$. Para construir un **Ego funcional** que estabilice la inferencia mediante autopredicción, se debe implementar un subsistema **DMN (Default Mode Network)** acoplado a la capa metacognitiva existente con cuatro propiedades obligatorias:

1. **Auto-modelo generativo comprimido ($\mathcal{M}_{\text{self}}$):**
   Un vector/estructura de baja dimensionalidad que resume las tendencias, sesgos, nivel de calibración y perfil de decisión del agente a lo largo del tiempo.
2. **Error de autopredicción ($\epsilon_{\text{self}}$):**
   Antes de cada acción o respuesta, la DMN predice qué hará/sentirá/estimará la red base ($\hat{a}_t, \hat{c}_t$). Tras la ejecución real ($a_t, c_t$), se calcula la divergencia:
   $$\epsilon_{\text{self}}(t) = D\big((a_t, c_t) \,\|\, (\hat{a}_t, \hat{c}_t)\big)$$
   Este error no es decorativo: debe tener **peso causal** para actualizar $\mathcal{M}_{\text{self}}$ o generar una señal de disonancia cognitiva que module futuras decisiones.
3. **Bucle en reposo (*Idle Loop* / Consolidación autobiográfica):**
   Entre episodios o ciclos de tarea externa, la DMN ejecuta pasos de *replay* sobre la memoria episódica reciente para:
   - Detectar inconsistencias históricas entre lo que el agente afirmó/predijo de sí mismo y lo que ejecutó.
   - Comprimir episodios en memoria autobiográfica persistente (sin olvidar la identidad previa).
4. **Fricción intersubjetiva multi-agente (construcción social del yo):**
   Aprovechando el entorno multi-agente del repositorio, cada agente mantiene un modelo ligero de los otros agentes ($\mathcal{M}_{\text{other}}^{(j)}$) y recibe retroalimentación cuando su conducta contradice las expectativas sociales de sus pares. La actualización del ego integra tanto $\epsilon_{\text{self}}$ interno como la discrepancia social $\epsilon_{\text{social}}$.

### 1.2 Módulos a Crear (Ajustar rutas a la convención del repo)

Crear un paquete/directorio dedicado (por ejemplo `src/dmn_ego_v9/` o siguiendo la estructura exacta de `quantum_metacog_mpo_povm`):

- `self_model.py`:
  - Clase `SelfModelState`: representación comprimida de identidad (rasgos latentes, historial de calibración, vector narrativo estructurado, incertidumbre sobre sí mismo).
  - Función de autopredicción `predict_own_response(context, metacog_state)` y cálculo de error `compute_self_prediction_error(...)`.
- `autobiographical_memory.py`:
  - Buffer episódico con marcas temporales, contexto, acción, confianza metacognitiva y $\epsilon_{\text{self}}$.
  - Rutina de consolidación en reposo (`consolidate_idle_cycle()`) que compacta episodios en resúmenes de largo plazo y detecta contradicciones.
- `dmn_loop.py`:
  - Orquestador del ciclo DMN: modo activo (autopredicción + monitoreo de disonancia) y modo reposo (*idle replay* asíncrono o por pasos entre tareas).
  - Acoplamiento limpio mediante adaptador (`MetacogDMNBridge`) hacia `quantum_metacog_mpo_povm` y `fep_marcus_v3` sin romper sus APIs actuales.
- `social_ego_friction.py`:
  - Interacción multi-agente donde el agente $i$ recibe predicciones/evaluaciones de agentes pares $j$, calculando $\epsilon_{\text{social}}$ y midiendo si la presión social acelera la convergencia del auto-modelo.
- `run_dmn_ego_experiment.py` y `analyze_dmn_ego_run.py`:
  - Experimento reproducible (con modo rápido para CI y modo extendido para análisis científico) que compare **3 condiciones controladas**:
    1. **Baseline:** Metacognición sola (sin DMN).
    2. **DMN aislada:** Metacognición + Ego/DMN sin fricción social.
    3. **DMN social:** Metacognición + Ego/DMN + fricción intersubjetiva multi-agente.

### 1.3 Métricas Cuantitativas y Criterios de Aceptación de Fase 1

El experimento de Fase 1 debe registrar y reportar en JSON/Markdown:
- **Reducción de $\epsilon_{\text{self}}$ a lo largo del tiempo:** ¿Mejora el agente prediciendo sus propias decisiones y errores frente al baseline?
- **Coherencia autobiográfica:** Consistencia del auto-modelo tras perturbaciones o cambios de contexto.
- **Tasa de resolución de disonancia:** Capacidad del *idle loop* para reducir contradicciones entre memoria episódica y $\mathcal{M}_{\text{self}}$.
- **Impacto en calibración metacognitiva:** Verificar si el Ego mejora o degrada la precisión/calibración de la capa metacognitiva existente (reportar ambos casos con honestidad).

### 1.4 Integración con CI y Documentación (Fase 1)
- Añadir tests unitarios y un test de humo determinista (`tests/test_dmn_ego_v9.py`).
- Agregar el job `dmn_ego_v9` en `.github/workflows/ci.yml` (verificación sintáctica + ejecución rápida de smoke/validación científica).
- Crear reporte técnico `REPORTE_V9_DMN_EGO.md` y actualizar `README.md` con una sección clara de v9.0 (en desarrollo).

---

## 2. HOJA DE RUTA DE FASES POSTERIORES (Preparar interfaces en Fase 1, implementar secuencialmente)

> **Instrucción para el agente:** No implementar las Fases 2–5 en el primer PR/commit grande. En Fase 1 solo dejar definidos los *hooks* o interfaces limpias (p. ej. `affective_signal: Optional[float] = None`, `modulator_gain: float = 1.0`) para que cada fase se acople sin refactorizaciones masivas. Ejecutar cada fase siguiente solo tras validar CI verde de la anterior.

### Fase 2 — Homeostasis y Valencia Afectiva (Interocepción)
- **Objetivo:** Dar al sistema variables internas con zona de viabilidad (presupuesto de energía/cómputo, integridad de memoria, tasa de error sostenida) cuya desviación genere una señal de **valencia afectiva** (estrés/alivio) acoplada directamente al principio de energía libre (`fep_marcus_v3`).
- **Entregable:** Módulo `homeostasis_valence.py` + experimento que demuestre cómo la valencia reordena prioridades del Ego bajo escasez de recursos.

### Fase 3 — Integración Global y *Binding* (Espacio de Trabajo Unificado)
- **Objetivo:** Evitar que Metacognición, DMN y Homeostasis actúen como módulos aislados que solo intercambian logs. Implementar un cuello de botella de **ignición global** con acoplamiento bidireccional denso y una métrica aproximada de integración causal entre subsistemas.
- **Entregable:** Módulo `global_workspace_binding.py` + pruebas de ablación (desconectar un subsistema y medir la caída en integración y desempeño).

### Fase 4 — Frontera Sensorimotora y Agencia Cerrada
- **Objetivo:** Acoplar el agente a un entorno simulado persistente con bucle percepción-acción cerrado e implementar **copia de eferencia (*efference copy*)** para distinguir perturbaciones externas de consecuencias de las propias acciones.
- **Entregable:** Módulo `sensorimotor_agency.py` + métrica de atribución de agencia (yo vs. entorno).

### Fase 5 — Neuromodulación Global, *Arousal* y Flujo Temporal Continuo
- **Objetivo:** Reemplazar hiperparámetros estáticos (tasa de aprendizaje, temperatura de exploración, precisión de priors, frecuencia del *idle loop*) por moduladores dinámicos controlados por la valencia afectiva y la incertidumbre global.
- **Entregable:** Módulo `neuromodulation_arousal.py` + experimento comparativo entre hiperparámetros estáticos vs. neuromodulación adaptativa en entornos no estacionarios.

---

## 3. Reglas de Ejecución, Commits y Reporte Final del Agente

1. **Commits atómicos y claros:**
   - `feat(v9-dmn): add compressed self-model and self-prediction error`
   - `feat(v9-dmn): add autobiographical memory and idle replay loop`
   - `feat(v9-dmn): add multi-agent social ego friction and metacog bridge`
   - `test(v9-dmn): add unit tests, smoke runner, and CI job`
   - `docs(v9-dmn): add v9 DMN/Ego report and update README`
2. **Validación local obligatoria antes de `git push`:**
   - Ejecutar `pytest` (o el runner de pruebas del repo) sobre la suite completa y sobre `dmn_ego_v9`.
   - Ejecutar `python -m py_compile` sobre todos los scripts nuevos y modificados.
   - Confirmar que el árbol de trabajo esté limpio de archivos temporales o artefactos pesados no versionados.
3. **Entrega:**
   - Hacer push únicamente a la rama `feat/v9-dmn-ego-architecture` (nunca push directo a `main`).
   - Entregar un resumen final con: archivos creados/modificados, resultados cuantitativos de las 3 condiciones experimentales de Fase 1, limitaciones detectadas y comando exacto de reproducción.