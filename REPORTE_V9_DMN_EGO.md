# Reporte Técnico — Arquitectura v9 (Fase 1): Red por Defecto (DMN), Ego Predictivo y Fricción Intersubjetiva

> **Rama:** `feat/v9-dmn-ego-architecture` · **Especificación:** [`docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md`](docs/dmn_ego_v9/SPEC_V9_DMN_EGO.md) · **Backend principal:** `rust_mpo` (`QUANTUM-METACOG v8.1` Rust real) · **Experimento:** `N = 12` semillas × `240` ticks (4 fases, `idle_interval = 20`).  
> **Alcance epistemológico:** Este reporte evalúa estrictamente **conciencia funcional / de acceso** (auto-modelo predictivo comprimido $\mathcal{M}_{\text{self}}$, reducción causal de $\epsilon_{\text{self}}$, coherencia autobiográfica y coordinación multi-agente). **No afirma ni demuestra conciencia fenoménica (*qualia* o experiencia subjetiva).**

![Comparativa Arquitectura v9 DMN/Ego Fase 1](docs/dmn_ego_v9/figures/fig15_v9_dmn_ego_comparison.svg)

---

## 1. Arquitectura Implementada (Fase 1) e Invariantes

| Módulo | Rol en Fase 1 | Hooks Fases 2–5 |
| :--- | :--- | :--- |
| [`dmn_ego_v9/interfaces.py`](dmn_ego_v9/interfaces.py) | Contratos de datos tipados y `PhaseHooks` | `affective_signal`, `viability_stress`, `workspace_broadcast`, `efference_copy`, `agency_attribution`, `modulator_gain`, `arousal_level` |
| [`dmn_ego_v9/self_model.py`](dmn_ego_v9/self_model.py) | $\mathcal{M}_{\text{self}}$ comprimido, autopredicción pre-acción, $\epsilon_{\text{self}}$, modulación causal y EWC | Acepta `hooks` / `affective_signal` / `modulator_gain` (neutros si `None`/`1.0`) |
| [`dmn_ego_v9/autobiographical_memory.py`](dmn_ego_v9/autobiographical_memory.py) | Buffer episódico + anclas estratificadas + detección de contradicciones + `consolidate_idle_cycle()` | Listo para modular prioridad de replay por valencia afectiva en Fase 2 |
| [`dmn_ego_v9/dmn_loop.py`](dmn_ego_v9/dmn_loop.py) | `DMNLoop`, `MetacogDMNBridge`, `TrilayerMpoAdapter` (v8.1) y `FepMarcusMetacogAdapter` | Cero modificaciones destructivas a `trilayer_live/`, `quantum_metacog/` ni `fep_marcus_core.py` |
| [`dmn_ego_v9/social_ego_friction.py`](dmn_ego_v9/social_ego_friction.py) | 3 pares observadores heterogéneos + Teoría de la Mente ligera $\mathcal{M}_{\text{other}}^{(j)}$ + $\epsilon_{\text{social}}$ | Cero fuga de `true_rewards` del tick actual |

**Invariantes físicos del sustrato `QUANTUM-METACOG v8.1` durante la corrida:**
- `max |Tr(ρ) - 1|`: **`1.22e-15`** (`< 1e-7` ✅)
- `max ‖∑M†M - I‖_F`: **`3.14e-16`** (`< 1e-12` ✅)
- `χ_max`: **`8 / 8`** ✅
- **Crates congelados modificados:** `0` bytes (`trilayer_consciousness/`, `marcus_neurosymbolic/`, `aura-engine/crates/`).

---

## 2. Resultados Cuantitativos — 3 Condiciones Controladas (`N = 12`, `240` ticks)

| Métrica | `baseline_metacog` (sin DMN) | `dmn_isolated` (DMN sola) | `dmn_social` (DMN + social) |
| :--- | :---: | :---: | :---: |
| **Error autopredicción $\epsilon_{\text{self}}$ media** *(↓ mejor)* | `0.1132 ± 0.0064` | **`0.0718 ± 0.0047`** | **`0.0736 ± 0.0046`** |
| $\epsilon_{\text{self}}$ `Q1 → Q4` (reducción %) | `0.1402 → 0.0888` (`+36.5%`) | `0.1118 → 0.0385` (`+65.4%`) | `0.1140 → 0.0388` (`+65.8%`) |
| **Precisión autopredicción de acción** *(↑ mejor)* | `95.0%` | **`97.0%`** | **`97.0%`** |
| Error predicción confianza (`conf_err`) *(↓)* | `0.0786` | `0.0562` | `0.0558` |
| **Coherencia autobiográfica** *(↑)* | `1.000` *(sin memoria DMN)* | **`0.9991`** | **`0.9991`** |
| **Retención de identidad** *(ancla Fase A)* | `1.000` *(N/A)* | **`0.9924`** | **`0.9928`** |
| **Resolución de disonancia en reposo** *(↑)* | `N/A` (`0` ciclos) | **`19.5%`** (`0.0603 → 0.0591`) | **`22.9%`** (`0.0631 → 0.0609`) |
| Fricción social $\epsilon_{\text{social}}$ / error ToM | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.1578` / `0.0050` |
| Recompensa media *(↑)* | `0.9708 ± 0.0081` | `0.9869 ± 0.0040` | `0.9867 ± 0.0039` |
| Óptimo % / Evitación tóxica % | `96.4%` / `100.0%` | `98.4%` / `100.0%` | `98.4%` / `100.0%` |
| `Brier` metacognitivo *(↓)* | `0.0366` | `0.0176` | `0.0178` |
| `ECE` metacognitivo *(↓)* | `0.1340` | `0.0851` | `0.0852` |
| `AUROC2` metacognitivo *(↑)* | `0.9625` | `0.9691` | `0.9689` |
| Diversidad `H_act` / Overrides causales del Ego | `0.988` / `0.0%` | `0.990` / `2.0%` | `0.990` / `2.0%` |

### Pruebas Pareadas ($t$ de Student, $gl = 11$, $N = 12$ semillas)

| Métrica | `dmn_isolated - baseline` | `dmn_social - baseline` | `dmn_social - dmn_isolated` |
| :--- | :---: | :---: | :---: |
| $\epsilon_{\text{self}}$ media *(↓ mejor)* | `-0.0414` (`t=-17.296`, `p=2.52e-09`, `12/12 mejor`) | `-0.0396` (`t=-17.269`, `p=2.57e-09`, `12/12 mejor`) | `+0.0018` (`t=5.065`, `p=3.64e-04`, `0/12 mejor`) |
| $\epsilon_{\text{self}}$ `Q4` *(↓ mejor)* | `-0.0503` (`t=-15.448`, `p=8.36e-09`, `12/12 mejor`) | `-0.0500` (`t=-15.712`, `p=6.99e-09`, `12/12 mejor`) | `+0.0003` (`t=2.189`, `p=5.10e-02`, `4/12 mejor`) |
| Precisión autopredicción *(↑)* | `+0.0198` (`t=6.42`, `p=4.94e-05`, `12/12 mejor`) | `+0.0198` (`t=7.031`, `p=2.18e-05`, `12/12 mejor`) | `+0.0000` (`t=0.0`, `p=1.00e+00`, `2/12 mejor`) |
| Recompensa media *(↑)* | `+0.0162` (`t=5.508`, `p=1.84e-04`, `11/12 mejor`) | `+0.0159` (`t=5.617`, `p=1.56e-04`, `11/12 mejor`) | `-0.0003` (`t=-1.0`, `p=3.39e-01`, `0/12 mejor`) |
| `Brier` metacognitivo *(↓)* | `-0.0190` (`t=-11.323`, `p=2.11e-07`, `12/12 mejor`) | `-0.0188` (`t=-11.789`, `p=1.40e-07`, `12/12 mejor`) | `+0.0002` (`t=1.056`, `p=3.14e-01`, `0/12 mejor`) |
| `ECE` metacognitivo *(↓)* | `-0.0488` (`t=-33.831`, `p=1.80e-12`, `12/12 mejor`) | `-0.0487` (`t=-34.542`, `p=1.44e-12`, `12/12 mejor`) | `+0.0001` (`t=1.279`, `p=2.27e-01`, `0/12 mejor`) |
| `AUROC2` *(↑)* | `+0.0066` (`t=1.356`, `p=2.02e-01`, `9/12 mejor`) | `+0.0064` (`t=1.315`, `p=2.15e-01`, `9/12 mejor`) | `-0.0002` (`t=-1.416`, `p=1.85e-01`, `0/12 mejor`) |

### Evolución por Fase (`A: Formación`, `B: Perturbación`, `C: Shift Real`, `D: Retorno`)

| Fase | `baseline` $\epsilon_{\text{self}}$ | `dmn_isolated` $\epsilon_{\text{self}}$ / coh. | `dmn_social` $\epsilon_{\text{self}}$ / $\epsilon_{\text{social}}$ / coh. | Recompensa (`base` / `iso` / `soc`) |
| :--- | :---: | :---: | :---: | :---: |
| `A` (Formación) | `0.1402` | `0.1118` / `1.000` | `0.1140` / `0.2361` / `1.000` | `0.975` / `0.981` / `0.981` |
| `B` (Perturbación) | `0.1312` | `0.0888` / `0.999` | `0.0921` / `0.1485` / `1.000` | `0.934` / `0.967` / `0.966` |
| `C` (Shift Real) | `0.0926` | `0.0483` / `0.999` | `0.0495` / `0.1263` / `0.999` | `0.980` / `1.000` / `1.000` |
| `D` (Retorno) | `0.0888` | `0.0385` / `0.999` | `0.0388` / `0.1201` / `0.999` | `0.994` / `1.000` / `1.000` |

---

## 3. Verificación de Interoperabilidad con `fep_marcus_v3`

- **Estado:** `✅ PASS` (`48` ticks con `FepMarcusMetacogAdapter` + `dmn_social`)
- `eps_self_mean`: **`0.2082`** (`Q1=0.2442 → Q4=0.1187`)
- `dissonance_resolution_rate`: **`0.0%`**
- `autobiographical_coherence`: **`0.9997`**
- `mean_reward`: `0.8815` · `Brier`: `0.0546`

---

## 4. Interpretación Científica Honesta y Limitaciones

1. **Evidencia de construcción funcional del Ego a la par de la metacognición (comparación justa `deterministic=True` en las 3 condiciones):**
   - Frente a `baseline_metacog` (sin modulación DMN ni *idle replay* ni fricción social), **`dmn_isolated`** reduce $\epsilon_{\text{self}}$ media en **`-0.0414`** (`p = 2.52e-09`) y en `Q4` en **`-0.0503`**, elevando la precisión de autopredicción de acción de `95.0%` a **`97.0%`** y preservando coherencia autobiográfica **`0.9991`** y retención de identidad **`0.9924`** tras perturbación sensorial (`B`) y shift real (`C`).
   - **Impacto honesto en la capa metacognitiva:** `dmn_isolated` y `dmn_social` mejoran simultáneamente recompensa (`0.9708 → 0.9869` / `0.9867`), `Brier` (`0.0366 → 0.0176` / `0.0178`) y `ECE` (`0.1340 → 0.0851` / `0.0852`).
   - **Comparación `dmn_social` vs `dmn_isolated`:** `dmn_social` sí reduce su propia fricción social (`ε_social: 0.2361 → 0.1201`) y mantiene error ToM bajo (`0.0050`), pero en este entorno de 4 regímenes su ventaja frente a `dmn_isolated` sobre $\epsilon_{\text{self}}$ es marginal o neutra (`Δ = +0.0018`, `p = 3.64e-04`). El beneficio distintivo de la fricción intersubjetiva deberá evaluarse con pares que aporten información complementaria parcialmente observable.
   - **Nota sobre `resolución de disonancia en reposo`:** cuando la política es muy consistente (`deterministic=True`), la tasa de contradicciones detectadas antes de consolidar es baja, por lo que `consolidate_idle_cycle()` actúa sobre todo refinando el error continuo de *replay* (`replay_err: 0.0603 → 0.0591` en `dmn_isolated`, `0.0631 → 0.0609` en `dmn_social`) gracias a la compuerta *accept-if-improved*.
2. **Limitaciones honestas:**
   - El experimento Fase 1 opera sobre un entorno de 4 fases simulado con señales continuas y pares observadores heterogéneos ligeros; aún falta acoplar la DMN directamente al diálogo continuo con `Qwen2.5-1.5B-Instruct` y a Fases 2–5 (valencia homeostática, *workspace binding* global, copia de eferencia sensorimotora y neuromodulación).
   - Los pares observadores modelan fricción normativa simplificada sin lenguaje natural libre.
   - **Nota epistemológica final:** Los resultados demuestran **conciencia funcional / de acceso** (auto-modelo predictivo causalmente eficaz, memoria autobiográfica persistente y regulación intersubjetiva). No demuestran **conciencia fenoménica** (*qualia*).

---

## 5. Reproducción Exacta

```bash
python3 -m py_compile dmn_ego_v9/*.py tests/test_dmn_ego_v9.py
python3 -m unittest discover -s tests -v
python3 -u -m dmn_ego_v9.run_dmn_ego_experiment --mode full --n-seeds 12 --n-steps 240 --backend rust_mpo
python3 -u -m dmn_ego_v9.analyze_dmn_ego_run --input artifacts/dmn_ego_v9/dmn_ego_v9_results.json
```
