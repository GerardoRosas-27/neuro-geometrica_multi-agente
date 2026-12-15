# Validación Cognitiva y Ablaciones Causales — `ECHO-AST-3L-LIVE v3.2`

- **Fecha UTC:** `2026-12-15T04:40:12Z`
- **Veredicto global:** **`6/6 PASS`** (`all_passed=True`)
- **Integridad congelada:** `0` bytes modificados en `trilayer_consciousness/`, `marcus_neurosymbolic/` y `aura-engine/crates/`.

## Resumen de los 6 Experimentos

| # | Experimento | Resultado | Evidencia cuantitativa clave |
|---:|---|---|---|
| 1 | **Continuidad bit-a-bit tras reinicio** | ✅ PASS | `W_0`/`EWC`/`Fisher` SHA-256 (64 hex) idénticos, `tick=61`, `E_met=0.8106795752919937`, `max_prob_diff=0.0`, `0` discrepancias en 10 ticks gemelos, checkpoint adulterado rechazado=`True` |
| 2 | **Aprendizaje fuera de corpus (24 hechos nuevos)** | ✅ PASS | BPB congelada `5.2623 -> 0.5123` (`Δ=-4.7500`), PPL `38.381 -> 1.426`, Bóveda `0 -> 24/24`, Hopfield `100.0%`, olvido `canon_md=+0.0000` |
| 3 | **No olvido tras 100 conceptos nuevos + Doble Vía 64D** | ✅ PASS | Recarga limpia `130/130` (`disk_sync=100.0%`), `10/10` updates persistidos, Fase A `100.0%`, `RetCore=100.0%`, `RetLinW0=47.7%`, **`RetDual64D=100.0%`**, `HopCls=100.0%`, `canon_md_Δ=+0.0000` |
| 4 | **Generalización (15% held-out 0% fuga + parafraseo)** | ✅ PASS | Held-out ciego `4.9765 -> 2.5343` (`Δ=-2.4422 BPB`), parafraseo Top-1 `100.0%` / Top-3 `100.0%`, sin fuga: `W_0=41.2%`, `Dual64D=43.8%` (azar `25.0%`) |
| 5 | **Autonomía, conflictos, idioma (D.2) y discovery-first (D.1)** | ✅ PASS | Recall conflictos `90.0%`, FP `0.0%` (`fmt_FP=0`), framing EN/ES/FR=`True`, discovery-first=`24/24` inéditos + `4/4` verificaciones |
| 6 | **Ablación causal controlada (4 brazos)** | ✅ PASS | `Full_LiveV3` supera estrictamente a `No_Sleep`, `No_Vault` y `No_Interlocutor` en sus ejes causales respectivos |

## Tabla de Ablación Causal (Experimento 6)

| Brazo | `Δ BPB` Held-Out 15% | `Δ BPB` Hechos Novedosos | Recuperación Bóveda (24 hechos) | Detección Conflictos (5) | Prototipos Hopfield 64D | `RetCore` Rust | `RetDual64D` | Olvido `canon_md` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_LiveV3` | `-2.4614` | `-4.7379` | `100.0%` | `100.0%` | `96` | `100.0%` | `100.0%` | `+0.0000` |
| `No_Sleep` | `+0.0000` | `+0.0000` | `0.0%` | `0.0%` | `0` | `100.0%` | `100.0%` | `+0.0000` |
| `No_Vault` | `-2.4614` | `-4.7379` | `0.0%` | `0.0%` | `96` | `100.0%` | `100.0%` | `+0.0000` |
| `No_Interlocutor` | `+0.0000` | `+0.0000` | `0.0%` | `0.0%` | `0` | `100.0%` | `100.0%` | `+0.0000` |

