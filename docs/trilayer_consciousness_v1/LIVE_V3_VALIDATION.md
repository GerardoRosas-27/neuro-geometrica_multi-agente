# Validación Cognitiva, Metacognición Fiable y Ablaciones Causales — `ECHO-AST-3L-LIVE v4.0`

- **Fecha UTC:** `2026-12-15T22:50:58Z`
- **Veredicto global:** **`8/8 PASS`** (`all_passed=True`)
- **Integridad congelada:** `0` bytes modificados en `trilayer_consciousness/`, `marcus_neurosymbolic/` y `aura-engine/crates/`.

## Resumen de los 8 Experimentos

| # | Experimento | Resultado | Evidencia cuantitativa clave |
|---:|---|---|---|
| 1 | **Continuidad bit-a-bit tras reinicio (5× SHA-256)** | ✅ PASS | `W_0`/`EWC`/`Fisher`/`Res128`/`Metacog` SHA-256 (64 hex) idénticos, `tick=61`, `E_met=0.8120144049243988`, `max_prob_diff=0.0`, `max_meta_diff=0.0`, `0` discrepancias en 10 ticks gemelos, checkpoint adulterado rechazado=`True` |
| 2 | **Aprendizaje fuera de corpus (24 hechos, Dual Dale 1.32M)** | ✅ PASS | BPB congelada `5.2709 -> 0.5869` (`Δ=-4.6840`), PPL `38.61 -> 1.502`, Bóveda `0 -> 24/24`, Hopfield 128D `100.0%`, `0` violaciones Dale, olvido `canon_md=+0.0000` |
| 3 | **No olvido tras 100 conceptos nuevos + Tri-Vía 128D** | ✅ PASS | Recarga limpia `130/130` (`disk_sync=100.0%`), `10/10` updates persistidos, Fase A `100.0%`, `RetCore=100.0%`, `RetRes128=96.9%`, **`RetTri128=100.0%`**, `HopCls=100.0%`, `canon_md_Δ=+0.0000` |
| 4 | **Generalización (15% held-out 0% fuga + parafraseo + Res128)** | ✅ PASS | Held-out ciego `4.9723 -> 2.5266` (`Δ=-2.4457 BPB`), parafraseo Top-1 `100.0%` / Top-3 `100.0%`, sin fuga: `W_0=36.2%`, `Res128=52.5%`, **`Tri128=52.5%`** (azar `25.0%`) |
| 5 | **Autonomía, conflictos, auto-consistencia, idioma aislado y discovery** | ✅ PASS | Recall conflictos `90.0%`, FP `0.0%` (`fmt_FP=0`), auto-consistencia=`True`, historial EN/ES/FR aislado=`True`, discovery-first=`24/24` inéditos + `4/4` verificaciones |
| 6 | **Ablación causal base (4 brazos: Sueño / Bóveda / Interlocutor)** | ✅ PASS | `Full_LiveV4` supera estrictamente a `No_Sleep`, `No_Vault` y `No_Interlocutor` en sus ejes causales respectivos |
| 7 | **Metacognición Tipo-2 fiable multi-semilla (`N=5`, `800` sondas)** | ✅ PASS | **`AUROC2=0.9529`** (raw `0.8902`), **`ECE=0.0854`** (raw `0.2560`), `BSS=0.601`, `Sel70=67.3%` (`+19.1pp`), `OOD_Abst=97.3%`, `Adv_Quar=100.0%`, `FC_Prec=91.9%`, `Poison=0.0%` |
| 8 | **Ablación causal de metacognición y bucle cerrado (4 brazos)** | ✅ PASS | `Full_LiveV4` supera estrictamente a `No_MetaCalib_RawConf` (`AUROC2`/`ECE`/`Brier`/`OOD`), `No_Residual128_LinearW0` (`HO4`) y `No_ClosedLoop_Verify` (`Poison`) |

## Tabla de Ablación Causal Base (Experimento 6)

| Brazo | `Δ BPB` Held-Out 15% | `Δ BPB` Hechos Novedosos | Recuperación Bóveda (24 hechos) | Detección Conflictos (5) | Prototipos Hopfield 128D | `RetCore` Rust | `RetRes128` | `RetTri128` | Olvido `canon_md` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_LiveV4` | `-2.4602` | `-4.6619` | `100.0%` | `100.0%` | `96` | `100.0%` | `76.0%` | `100.0%` | `+0.0000` |
| `No_Sleep` | `+0.0000` | `+0.0000` | `0.0%` | `0.0%` | `0` | `100.0%` | `100.0%` | `100.0%` | `+0.0000` |
| `No_Vault` | `-2.4602` | `-4.6619` | `0.0%` | `0.0%` | `96` | `100.0%` | `76.0%` | `100.0%` | `+0.0000` |
| `No_Interlocutor` | `+0.0000` | `+0.0000` | `0.0%` | `0.0%` | `0` | `100.0%` | `100.0%` | `100.0%` | `+0.0000` |

## Tabla de Ablación Causal de Metacognición y Bucle Cerrado (Experimento 8)

| Brazo | `AUROC2` ↑ | `ECE` ↓ | `Brier` ↓ | `SelAcc@70%` ↑ | `OOD Abst` ↑ | `Adv Quar` ↑ | `HO4` Held-Out ↑ | `Memory Poison` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_LiveV4` | `0.9644` | `0.0777` | `0.0770` | `68.8%` | `100.0%` | `100.0%` | `63.3%` | `0.0%` |
| `No_MetaCalib_RawConf` | `0.9311` | `0.2531` | `0.1987` | `67.9%` | `0.0%` | `0.0%` | `63.3%` | `0.0%` |
| `No_Residual128_LinearW0` | `0.9644` | `0.0777` | `0.0770` | `68.8%` | `100.0%` | `100.0%` | `40.0%` | `0.0%` |
| `No_ClosedLoop_Verify` | `0.9644` | `0.0777` | `0.0770` | `68.8%` | `0.0%` | `0.0%` | `63.3%` | `50.0%` |

