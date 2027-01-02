"""Monitor robusto de deriva del auto-modelo y calibrador (`EgoDriftMonitor`).

Distingue entre:
  - `nominal`                  : comportamiento estable dentro de la línea base.
  - `isolated_error`           : un único pico aislado (NO dispara revisión de identidad).
  - `observation_noise`        : ruido elevado sin desplazamiento sostenido de media.
  - `regime_shift`             : cambio concentrado en uno o más regímenes concretos.
  - `progressive_drift`        : tendencia monotónica creciente del error en ventana reciente.
  - `persistent_model_failure` : elevación sostenida de NLL/eps_self en múltiples subventanas.
  - `calibrator_degradation`   : discrepancia sistemática confianza vs. recompensa observada.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from .interfaces import N_REGIMES, REGIME_NAMES


def _robust_stats(values: Sequence_or_list) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.15
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = max(0.05, 1.4826 * mad)
    return med, scale


Sequence_or_list = Any


class EgoDriftMonitor:
    """Detector estadístico robusto de deriva de autopredicción y calibración."""

    def __init__(
        self,
        *,
        baseline_window: int = 48,
        recent_window: int = 16,
        min_baseline_samples: int = 12,
        z_threshold: float = 2.0,
        cusum_threshold: float = 4.2,
        cal_z_threshold: float = 2.0,
        cal_abs_threshold: float = 0.24,
        consecutive_required: int = 3,
    ) -> None:
        self.baseline_window = max(12, int(baseline_window))
        self.recent_window = max(4, int(recent_window))
        self.min_baseline_samples = max(6, int(min_baseline_samples))
        self.z_threshold = float(z_threshold)
        self.cusum_threshold = float(cusum_threshold)
        self.cal_z_threshold = float(cal_z_threshold)
        self.cal_abs_threshold = float(cal_abs_threshold)
        self.consecutive_required = max(2, int(consecutive_required))

        self._base_nll: Deque[float] = deque(maxlen=self.baseline_window)
        self._base_eps: Deque[float] = deque(maxlen=self.baseline_window)
        self._base_cal_err: Deque[float] = deque(maxlen=self.baseline_window)

        self._recent_nll: Deque[float] = deque(maxlen=self.recent_window)
        self._recent_eps: Deque[float] = deque(maxlen=self.recent_window)
        self._recent_hit: Deque[float] = deque(maxlen=self.recent_window)
        self._recent_cal_err: Deque[float] = deque(maxlen=self.recent_window)
        self._recent_regimes: Deque[int] = deque(maxlen=self.recent_window)

        self._reg_base_nll: List[Deque[float]] = [
            deque(maxlen=max(12, self.baseline_window // 2)) for _ in range(N_REGIMES)
        ]
        self._reg_recent_nll: List[Deque[float]] = [
            deque(maxlen=max(6, self.recent_window // 2 + 2)) for _ in range(N_REGIMES)
        ]

        self._cusum_nll: float = 0.0
        self._cusum_cal: float = 0.0
        self._consec_high_nll: int = 0
        self._consec_high_cal: int = 0
        self._total_obs: int = 0
        self._last_nll_z: float = 0.0
        self._last_cal_z: float = 0.0
        self._last_diagnosis: Dict[str, Any] = self._nominal_dict()

    def _nominal_dict(self) -> Dict[str, Any]:
        return {
            "state": "nominal",
            "drift_score": 0.0,
            "nll_z_score": 0.0,
            "eps_z_score": 0.0,
            "cusum_nll": 0.0,
            "trend_slope": 0.0,
            "baseline_nll_median": 0.0,
            "recent_nll_median": 0.0,
            "baseline_eps_median": 0.0,
            "recent_eps_median": 0.0,
            "recent_hit_rate": 1.0,
            "consecutive_high_nll": 0,
            "shifted_regimes": [],
            "shifted_regime_names": [],
            "calibrator_suspect": False,
            "calibrator_drift_score": 0.0,
            "calibrator_z_score": 0.0,
            "calibrator_recent_err": 0.0,
            "calibrator_baseline_err": 0.0,
            "diagnosis_uncertainty": 1.0,
            "n_baseline": 0,
            "n_recent": 0,
            "should_consider_revision": False,
        }

    def update(
        self,
        *,
        regime_idx: int,
        action_nll: float,
        eps_self: float,
        action_hit: float,
        conf_err: float = 0.0,
        actual_confidence: Optional[float] = None,
        observed_reward: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Incorpora una observación post-acción y actualiza el diagnóstico de deriva."""
        r_idx = int(max(0, min(N_REGIMES - 1, regime_idx)))
        nll = float(max(0.0, min(12.0, action_nll)))
        eps = float(max(0.0, min(1.0, eps_self)))
        hit = float(1.0 if action_hit >= 0.5 else 0.0)
        cal_err: Optional[float] = None
        if actual_confidence is not None and observed_reward is not None:
            cal_err = float(abs(float(actual_confidence) - float(observed_reward)))
        elif conf_err > 0.0:
            # Solo se usa conf_err como señal secundaria cuando no hay recompensa real
            cal_err = None

        self._total_obs += 1

        # 1) Comparar contra la línea base ANTES de contaminar la base con posible deriva
        base_ready = len(self._base_nll) >= self.min_baseline_samples
        if base_ready:
            b_med, b_scale = _robust_stats(self._base_nll)
            z_nll = (nll - b_med) / b_scale
            self._last_nll_z = float(z_nll)
            # Page-Hinkley / CUSUM unilateral con holgura k = 0.45
            self._cusum_nll = max(0.0, min(20.0, self._cusum_nll + (z_nll - 0.45)))
            if z_nll >= self.z_threshold:
                self._consec_high_nll += 1
            else:
                self._consec_high_nll = max(0, self._consec_high_nll - 1)
            # Solo absorbe puntos no-anómalos extremos en la línea base para no cegarse ante shifts
            if z_nll < self.z_threshold + 0.5:
                self._base_nll.append(nll)
                self._base_eps.append(eps)
                self._reg_base_nll[r_idx].append(nll)
            else:
                # Lento aprendizaje en caso de deriva persistente prolongada (>2*recent_window)
                if self._consec_high_nll >= self.recent_window:
                    self._base_nll.append(0.75 * b_med + 0.25 * nll)
        else:
            self._base_nll.append(nll)
            self._base_eps.append(eps)
            self._reg_base_nll[r_idx].append(nll)
            self._last_nll_z = 0.0

        # 2) Monitor independiente de degradación del calibrador (confianza vs recompensa real)
        if cal_err is not None:
            cal_base_ready = len(self._base_cal_err) >= self.min_baseline_samples
            if cal_base_ready:
                cb_med, cb_scale = _robust_stats(self._base_cal_err)
                z_cal = (cal_err - cb_med) / max(0.04, cb_scale)
                self._last_cal_z = float(z_cal)
                self._cusum_cal = max(0.0, min(20.0, self._cusum_cal + (z_cal - 0.45)))
                if z_cal >= self.cal_z_threshold or cal_err >= max(self.cal_abs_threshold, cb_med + 0.14):
                    self._consec_high_cal += 1
                else:
                    self._consec_high_cal = max(0, self._consec_high_cal - 1)
                if cal_err < max(self.cal_abs_threshold, cb_med + 0.16):
                    self._base_cal_err.append(cal_err)
            else:
                self._base_cal_err.append(cal_err)
                self._last_cal_z = 0.0
            self._recent_cal_err.append(cal_err)

        # 3) Actualizar ventanas recientes
        self._recent_nll.append(nll)
        self._recent_eps.append(eps)
        self._recent_hit.append(hit)
        self._recent_regimes.append(r_idx)
        self._reg_recent_nll[r_idx].append(nll)

        diag = self.diagnose()
        self._last_diagnosis = diag
        return diag

    def diagnose(self) -> Dict[str, Any]:
        """Emite un diagnóstico estructurado con incertidumbre explícita."""
        n_base = len(self._base_nll)
        n_rec = len(self._recent_nll)
        if n_rec == 0:
            return self._nominal_dict()

        b_nll_med, b_nll_scale = _robust_stats(self._base_nll)
        r_nll_med, r_nll_scale = _robust_stats(self._recent_nll)
        b_eps_med, b_eps_scale = _robust_stats(self._base_eps)
        r_eps_med, _ = _robust_stats(self._recent_eps)
        rec_hit_rate = float(np.mean(list(self._recent_hit)))

        nll_z_win = (r_nll_med - b_nll_med) / b_nll_scale if n_base >= self.min_baseline_samples else 0.0
        eps_z_win = (r_eps_med - b_eps_med) / b_eps_scale if n_base >= self.min_baseline_samples else 0.0

        # Pendiente temporal sobre ventana reciente (detecta deriva progresiva)
        slope = 0.0
        if n_rec >= 6:
            y = np.asarray(list(self._recent_nll), dtype=np.float64)
            x = np.arange(len(y), dtype=np.float64)
            xm = x - float(np.mean(x))
            denom = float(np.dot(xm, xm))
            if denom > 1e-9:
                slope = float(np.dot(xm, y - float(np.mean(y))) / denom)

        # Detección por régimen específico
        shifted_regimes: List[int] = []
        for r_idx in range(N_REGIMES):
            if len(self._reg_base_nll[r_idx]) >= 4 and len(self._reg_recent_nll[r_idx]) >= 3:
                rb_med, rb_scale = _robust_stats(self._reg_base_nll[r_idx])
                rr_med, _ = _robust_stats(self._reg_recent_nll[r_idx])
                rz = (rr_med - rb_med) / rb_scale
                if rz >= 1.65 or (rr_med - rb_med) >= 0.45:
                    shifted_regimes.append(r_idx)

        # Degradación del calibrador externo
        cal_base_err = 0.0
        cal_rec_err = 0.0
        cal_z_win = 0.0
        cal_drift_score = 0.0
        cal_suspect = False
        if len(self._recent_cal_err) >= 4:
            cal_rec_err = float(np.median(list(self._recent_cal_err)))
            if len(self._base_cal_err) >= self.min_baseline_samples:
                cal_base_err, cb_scale = _robust_stats(self._base_cal_err)
                cal_z_win = (cal_rec_err - cal_base_err) / max(0.04, cb_scale)
            else:
                cal_base_err = cal_rec_err
            cal_raw = max(
                0.0,
                0.45 * (cal_z_win / max(1.0, self.cal_z_threshold))
                + 0.35 * (self._cusum_cal / max(1.0, self.cusum_threshold))
                + 0.20 * ((cal_rec_err - self.cal_abs_threshold + 0.10) / 0.25),
            )
            cal_drift_score = float(max(0.0, min(1.0, 1.0 - math.exp(-cal_raw))))
            cal_suspect = bool(
                len(self._base_cal_err) >= self.min_baseline_samples
                and (
                    (cal_z_win >= self.cal_z_threshold and self._consec_high_cal >= self.consecutive_required)
                    or (self._cusum_cal >= self.cusum_threshold and cal_rec_err >= self.cal_abs_threshold)
                    or (cal_rec_err >= cal_base_err + 0.18 and self._consec_high_cal >= self.consecutive_required)
                )
            )

        # Puntuación continua de deriva del auto-modelo en [0, 1]
        base_ready = n_base >= self.min_baseline_samples
        if not base_ready:
            drift_score = 0.0
        else:
            cusum_frac = self._cusum_nll / max(1.0, self.cusum_threshold)
            z_frac = max(0.0, nll_z_win) / max(1.0, self.z_threshold)
            eps_frac = max(0.0, eps_z_win) / max(1.0, self.z_threshold)
            raw_d = 0.42 * cusum_frac + 0.34 * z_frac + 0.24 * eps_frac
            drift_score = float(max(0.0, min(1.0, 1.0 - math.exp(-max(0.0, raw_d)))))
            # Evitar inflar drift_score por un único outlier aislado
            if self._consec_high_nll <= 1 and nll_z_win < 1.1 and self._cusum_nll < self.cusum_threshold * 0.65:
                drift_score = min(drift_score, 0.34)

        # Clasificación diagnóstica
        noise_ratio = r_nll_scale / max(0.05, b_nll_scale)
        persistent_cond = base_ready and (
            (self._cusum_nll >= self.cusum_threshold and nll_z_win >= 1.15)
            or (self._consec_high_nll >= self.consecutive_required and nll_z_win >= 1.25)
            or (nll_z_win >= self.z_threshold and eps_z_win >= 1.15)
        )
        if cal_suspect and not persistent_cond:
            state = "calibrator_degradation"
        elif persistent_cond and rec_hit_rate < 0.45 and nll_z_win >= 1.8:
            state = "persistent_model_failure"
        elif base_ready and shifted_regimes and (
            persistent_cond or self._consec_high_nll >= self.consecutive_required or nll_z_win >= 1.1
        ):
            state = "regime_shift"
        elif base_ready and slope >= 0.045 and nll_z_win >= 0.85 and self._cusum_nll >= self.cusum_threshold * 0.55:
            state = "progressive_drift"
        elif persistent_cond:
            state = "persistent_model_failure"
        elif base_ready and self._last_nll_z >= self.z_threshold and self._consec_high_nll <= 2:
            state = "isolated_error"
        elif base_ready and noise_ratio >= 1.85 and abs(nll_z_win) < 1.0:
            state = "observation_noise"
        else:
            state = "nominal"

        # Incertidumbre explícita del diagnóstico: baja con más muestras y señal clara
        sample_unc = 1.0 / math.sqrt(1.0 + max(0, n_rec - 1) * 0.35)
        base_unc = 0.0 if base_ready else 0.55
        ambiguity = 1.0 - abs(2.0 * drift_score - 1.0)
        diag_unc = float(max(0.05, min(1.0, 0.45 * sample_unc + 0.35 * ambiguity + base_unc)))

        should_revise = bool(
            state in ("regime_shift", "progressive_drift", "persistent_model_failure")
            or (cal_suspect and len(self._recent_cal_err) >= 4)
        )

        return {
            "state": state,
            "drift_score": round(drift_score, 5),
            "nll_z_score": round(float(nll_z_win), 5),
            "eps_z_score": round(float(eps_z_win), 5),
            "cusum_nll": round(float(self._cusum_nll), 5),
            "trend_slope": round(float(slope), 5),
            "baseline_nll_median": round(float(b_nll_med), 5),
            "recent_nll_median": round(float(r_nll_med), 5),
            "baseline_eps_median": round(float(b_eps_med), 5),
            "recent_eps_median": round(float(r_eps_med), 5),
            "recent_hit_rate": round(rec_hit_rate, 5),
            "consecutive_high_nll": int(self._consec_high_nll),
            "shifted_regimes": shifted_regimes,
            "shifted_regime_names": [REGIME_NAMES[i] for i in shifted_regimes],
            "calibrator_suspect": bool(cal_suspect),
            "calibrator_drift_score": round(cal_drift_score, 5),
            "calibrator_z_score": round(float(cal_z_win), 5),
            "calibrator_recent_err": round(float(cal_rec_err), 5),
            "calibrator_baseline_err": round(float(cal_base_err), 5),
            "diagnosis_uncertainty": round(diag_unc, 5),
            "n_baseline": int(n_base),
            "n_recent": int(n_rec),
            "should_consider_revision": should_revise,
        }

    def reset_post_revision(self, keep_baseline_weight: float = 0.35) -> None:
        """Recalibra acumuladores tras una revisión aceptada sin perder toda la memoria."""
        w = float(max(0.0, min(1.0, keep_baseline_weight)))
        if self._base_nll and self._recent_nll:
            b_keep = int(round(len(self._base_nll) * w))
            tail_b = list(self._base_nll)[-b_keep:] if b_keep > 0 else []
            self._base_nll.clear()
            self._base_nll.extend(tail_b)
            self._base_nll.extend(list(self._recent_nll)[-max(4, self.recent_window // 2):])
        if self._base_eps and self._recent_eps:
            b_keep = int(round(len(self._base_eps) * w))
            tail_e = list(self._base_eps)[-b_keep:] if b_keep > 0 else []
            self._base_eps.clear()
            self._base_eps.extend(tail_e)
            self._base_eps.extend(list(self._recent_eps)[-max(4, self.recent_window // 2):])
        self._cusum_nll = 0.0
        self._cusum_cal = 0.0
        self._consec_high_nll = 0
        self._consec_high_cal = 0
        for r_idx in range(N_REGIMES):
            self._reg_recent_nll[r_idx].clear()

    def save_state_dict(self) -> Dict[str, Any]:
        return {
            "baseline_window": self.baseline_window,
            "recent_window": self.recent_window,
            "min_baseline_samples": self.min_baseline_samples,
            "z_threshold": self.z_threshold,
            "cusum_threshold": self.cusum_threshold,
            "cal_z_threshold": self.cal_z_threshold,
            "cal_abs_threshold": self.cal_abs_threshold,
            "consecutive_required": self.consecutive_required,
            "base_nll": list(self._base_nll),
            "base_eps": list(self._base_eps),
            "base_cal_err": list(self._base_cal_err),
            "recent_nll": list(self._recent_nll),
            "recent_eps": list(self._recent_eps),
            "recent_hit": list(self._recent_hit),
            "recent_cal_err": list(self._recent_cal_err),
            "recent_regimes": list(self._recent_regimes),
            "reg_base_nll": [list(d) for d in self._reg_base_nll],
            "reg_recent_nll": [list(d) for d in self._reg_recent_nll],
            "cusum_nll": self._cusum_nll,
            "cusum_cal": self._cusum_cal,
            "consec_high_nll": self._consec_high_nll,
            "consec_high_cal": self._consec_high_cal,
            "total_obs": self._total_obs,
            "last_nll_z": self._last_nll_z,
            "last_cal_z": self._last_cal_z,
            "last_diagnosis": self._last_diagnosis,
        }

    @classmethod
    def load_state_dict(cls, data: Dict[str, Any]) -> "EgoDriftMonitor":
        mon = cls(
            baseline_window=int(data.get("baseline_window", 48)),
            recent_window=int(data.get("recent_window", 16)),
            min_baseline_samples=int(data.get("min_baseline_samples", 12)),
            z_threshold=float(data.get("z_threshold", 2.0)),
            cusum_threshold=float(data.get("cusum_threshold", 4.2)),
            cal_z_threshold=float(data.get("cal_z_threshold", 2.0)),
            cal_abs_threshold=float(data.get("cal_abs_threshold", 0.24)),
            consecutive_required=int(data.get("consecutive_required", 3)),
        )
        mon._base_nll.extend(float(x) for x in data.get("base_nll", []))
        mon._base_eps.extend(float(x) for x in data.get("base_eps", []))
        mon._base_cal_err.extend(float(x) for x in data.get("base_cal_err", []))
        mon._recent_nll.extend(float(x) for x in data.get("recent_nll", []))
        mon._recent_eps.extend(float(x) for x in data.get("recent_eps", []))
        mon._recent_hit.extend(float(x) for x in data.get("recent_hit", []))
        mon._recent_cal_err.extend(float(x) for x in data.get("recent_cal_err", []))
        mon._recent_regimes.extend(int(x) for x in data.get("recent_regimes", []))
        for i, raw in enumerate(data.get("reg_base_nll", [])):
            if i < N_REGIMES:
                mon._reg_base_nll[i].extend(float(x) for x in raw)
        for i, raw in enumerate(data.get("reg_recent_nll", [])):
            if i < N_REGIMES:
                mon._reg_recent_nll[i].extend(float(x) for x in raw)
        mon._cusum_nll = float(data.get("cusum_nll", 0.0))
        mon._cusum_cal = float(data.get("cusum_cal", 0.0))
        mon._consec_high_nll = int(data.get("consec_high_nll", 0))
        mon._consec_high_cal = int(data.get("consec_high_cal", 0))
        mon._total_obs = int(data.get("total_obs", 0))
        mon._last_nll_z = float(data.get("last_nll_z", 0.0))
        mon._last_cal_z = float(data.get("last_cal_z", 0.0))
        mon._last_diagnosis = dict(data.get("last_diagnosis", mon._nominal_dict()))
        return mon
