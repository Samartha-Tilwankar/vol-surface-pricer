"""Multi-expiry arbitrage-free SVI Volatility Surface."""

from __future__ import annotations

import numpy as np

from .black_scholes import GreeksMatrix, compute_greeks_matrix
from .svi import SviSliceResult, calibrate_svi_slice, svi_total_variance


class SviVolatilitySurface:
    def __init__(self, slices: list[SviSliceResult]) -> None:
        self.slices = sorted(slices, key=lambda s: s.expiry_T)

    @classmethod
    def calibrate_surface(
        cls, expiry_data: list[tuple[float, float, np.ndarray, np.ndarray]]
    ) -> "SviVolatilitySurface":
        """Calibrate a list of (T, forward, log_moneyness, market_iv) slices."""
        fitted = [calibrate_svi_slice(k, iv, T, F) for (T, F, k, iv) in expiry_data]
        return cls(fitted)

    def calendar_arb_free(self, k_grid: np.ndarray | None = None) -> bool:
        """Verify total implied variance is non-decreasing in maturity: dw/dT >= 0."""
        if len(self.slices) < 2:
            return True
        kg = k_grid if k_grid is not None else np.linspace(-0.25, 0.25, 101)
        mat = np.vstack([svi_total_variance(kg, s.params) for s in self.slices])
        return bool(np.min(np.diff(mat, axis=0)) >= -1e-5)

    def implied_vol(self, k: np.ndarray, T: float) -> np.ndarray:
        """Linear total-variance interpolation across expiries (preserves calendar arb-free)."""
        k_arr = np.asarray(k, dtype=np.float64)
        if T <= self.slices[0].expiry_T:
            w = svi_total_variance(k_arr, self.slices[0].params) * (T / self.slices[0].expiry_T)
            return np.sqrt(np.maximum(w, 1e-10) / max(T, 1e-10))
        if T >= self.slices[-1].expiry_T:
            w = svi_total_variance(k_arr, self.slices[-1].params) * (T / self.slices[-1].expiry_T)
            return np.sqrt(np.maximum(w, 1e-10) / max(T, 1e-10))

        for i in range(len(self.slices) - 1):
            s0, s1 = self.slices[i], self.slices[i + 1]
            if s0.expiry_T <= T <= s1.expiry_T:
                alpha = (T - s0.expiry_T) / (s1.expiry_T - s0.expiry_T)
                w = (1.0 - alpha) * svi_total_variance(k_arr, s0.params) + alpha * svi_total_variance(
                    k_arr, s1.params
                )
                return np.sqrt(np.maximum(w, 1e-10) / T)
        raise RuntimeError("Unreachable maturity interpolation state")

    def greeks_matrix(
        self, spot: float, forward: float, strikes: np.ndarray, T: float, r: float
    ) -> GreeksMatrix:
        k = np.log(np.asarray(strikes, dtype=np.float64) / forward)
        iv = self.implied_vol(k, T)
        return compute_greeks_matrix(spot, forward, strikes, T, iv, r, is_call=True)
