"""Arbitrage-free SVI volatility slice calibration and Breeden-Litzenberger RND."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import least_squares

from .black_scholes import black76_price


@dataclass(frozen=True)
class SviParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma], dtype=np.float64)


@dataclass
class SviSliceResult:
    expiry_T: float
    forward: float
    params: SviParams
    rmse_bps: float
    min_g_butterfly: float
    butterfly_arb_free: bool


def svi_total_variance(k: np.ndarray, params: np.ndarray | SviParams) -> np.ndarray:
    """Gatheral raw SVI total implied variance w(k) = a + b * (rho*(k-m) + sqrt((k-m)^2 + sigma^2))."""
    p = params.as_array() if isinstance(params, SviParams) else np.asarray(params, dtype=np.float64)
    u = np.asarray(k, dtype=np.float64) - p[3]
    return p[0] + p[1] * (p[2] * u + np.sqrt(u * u + p[4] * p[4]))


def gatheral_butterfly_g(k: np.ndarray, params: np.ndarray | SviParams) -> np.ndarray:
    """Gatheral's butterfly-arbitrage density condition g(k) >= 0 for all log-moneyness k."""
    p = params.as_array() if isinstance(params, SviParams) else np.asarray(params, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    u = k_arr - p[3]
    R = np.sqrt(u * u + p[4] * p[4])
    w = np.maximum(p[0] + p[1] * (p[2] * u + R), 1e-10)
    wp = p[1] * (p[2] + u / R)
    wpp = p[1] * (p[4] * p[4]) / np.power(R, 3)
    return np.square(1.0 - (k_arr * wp) / (2.0 * w)) - 0.25 * np.square(wp) * (1.0 / w + 0.25) + 0.5 * wpp


def calibrate_svi_slice(
    log_moneyness: np.ndarray,
    market_iv: np.ndarray,
    T: float,
    forward: float,
    k_arb_grid: np.ndarray | None = None,
) -> SviSliceResult:
    """Calibrate raw SVI slice with Gatheral butterfly & positivity penalties."""
    k_obs = np.asarray(log_moneyness, dtype=np.float64)
    iv_obs = np.asarray(market_iv, dtype=np.float64)
    w_obs = np.square(iv_obs) * T
    weights = np.exp(-2.0 * np.abs(k_obs))

    kg = k_arb_grid if k_arb_grid is not None else np.linspace(-0.40, 0.40, 161)

    atm_idx = np.argsort(np.abs(k_obs))[: min(3, len(k_obs))]
    w_atm = float(np.median(w_obs[atm_idx]))
    x0 = np.array([max(w_atm * 0.5, 1e-5), 0.12 * T, -0.45, 0.0, 0.12], dtype=np.float64)
    lb = np.array([-0.5, 1e-6, -0.995, -0.5, 1e-3], dtype=np.float64)
    ub = np.array([2.0, 5.0, 0.995, 0.5, 2.0], dtype=np.float64)

    def residuals(p: np.ndarray) -> np.ndarray:
        fit_res = weights * (svi_total_variance(k_obs, p) - w_obs) * 1000.0
        g_neg = np.minimum(gatheral_butterfly_g(kg, p), 0.0) * 500.0
        min_w = min(float(p[0] + p[1] * p[4] * math.sqrt(max(1.0 - p[2] * p[2], 1e-8))), 0.0)
        return np.concatenate([fit_res, g_neg, np.array([1000.0 * min_w])])

    opt = least_squares(residuals, x0, bounds=(lb, ub), xtol=1e-10, ftol=1e-10, max_nfev=1000)
    po = opt.x
    params = SviParams(a=float(po[0]), b=float(po[1]), rho=float(po[2]), m=float(po[3]), sigma=float(po[4]))

    w_fit = np.maximum(svi_total_variance(k_obs, params), 1e-10)
    iv_fit = np.sqrt(w_fit / T)
    rmse_bps = float(np.sqrt(np.mean(np.square(iv_fit - iv_obs))) * 1e4)
    min_g = float(np.min(gatheral_butterfly_g(kg, params)))

    return SviSliceResult(
        expiry_T=T,
        forward=forward,
        params=params,
        rmse_bps=rmse_bps,
        min_g_butterfly=min_g,
        butterfly_arb_free=(min_g >= -1e-4),
    )


def extract_breeden_litzenberger_rnd(
    slice_res: SviSliceResult, r: float, num_points: int = 201
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized risk-neutral density q(K) = exp(rT) * d^2 C / dK^2."""
    F, T = slice_res.forward, slice_res.expiry_T
    K_grid = np.linspace(F * 0.75, F * 1.25, num_points)
    k_grid = np.log(K_grid / F)
    iv_grid = np.sqrt(np.maximum(svi_total_variance(k_grid, slice_res.params), 1e-10) / T)
    calls = black76_price(F, K_grid, T, iv_grid, r, True)
    dK = K_grid[1] - K_grid[0]
    q_raw = math.exp(r * T) * np.maximum(np.diff(calls, n=2) / (dK * dK), 0.0)
    K_mid = K_grid[1:-1]
    area = float(np.trapezoid(q_raw, K_mid)) if hasattr(np, "trapezoid") else float(np.trapz(q_raw, K_mid))
    return K_mid, q_raw / max(area, 1e-12)
