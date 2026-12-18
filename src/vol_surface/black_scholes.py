"""Vectorized Black-76 / Black-Scholes pricing, IV solver, and full Greeks."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_pdf(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.exp(-0.5 * x_arr * x_arr) / SQRT_2PI


def norm_cdf(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + erf(x_arr / SQRT_2))


def black76_price(
    forward: float,
    strikes: np.ndarray,
    T: float,
    iv: np.ndarray,
    r: float,
    is_call: np.ndarray | bool,
) -> np.ndarray:
    K = np.asarray(strikes, dtype=np.float64)
    vol = np.maximum(np.asarray(iv, dtype=np.float64), 1e-6)
    sT = vol * math.sqrt(max(T, 1e-10))
    d1 = (np.log(forward / K) + 0.5 * vol * vol * T) / sT
    d2 = d1 - sT
    df = math.exp(-r * T)
    call_px = df * (forward * norm_cdf(d1) - K * norm_cdf(d2))
    put_px = df * (K * norm_cdf(-d2) - forward * norm_cdf(-d1))
    return np.where(is_call, call_px, put_px)


def implied_vol_brent(
    price: float, forward: float, strike: float, T: float, r: float, is_call: bool
) -> float:
    df = math.exp(-r * T)
    intrinsic = df * max((forward - strike) if is_call else (strike - forward), 0.0)
    if T <= 0.0 or price <= intrinsic + 1e-8:
        return float("nan")

    def obj(sig: float) -> float:
        return float(black76_price(forward, np.array([strike]), T, np.array([sig]), r, is_call)[0]) - price

    lo, hi = 1e-4, 4.0
    if obj(lo) * obj(hi) > 0.0:
        return float("nan")
    return float(brentq(obj, lo, hi, xtol=1e-8, maxiter=80))


@dataclass
class GreeksMatrix:
    strikes: np.ndarray
    iv: np.ndarray
    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    vanna: np.ndarray
    volga: np.ndarray


def compute_greeks_matrix(
    spot: float,
    forward: float,
    strikes: np.ndarray,
    T: float,
    iv: np.ndarray,
    r: float,
    is_call: np.ndarray | bool = True,
) -> GreeksMatrix:
    """Compute vectorized Price, Delta, Gamma, Vega, Vanna, and Volga in one fused pass."""
    K = np.asarray(strikes, dtype=np.float64)
    vol = np.maximum(np.asarray(iv, dtype=np.float64), 1e-5)
    sqrt_T = math.sqrt(max(T, 1e-10))
    sT = vol * sqrt_T
    q_imp = r - math.log(max(forward / spot, 1e-9)) / max(T, 1e-9)
    dq = math.exp(-q_imp * T)
    df = math.exp(-r * T)

    d1 = (np.log(forward / K) + 0.5 * vol * vol * T) / sT
    d2 = d1 - sT
    pdf_d1 = norm_pdf(d1)

    px = black76_price(forward, K, T, vol, r, is_call)
    delta = np.where(is_call, dq * norm_cdf(d1), dq * (norm_cdf(d1) - 1.0))
    gamma = dq * pdf_d1 / np.maximum(spot * sT, 1e-12)
    vega = df * forward * pdf_d1 * sqrt_T
    vanna = -dq * pdf_d1 * (d2 / vol)
    volga = vega * (d1 * d2 / vol)

    return GreeksMatrix(
        strikes=K, iv=vol, price=px, delta=delta, gamma=gamma, vega=vega, vanna=vanna, volga=volga
    )
