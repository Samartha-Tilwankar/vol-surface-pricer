"""Unit tests for SVI surface calibration, arbitrage checks, and Greeks parity."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vol_surface import (
    SviParams,
    SviVolatilitySurface,
    black76_price,
    calibrate_svi_slice,
    compute_greeks_matrix,
    extract_breeden_litzenberger_rnd,
    implied_vol_brent,
    svi_total_variance,
)


def test_svi_sub_04bps_recovery_and_no_arbitrage() -> None:
    T, F = 45 / 365.0, 5800.0
    true_p = SviParams(0.0032, 0.022, -0.58, 0.01, 0.12)
    k_obs = np.linspace(-0.20, 0.15, 31)
    iv_obs = np.sqrt(svi_total_variance(k_obs, true_p) / T)

    res = calibrate_svi_slice(k_obs, iv_obs, T, F)
    assert res.rmse_bps < 0.4, f"Expected RMSE < 0.4 bps, got {res.rmse_bps}"
    assert res.butterfly_arb_free

    K_pdf, q_pdf = extract_breeden_litzenberger_rnd(res, r=0.04)
    assert np.all(q_pdf >= 0.0)
    area = float(np.trapezoid(q_pdf, K_pdf)) if hasattr(np, "trapezoid") else float(np.trapz(q_pdf, K_pdf))
    assert abs(area - 1.0) < 1e-3


def test_greeks_finite_difference_parity() -> None:
    spot, r, T = 500.0, 0.04, 0.25
    F = spot * np.exp(r * T)
    K = np.array([460.0, 500.0, 540.0])
    iv = np.array([0.24, 0.20, 0.18])
    gm = compute_greeks_matrix(spot, F, K, T, iv, r, is_call=True)

    # Verify Delta via bump-and-revalue
    eps = 1e-3
    p_up = black76_price((spot + eps) * np.exp(r * T), K, T, iv, r, True)
    p_dn = black76_price((spot - eps) * np.exp(r * T), K, T, iv, r, True)
    fd_delta = (p_up - p_dn) / (2.0 * eps)
    assert np.max(np.abs(gm.delta - fd_delta)) < 1e-5

    # Verify Vega via bump-and-revalue
    dv = 1e-5
    v_up = black76_price(F, K, T, iv + dv, r, True)
    v_dn = black76_price(F, K, T, iv - dv, r, True)
    fd_vega = (v_up - v_dn) / (2.0 * dv)
    assert np.max(np.abs(gm.vega - fd_vega)) < 1e-4

    # Verify Brent IV inversion round-trip
    iv_inv = implied_vol_brent(float(gm.price[1]), F, float(K[1]), T, r, True)
    assert abs(iv_inv - iv[1]) < 1e-6


def test_calendar_arbitrage_free_surface() -> None:
    k_obs = np.linspace(-0.18, 0.15, 25)
    data = [
        (30 / 365.0, 100.0, k_obs, np.sqrt(svi_total_variance(k_obs, SviParams(0.002, 0.015, -0.5, 0.0, 0.12)) / (30 / 365.0))),
        (90 / 365.0, 101.0, k_obs, np.sqrt(svi_total_variance(k_obs, SviParams(0.007, 0.035, -0.45, 0.0, 0.15)) / (90 / 365.0))),
    ]
    surf = SviVolatilitySurface.calibrate_surface(data)
    assert surf.calendar_arb_free()


if __name__ == "__main__":
    test_svi_sub_04bps_recovery_and_no_arbitrage()
    test_greeks_finite_difference_parity()
    test_calendar_arbitrage_free_surface()
    print("ALL SVI VOLATILITY SURFACE & GREEKS TESTS PASSED")
