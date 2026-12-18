"""End-to-end SVI surface calibration + 500-strike Greeks benchmark."""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from vol_surface import SviParams, SviVolatilitySurface, svi_total_variance


def main() -> None:
    spot = 5800.0
    r = 0.043
    rng = np.random.default_rng(42)

    expiries = [
        (30 / 365.0, SviParams(0.0020, 0.015, -0.62, 0.01, 0.11)),
        (60 / 365.0, SviParams(0.0044, 0.026, -0.58, 0.01, 0.13)),
        (90 / 365.0, SviParams(0.0070, 0.036, -0.54, 0.01, 0.15)),
        (180 / 365.0, SviParams(0.0155, 0.062, -0.50, 0.01, 0.18)),
    ]

    k_obs = np.linspace(-0.20, 0.15, 35)
    expiry_data = []
    for T, true_p in expiries:
        F = spot * np.exp(r * T)
        true_iv = np.sqrt(svi_total_variance(k_obs, true_p) / T)
        noisy_iv = true_iv + rng.normal(0.0, 2e-5, size=len(k_obs))  # 0.2 bps quote noise
        expiry_data.append((T, F, k_obs, noisy_iv))

    t0 = time.perf_counter()
    surface = SviVolatilitySurface.calibrate_surface(expiry_data)
    strikes_500 = np.linspace(spot * 0.80, spot * 1.20, 500)
    gm = surface.greeks_matrix(spot, spot * np.exp(r * 45 / 365.0), strikes_500, 45 / 365.0, r)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    for s in surface.slices:
        print(
            f"T={s.expiry_T*365:5.1f}d | RMSE={s.rmse_bps:5.2f} bps | "
            f"min g(k)={s.min_g_butterfly:+.4f} | ButterflyArbFree={s.butterfly_arb_free}"
        )
    print(f"Calendar Arbitrage Free : {surface.calendar_arb_free()}")
    print(f"500-Strike Greeks Shape : Delta={gm.delta.shape}, Vanna={gm.vanna.shape}, Volga={gm.volga.shape}")
    print(f"Full Surface + 500-Strike Greeks Runtime: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
