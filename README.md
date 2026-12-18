# SVI Volatility Surface Calibrator & Greeks Engine

Arbitrage-free Stochastic Volatility Inspired (SVI) implied volatility surface calibrator enforcing Gatheral's butterfly ($g(k) \ge 0$) and calendar ($\partial_T w(k,T) \ge 0$) constraints, paired with Breeden-Litzenberger risk-neutral density extraction and fused vectorized Greeks (`Delta`, `Gamma`, `Vega`, `Vanna`, `Volga`).

## Key Modules
- `src/vol_surface/black_scholes.py`: Vectorized Black-76 pricing, Brent IV solver, and fused analytical first/second-order Greeks.
- `src/vol_surface/svi.py`: Raw SVI parameterization, Gatheral butterfly density $g(k)$, constrained nonlinear least-squares calibrator, and Breeden-Litzenberger RND.
- `src/vol_surface/surface.py`: Multi-expiry calendar-arbitrage-free total-variance surface interpolator and 500-strike Greeks matrix generator.

## Quickstart
```bash
pip install -r requirements.txt
python tests/test_vol_surface.py
python run_calibration.py
```
