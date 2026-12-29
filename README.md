# Tetrad-EFE-PINN

Forward-mode Tetrad Physics-Informed Neural Network solver for Lorentzian-preserving solutions of the four-dimensional Einstein field equations (EFE) in PyTorch (`float64`).

By parameterizing an orthonormal tetrad field $e^a_\mu(x) \in \mathrm{GL}(4,\mathbb{R})$ instead of raw metric components, the induced metric $g_{\mu\nu} = \eta_{ab} e^a_\mu e^b_\nu$ satisfies $\det g = -[\det e]^2 < 0$ by construction. Curvature tensors (Christoffel symbols, Riemann tensor, Ricci tensor, Einstein tensor, and Kretschmann scalar) are computed via fused forward-mode automatic differentiation (`torch.func.vmap(jacfwd(...))`).

## Key Features

- **Strict Lorentzian signature preservation:** $0/20$ ($0.0\%$) signature violations across 20 random initializations, compared with $12/20$ ($60.0\%$) for an unconstrained metric head.
- **Fused forward-mode curvature engine:** $6.39\times$ to $9.90\times$ speedups over nested reverse-mode autograd in `float64` across batch sizes $B \in \{64, 256, 512, 1024\}$.
- **Five-seed analytical benchmark suite:** Validated against Schwarzschild, Reissner–Nordström, Schwarzschild–de Sitter, Schwarzschild–anti-de Sitter, and hard-BC flat-dust FLRW spacetimes.
- **Anisotropic relativistic star (Case 6):** Unbiased three-case anisotropy sweep ($\alpha \in \{-0.25, 0.00, +0.25\}$) solved directly from the 4D tensorial EFE and cross-checked against a high-precision `RK45` TOV reference.

## Summary of Results

### Analytical Benchmarks (5 Seeds, Median)

| Problem | Exact Analytical Reference | EFE Residual | Metric/Scale MAE | RelErr($K$) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. Schwarzschild | $f = 1 - 2M/r$, $K = 48M^2/r^6$ | $7.71 \times 10^{-6}$ | $2.87 \times 10^{-3}$ | $3.97 \times 10^{-2}$ | 50.9 |
| 2. Reissner–Nordström | $f = 1 - 2M/r + Q^2/r^2$ | $1.60 \times 10^{-6}$ | $1.87 \times 10^{-3}$ | $2.02 \times 10^{-2}$ | 53.8 |
| 3. Schwarzschild–dS | $f = 1 - 2M/r - \frac{\Lambda}{3}r^2$ | $7.22 \times 10^{-4}$ | $7.10 \times 10^{-3}$ | $1.76 \times 10^{-1}$ | 50.0 |
| 4. Schwarzschild–AdS | $f = 1 - 2M/r + \frac{|\Lambda|}{3}r^2$ | $3.90 \times 10^{-5}$ | $1.15 \times 10^{-2}$ | $2.10 \times 10^{-1}$ | 49.1 |
| 5. FLRW (hard BC) | $a(t) = t^{2/3}$, $K = 80/(27t^4)$ | $9.52 \times 10^{-9}$ | $4.46 \times 10^{-6}$ | $2.87 \times 10^{-4}$ | 47.2 |

### Case 6: Anisotropic Relativistic Star Sweep ($\rho_c = 0.05$, $R = 1.0$)

| $\alpha$ | $p_r(0)$ PINN | $p_r(0)$ RK45 | MAE($g_{00}$) | MAE($g_{11}$) | MAE($p_r$) | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $-0.25$ | $+9.6741 \times 10^{-3}$ | $+9.6814 \times 10^{-3}$ | $2.83 \times 10^{-5}$ | $1.68 \times 10^{-5}$ | $1.15 \times 10^{-5}$ | 50.0 |
| $+0.00$ | $+2.5880 \times 10^{-3}$ | $+2.5669 \times 10^{-3}$ | $5.83 \times 10^{-5}$ | $1.37 \times 10^{-4}$ | $2.61 \times 10^{-5}$ | 53.0 |
| $+0.25$ | $-4.4312 \times 10^{-3}$ | $-4.4146 \times 10^{-3}$ | $2.67 \times 10^{-5}$ | $2.51 \times 10^{-5}$ | $1.38 \times 10^{-5}$ | 53.5 |

## Requirements

- Python 3.9+
- PyTorch 2.0+ (with `torch.func`)
- SciPy
- NumPy
- Matplotlib

## Citation

If you use this code in your research, please cite:

```bibtex
@article{hussain2026tetrad,
  title   = {Forward-Mode Tetrad Physics-Informed Neural Networks for Lorentzian-Preserving Solutions of the Four-Dimensional Einstein Field Equations},
  author  = {Hussain, Mirza Mudassar and Bhatti, M. Z. and Rahman, Jamshaid Ul},
  year    = {2026},
  url     = {[https://github.com/Mirza-PU/Tetrad-EFE-PINN](https://github.com/Mirza-PU/Tetrad-EFE-PINN)}
}
