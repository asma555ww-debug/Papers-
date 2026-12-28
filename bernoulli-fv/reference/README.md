# Reference implementation — tensor-product Bernoulli wavelet collocation

Independent Python reference implementation of the method analyzed in
`../corrected_manuscript.docx` (2D linear fractional Fredholm–Volterra equations of the
second kind with a weakly singular Riemann–Liouville Volterra kernel).

**Every number in `results_*.json` is produced by running the code in this folder.
No result is invented.**

## Files

- `bernoulli_collocation.py` — the implementation:
  - exact rational Gram–Schmidt orthonormalization of Bernoulli polynomials (sympy),
  - dyadic and γ-graded partitions; basis polynomial in the reference variable `s = x^{1/γ}`,
  - exact singular moments for the dyadic leading Volterra term (closed-form Beta moments),
  - composite Gauss–Legendre / Gauss–Jacobi quadrature (Gauss–Jacobi on the partial element
    handles the endpoint singularity `(x−t)^{α−1}` exactly),
  - collocation matrix assembly `A = V − λTv − μTf`, manufactured right-hand sides,
    L2/L∞ error evaluation, ∞-norm condition numbers via LU.
- `test_units.py` — unit checks: Gram–Schmidt orthonormality, exact moments vs numerical
  integration, Gauss–Jacobi weights, exact moments stored in the scheme.
- `run_e1.py` → `results_e1.json` — Experiment E1 (smooth exact solution).
- `run_e23.py` → `results_e23.json` — Experiments E2 (uniform mesh) and E3 (γ=4 graded mesh),
  plus a manufacturing-accuracy check (64 vs 128 elements per variable).
- `run_e4_sens.py` → `results_e4.json`, `results_sens.json` — Experiment E4 (singular-value
  study) and the condition-number sensitivity study.

Requirements: `numpy`, `scipy`, `sympy`. Run e.g. `python3 run_e1.py`.

## Parameters (as in the paper)

`α = 1/2`, `λ = 1`, `μ = 1/2`;
`k(x,t) = 1/3 + x1 t1 + x2 t2 + 0.3 sin(x1 t2 + x2 t1)`,
`k2(x,t) = 0.2 exp(−(x1 t1 + x2 t2))`;
E1: `u* = sin(π x1 x2) + (x1 x2)/2`; E2/E3: `u* = (x1 x2)^{1/2} + (x1 x2)^2`.

## Validation

- Unit tests pass (`python3 test_units.py`).
- E1 reproduces the full polynomial order: observed L2 rates
  M=2: 2.05, 2.01; M=3: 2.97, 3.00; M=4: 4.01, 4.00 (paper: 2.00/2.99/4.03–4.48).
- E2 confirms the saturation at `min{M, α+1/2} = 1`: observed rates ≈ 0.90–1.04 for all M.
- E3 confirms restoration of the full order on the γ=4 graded mesh:
  M=2: 1.57, 1.91; M=3: 2.99, 2.98; M=4: 4.31, 4.17 (paper: 1.46/1.83, 2.41/2.84, 4.22/4.31).
- E4 reproduces the paper's spectral observations almost exactly at M=2, K=3, N=256:
  separable smooth Fredholm kernel → numerical rank 1 (σ2/σ1 = 1.2e-15);
  non-separable smooth Fredholm kernel → numerical rank **41/256** at tolerance 1e-13 with
  σ32/σ1 = **2.84e-11** (paper: rank 41, σ32/σ1 = 2.8e-11);
  both singular Volterra matrices are numerically full rank (256/256).
- Manufacturing accuracy for the singular solution: Tv u* with 64 vs 128 elements per
  variable differs by ≤ 7e-8 at the sampled points.

## Honest differences from the paper's tables

These are observations of **this** implementation; they are reported, not smoothed over:

1. **E2, M=4 pre-asymptotic rates.** The paper reports rates 1.52/1.50 for M=4 and attributes
   them to a pre-asymptotic regime with eventual saturation at 1. This implementation gives
   1.04/1.02 already at K=2→3. The asymptotic saturation at 1 is confirmed in both, but the
   pre-asymptotic behaviour is implementation-dependent (quadrature orders, error evaluation).
   The manuscript text was therefore changed to state that the present data do not determine
   whether saturation at 1 is reached at larger K.
2. **Condition numbers on the uniform mesh.** In this implementation κ∞(A) grows mildly with K
   on the uniform mesh (e.g. M=2: 20.6 → 41.8 → 61.9 for K=1,2,3), while on the γ=4 graded mesh
   it is independent of K (M=2: ≈37.9; M=3: ≈1775; M=4: ≈9.0e4), consistent with Theorem 24
   and with the paper's graded-mesh values (≈50, 2.2e3, 1.1e5). The interpolation matrix alone
   has κ∞(V) = 4, independent of K, in both partitions. The uniform-mesh growth is flagged in
   `../CORRECTIONS_LOG.md` as an open point for the authors: Theorem 24 claims K-independent
   condition numbers on both partitions, and this reference implementation does not reproduce
   that on the uniform mesh. The cause (normalization of the discrete operator vs. the
   interpolation matrix) should be checked by the authors against their own code.
3. **Sensitivity to rounding-level perturbations.** Solving with `f` and with `f + δf`,
   `|δf| ~ 1e-12 |f|`, gives solution amplifications that are O(1) on the uniform mesh and
   grow with M (up to ~6e2 for M=4) but remain far below κ∞(A) on the graded mesh, and are
   independent of K there — consistent with the stability theory. Full data:
   `results_sens.json` (raw κ∞, row-equilibrated κ∞, and three amplification samples per
   configuration).

## Scope

The implementation is a reference for verification, not a performance-optimized solver:
dense assembly and dense LU are used, with N ≤ 1024. It does not reproduce the paper's exact
timings, and its quadrature orders (nGL=10 dyadic, nGL=14 graded, nGJ=14) follow the paper's
stated choices.
