# Bernoulli Wavelet Methods for Fractional Fredholm–Volterra Integral Equations

Three complete research papers with professional, fully editable (native Word/OMML) equations.

## Papers (Word files)

1. **`paper1_draft.docx`** — Generalized Bernoulli Wavelet Collocation for Non-Separable Fractional Fredholm–Volterra Integral Equations: Tensor-Product Approximation, Stability, and Convergence Analysis
2. **`paper2_draft.docx`** — Adaptive Bernoulli Wavelet Methods for Nonlinear Fractional Fredholm–Volterra Integral Equations: Existence, Uniqueness, Stability, and A Posteriori Error Estimation
3. **`paper3_draft.docx`** — Multidimensional Bernoulli Wavelet Approximation for Fractional Fredholm–Volterra Integral Equations: High-Order Extensions, Numerical Stability, and Convergence Analysis

Each `.docx` contains all equations as native Office Math (OMML) objects — editable directly in Microsoft Word, LibreOffice, or Google Docs (with equation support). No images.

## Source (LaTeX + numerics)

- `paper1/`, `paper2/`, `paper3/` — full LaTeX source per paper (`main.tex`, `part2–4.tex`, `tables.tex`, `refs*.bib`).
- `numerics/` — Node.js (`*.mjs`) experiment codes and Python table generators reproducing all numerical results:
  - 1D Bernoulli collocation solvers (linear `solver.mjs`, nonlinear `solver_nl.mjs`, `solver2d.mjs` 2D tensor product),
  - experiments `exp_paper1*.mjs`, `exp_paper2.mjs`, `exp_paper3*.mjs` (convergence rates, conditioning, spectra),
  - results in `numerics/results/*.json`.
- `expand_macros.py`, `build_docx.py` — reproducible build pipeline converting the LaTeX sources to Word with OMML equations (pandoc + citeproc).

## Verification summary

- Paper 1: 1707 OMML equations, 8 tables.
- Paper 2: 1249 OMML equations, 81 display equations, 4 tables, 0 build warnings.
- Paper 3: 1161 OMML equations, 72 display equations, 4 tables, 0 build warnings, all citations resolved.
- Numerics: smooth problems converge at the theoretical rates (2.00/2.99/4.03 for M=2,3,4); graded meshes restore rate M for α = 1/2 singular solutions; Fredholm kernels with separable structure give rank-1 tensors while non-separable kernels give full numerical rank, as analyzed in the papers.
