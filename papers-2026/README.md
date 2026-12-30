# Three Complete Papers — Revised Edition

This folder contains three complete English manuscripts after a detailed scientific review. The final original contributions are summarized in `ORIGINAL_CONTRIBUTIONS.md` and in a dedicated **Original Contributions** section of each manuscript. Each paper includes a Word file (`.docx`, OMML equations, embedded figures and tables), Markdown and LaTeX sources, Python code that generates **all** numerical results and figures, and a `results.json` file. Existing files elsewhere in the repository are unchanged.

## 1) `paper1-xai-forecasting/`
**Explainable Artificial Intelligence and Advanced Mathematical Modeling for Nonlinear Time Series Forecasting under Uncertainty**

- `paper1.docx` — revised Word manuscript (21 references).
- Real data: NOAA/GHCN-Daily daily wind speed (AWND, mph), using the existing `windpaper/data/` CSV files. Buffalo and Boston use 5000 complete days (2011-04-25 to 2024-12-31); New York uses the longest qualifying recent window of 1000 days (2022-04-07 to 2024-12-31) with 5 isolated missing values (max gap 2 days) interpolated.
- **Data-quality rule:** select the longest recent window with missing fraction ≤ 5% and longest gap ≤ 7 days, trying 5000/4000/3000/2000/1500/1000-day windows; stations with no qualifying window are excluded.
- Forecast indexing: at origin `t`, features `(y_t,...,y_{t-L+1})`, target `y_{t+H}`, with `H = 1, 7, 30` days and time-ordered 70/15/15 splits built inside each split.
- Models: persistence, linear AR ridge, quadratic NARX ridge, and a one-hidden-layer tanh MLP.
- Uncertainty: global split-conformal versus rolling-window conformal intervals, Wilson coverage intervals, and interval scores.
- Explainability: exact interventional Shapley values for the MLP, including background-size and cross-station stability.
- Additional studies: multi-seed MLP uncertainty, moving-block bootstrap, lag and coverage-level sensitivity, and a clearly labelled synthetic regime-shift stress test.
- `code/xai_forecasting.py`, `figs/xai_forecasting.png`, `figs/xai_diagnostics.png`, `results.json`.

## 2) `paper2-robust-optimization/`
**Robust Stochastic Optimization and Mathematical Decision Models for Economic Systems under Uncertainty: A Production–Inventory Study**

- `paper2.docx` — revised Word manuscript (19 references).
- Five exact LP policies: nominal, SAA, box-robust, DRO with marginal mean+support ambiguity sets (closed-form chord result with proof), and 95% CVaR.
- Common evaluation on 20,000 independent Monte-Carlo demands with confidence intervals, plus numerical audits of capacity and objective consistency.
- Additional studies: SAA convergence over scenario counts and seeds, capacity and penalty sensitivity, Gaussian-copula correlated demands, and scaling tests.
- Demand parameters are illustrative and are not estimated from economic data.
- `code/robust_vs_stochastic.py`, `figs/robust_vs_saa.png`, `figs/sensitivity_saa.png`, `results.json`.

## 3) `paper3-heat-composites/`
**Advanced Mathematical Modeling and Numerical Simulation of Heat Transfer in Composite Materials**

- `paper3.docx` — revised Word manuscript (18 references).
- Derived finite-volume scheme with contact resistance and Crank–Nicolson scheme, with interface conditions and stability discussion.
- Benchmarks: steady three-layer wall with interfacial resistances and heat generation, transient slab, and 2D circular inclusion.
- Reports observed convergence orders, steady energy-balance residual, runtimes, interface-resistance sensitivity, inclusion radius/conductivity-ratio sensitivity, and Monte-Carlo parameter uncertainty.
- Phases are isotropic with constant scalar properties; parameters are illustrative benchmark values. PINN and lattice Boltzmann methods are literature only.
- `code/heat_composites.py`, `code/fem_inclusion.py` (independent P1 FEM check), `figs/steady_wall.png`, `figs/transient_slab.png`, `figs/transient_time_refinement.png`, `figs/inclusion_2d.png`, `figs/sensitivity_interface.png`, `figs/sensitivity_inclusion.png`, `figs/fem_inclusion.png`, `results.json`, `fem_results.json`.

## Reproduction

Environment used: Python 3.12.16, numpy 2.6.0, scipy 1.18.1, matplotlib 3.11.2, pandas 3.1.2, pypandoc_binary 1.17 (Pandoc 3.9), python-docx 1.2.0. Hardware/OS: Intel Xeon Platinum 8581C @ 2.30GHz, Linux 6.18.62 x86_64. Exact package versions are in `requirements.txt`; runtimes are machine-specific.

```bash
pip install -r requirements.txt
cd paper1-xai-forecasting/code && python3 xai_forecasting.py
cd ../../paper2-robust-optimization/code && python3 robust_vs_stochastic.py
cd ../../paper3-heat-composites/code && python3 heat_composites.py
cd ../../paper3-heat-composites/code && python3 fem_inclusion.py
```

Each script rewrites its `results.json` and figures. Paper 1 reads the existing NOAA CSV files from `windpaper/data/`; no external data are downloaded.

## Reference and claim policy

References are 2020–2026 wherever possible and include DOI/URL links. Some publisher pages block automated reading; those entries were confirmed through publisher/index listings and should be double-checked by the author before submission. The manuscripts explicitly separate implemented methods from literature-only methods, state their limitations, and avoid claiming results that the included computations do not support.
