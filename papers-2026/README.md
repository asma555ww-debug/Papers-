# Three New Complete Papers (2026)

This folder contains three complete English manuscripts, each with a Word file (`.docx`, equations in OMML and embedded figures), a Markdown source, a LaTeX source (`.tex`), Python code that generates **all** numerical results and figures, and a `results.json` file.

Existing files elsewhere in the repository are unchanged.

## 1) `paper1-xai-forecasting/`
**Explainable Artificial Intelligence and Advanced Mathematical Modeling for Nonlinear Time Series Forecasting under Uncertainty**

- `paper1.docx` — Word manuscript (19 references).
- `code/xai_forecasting.py` — generates a synthetic nonlinear autoregressive series, trains linear/polynomial/MLP forecasters, builds split-conformal intervals, and computes exact Shapley values.
- `figs/xai_forecasting.png`, `results.json`.

**Data note:** the numerical study uses a *synthetic* process `y_t = 0.4 y_{t-1} + 0.6 tanh(2 y_{t-1}) + N(0, 0.5^2)` to illustrate the methodology with real computations. Replace it with real data for publication experiments.

## 2) `paper2-robust-optimization/`
**Robust Stochastic Optimization and Mathematical Decision Models for Economic Systems under Uncertainty**

- `paper2.docx` — Word manuscript (19 references).
- `code/robust_vs_stochastic.py` — solves nominal, SAA (2000 scenarios), and robust linear programs for a four-product production/inventory decision problem and evaluates them on 20,000 independent Monte-Carlo demands.
- `figs/robust_vs_saa.png`, `results.json`.

## 3) `paper3-heat-composites/`
**Advanced Mathematical Modeling and Numerical Simulation of Heat Transfer in Composite Materials**

- `paper3.docx` — Word manuscript (18 references).
- `code/heat_composites.py` — solves three benchmark heat-transfer problems (steady composite wall with interfacial resistances and heat generation, transient slab, 2D circular inclusion) and compares with analytical solutions.
- `figs/steady_wall.png`, `figs/transient_slab.png`, `figs/inclusion_2d.png`, `results.json`.

## Reproduction

```bash
pip install numpy scipy matplotlib
cd paper1-xai-forecasting/code && python3 xai_forecasting.py
cd ../../paper2-robust-optimization/code && python3 robust_vs_stochastic.py
cd ../../paper3-heat-composites/code && python3 heat_composites.py
```

Each script rewrites its `results.json` and figures. Every number quoted in the manuscripts comes from these files.

## Reference policy

References are 2020–2026 wherever possible and include DOI/URL links. Some publisher pages block automated reading; those entries were confirmed through publisher/index listings and should be double-checked by the author before submission. No reference was invented.
