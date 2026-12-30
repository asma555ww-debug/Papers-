# Final Original Contributions

These are the final, verifiable contributions of the three studies. They are **study-level methodological and numerical contributions**, not claims of a new fundamental theory, a new forecasting architecture, or a new numerical discretization.

## Paper 1 — XAI and Nonlinear Time Series Forecasting

1. A leakage-free, time-ordered, multi-horizon evaluation protocol for real daily time series that jointly reports point accuracy (MSE/MAE/RMSE), conformal interval calibration with Wilson confidence intervals and interval scores, and exact MLP Shapley attribution.
2. A rolling-window conformal evaluation algorithm with an explicit no-leakage ordering rule: the interval at origin *i* is formed using only calibration residuals and residuals from earlier test origins; the current residual is appended only after evaluation. Real seasonal regime analysis is reported across three NOAA stations with quality-controlled data windows.
3. Exact interventional Shapley attribution for the deployed MLP itself (not a surrogate), including background-size stability, cross-station comparison, and lag-correlation caveats.
4. A reproducible regime-shift stress test (explicitly labelled synthetic) together with real seasonal coverage analysis to delimit claims about temporal dependence and distribution shift.

## Paper 2 — Robust Stochastic Optimization and Decision Models

1. An exact chord-based DRO formulation for a multi-product production–inventory decision model with marginal mean-and-support ambiguity sets, including a complete proof, equality conditions, and the observation that no independence assumption is required for separable recourse.
2. A common out-of-sample evaluation framework comparing nominal, SAA, box-robust, DRO, and CVaR policies using shared Monte-Carlo scenarios, confidence intervals, and numerical audits of capacity feasibility and objective consistency.
3. SAA convergence, capacity/penalty sensitivity, Gaussian-copula correlation, and scaling studies, together with the structural finding that chance-constrained service policies are non-binding or infeasible at the tested capacity `B = 100`.

## Paper 3 — Heat Transfer in Composite Materials

1. A verification and sensitivity framework for interfacial-resistance heat conduction: a derived finite-volume scheme with contact resistance, observed convergence orders, an exact steady energy-balance check, and a time-only versus joint space–time refinement analysis showing non-monotone large-`r` Crank–Nicolson behavior and the spatial error floor.
2. Sensitivity and uncertainty studies for interfacial resistance, inclusion radius/volume fraction, conductivity ratio, and Monte-Carlo parameter uncertainty.
3. An independent P1 finite-element check with homogeneous validation and fine-grid FDM/FEM/Maxwell–Garnett comparison, explicitly delimiting the dilute validity of Maxwell–Garnett.
