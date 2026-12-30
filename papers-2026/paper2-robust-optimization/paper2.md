---
title: "Robust Stochastic Optimization and Mathematical Decision Models for Economic Systems under Uncertainty: A Production–Inventory Study"
---

# Abstract

This paper compares robust and stochastic decision models in a reproducible production–inventory system under uncertain demand. Five policies are formulated as exact linear programs: nominal (mean demand), sample-average approximation (SAA), box-robust, distributionally robust optimization (DRO) with marginal mean-and-support ambiguity sets, and 95% CVaR. A closed-form chord result gives the exact DRO worst-case expectation for convex recourse, and a corner argument gives the exact box-robust counterpart. All policies are evaluated on the same 20,000 independent Monte-Carlo demand scenarios with confidence intervals, and the numerical audits verify capacity feasibility and objective consistency. SAA gives the lowest expected cost, the box-robust policy the lowest worst-case cost, DRO an intermediate position, and CVaR the lowest 95th-percentile cost in this instance. SAA convergence, capacity and penalty sensitivity, correlated-demand experiments, and scaling tests are reported. All numbers are produced by the accompanying script; demand parameters are illustrative and are not estimated from economic data.

**Keywords:** robust optimization; stochastic programming; distributionally robust optimization; CVaR; decision models; uncertainty; production and inventory

# 1. Introduction

Economic and engineering decisions must account for uncertain demand, prices, and capacity. Stochastic programming optimizes expected performance [3,13], robust optimization guarantees performance over an uncertainty set [2,8,12,17], and distributionally robust optimization optimizes over a family of plausible distributions [1,5,6,8,19]. These ideas also appear in robust games and market equilibria [4,18], in energy-system reviews [11–17], and in robust scalarization frameworks for sustainable economic decisions [7].

The research gap addressed here is the **joint, auditable comparison of expected-value, worst-case, distributionally robust, and risk-averse policies in one decision model**. The contributions are: (i) an exact chord-based DRO formulation with proof; (ii) an exact CVaR linear program; (iii) a common out-of-sample evaluation with confidence intervals and numerical audits; and (iv) SAA convergence, sensitivity, correlation, and scaling studies. The application is a four-product production–inventory model with illustrative parameters; it is not a claim that demand distributions were estimated from real economic data.

# 2. Mathematical Decision Model

## 2.1 Variables, constraints, and cost

For products \(j=1,\dots,n\), let \(x_j\ge0\) be first-stage production, with total capacity \(\sum_j x_j\le B\). In scenario \(\xi\), unmet demand \(u_j\ge0\) is penalized at \(p_j\), and surplus inventory \(v_j\ge0\) is salvaged at \(s_j\), with balance

$$x_j+u_j-v_j=\xi_j.$$

The total cost is \(c^{\top}x+\sum_j(p_ju_j-s_jv_j)\). All costs are in common cost units; production, demand, and inventory are in product units.

## 2.2 Policy formulations

- **Nominal:** optimize at mean demand \(\mu\).
- **SAA:** minimize \(c^{\top}x+\frac1S\sum_i Q(x,\xi_i)\) over \(S\) scenarios.
- **Box-robust:** minimize \(c^{\top}x+\max_{\xi\in\Xi}Q(x,\xi)\) over the box \(\Xi=\prod_j[\xi_j^{\min},\xi_j^{\max}]\).
- **DRO:** minimize the worst-case expectation over marginal ambiguity sets containing all distributions on \([\xi_j^{\min},\xi_j^{\max}]\) with mean \(\mu_j\).
- **CVaR\(_{0.95}\):** minimize \(c^{\top}x+\eta+\frac{1}{0.05S}\sum_i z_i\) subject to \(z_i\ge Q(x,\xi_i)-\eta\), \(z_i\ge0\) (Rockafellar–Uryasev form) [10].

## 2.3 Exact robust and DRO reductions

For fixed \(x\), the recourse \(q_j(x,\xi)\) is piecewise linear in \(\xi\) with slope \(s_j\) below \(x_j\) and slope \(p_j\) above \(x_j\). Since \(p_j\ge s_j\ge0\), \(q_j\) is nondecreasing and convex in \(\xi\). Therefore the box worst case is attained at the upper corner \(\xi^{\max}\).

For the DRO ambiguity set, the chord bound is proved as follows: (i) \(q_j\) is convex in \(\xi\) because its slopes satisfy \(s_j\le p_j\); (ii) a convex function lies below its chord on \([\xi_j^{\min},\xi_j^{\max}]\); (iii) taking expectations preserves the inequality; (iv) the two-point distribution with weights \(w_{\min}=(\xi_j^{\max}-\mu_j)/(\xi_j^{\max}-\xi_j^{\min})\) and \(w_{\max}=(\mu_j-\xi_j^{\min})/(\xi_j^{\max}-\xi_j^{\min})\) has mean \(\mu_j\) and attains the chord value; and (v) equality holds iff the distribution is supported on the endpoints or \(q_j\) is linear on the interval. Therefore, for any distribution with mean \(\mu_j\),

$$\mathbb{E}[q_j(x,\xi)]\le \frac{\xi_j^{\max}-\mu_j}{\xi_j^{\max}-\xi_j^{\min}}q_j(x,\xi_j^{\min})+\frac{\mu_j-\xi_j^{\min}}{\xi_j^{\max}-\xi_j^{\min}}q_j(x,\xi_j^{\max}).$$

The ambiguity set is a **product of marginal sets**: it imposes no joint coupling constraints. Because the recourse is separable across products, the worst-case expectation equals the sum of the marginal worst cases, and any coupling of the endpoint distributions attains it. Therefore independence between products is not required for the DRO objective, and the DRO objective is exactly the corresponding weighted-endpoint linear program.

# 3. Numerical Study

## 3.1 Data and optimal decisions

Parameters are \(c=(3,4,2,5)\), \(p=(10,12,8,15)\), \(s=(1,1.5,0.8,2)\), capacity \(B=100\), and independent uniform demand marginals on \([20,45]\), \([15,40]\), \([12,30]\), \([8,25]\). The LP objectives below use each policy’s own training criterion and are therefore not directly comparable; the common evaluation in Table 2 is the valid comparison.

| Policy | \(x_1\) | \(x_2\) | \(x_3\) | \(x_4\) | Sum \(x\) | LP objective |
|---|---|---|---|---|---|---|
| Nominal | 32.500 | 27.500 | 21.000 | 16.500 | 97.500 | 332.000 |
| SAA | 32.540 | 28.408 | 21.101 | 17.951 | 100.000 | 428.741 |
| Robust | 35.000 | 40.000 | 0.000 | 25.000 | 100.000 | 730.000 |
| DRO | 23.000 | 40.000 | 12.000 | 25.000 | 100.000 | 522.750 |
| CVaR95 | 35.221 | 30.999 | 14.511 | 19.270 | 100.000 | 593.178 |

*Table 1. Optimal first-stage decisions. All production sums satisfy \(\sum_jx_j\le B=100\).*

## 3.2 Common out-of-sample evaluation

Each policy is evaluated on the same 20,000 independent Monte-Carlo demand scenarios. “Shortage” means at least one product has unmet demand; per-product probabilities are stored in `results.json`.

| Policy | Expected cost (95% CI) | 95th pct. (bootstrap CI) | Out-of-sample CVaR95 | Worst case at \(\xi^{\max}\) | Shortage prob. (95% CI) |
|---|---|---|---|---|---|
| Nominal | 437.854 [436.682, 439.026] | 588.095 [584.981, 590.686] | 626.884 | 806.500 | 0.9418 [0.9384, 0.9449] |
| SAA | **430.816** [429.733, 431.899] | **570.974** [567.897, 573.885] | 607.289 | 783.838 | **0.9250** [0.9213, 0.9286] |
| Robust | 538.383 [537.616, 539.150] | 637.267 [635.353, 639.410] | 658.494 | **730.000** | 1.0000 [0.9998, 1.0000] |
| DRO | 512.329 [511.193, 513.464] | 649.267 [647.498, 651.279] | 670.494 | 742.000 | 1.0000 [0.9998, 1.0000] |
| CVaR95 | 442.259 [441.287, 443.231] | **566.140** [563.202, 568.242] | **599.170** | 770.702 | 0.9652 [0.9626, 0.9677] |

*Table 2. Common Monte-Carlo evaluation. Expected-cost intervals are normal approximations; percentile intervals use **1000 bootstrap replicates** with the 2.5/97.5 percentile method; shortage intervals use Wilson scores.*

The robust and DRO policies have shortage probability 1 because product 3 is produced at or below its demand lower bound. Per-product shortage probabilities are Robust = (0.4068, 0, 1, 0) and DRO = (0.8830, 0, 1, 0); product 3 is always short, so the any-product event equals 1. This is a consequence of optimizing worst-case cost, **not** a service-level objective; no chance-constrained or service-level guarantee is claimed. The largest cost in a finite Monte-Carlo sample need not equal the theoretical worst case: the simultaneous upper-demand corner has probability zero under continuous uniform marginals. Numerical audits confirm that all production sums are within capacity, the robust LP objective equals the worst-case cost at \(\xi^{\max}\) exactly, the DRO objective matches direct weighted-endpoint evaluation exactly, and the CVaR objective matches direct evaluation to \(2.3\times10^{-13}\).

![Optimal decisions and cost distributions](figs/robust_vs_saa.png)

*Figure 1. (a) Optimal first-stage production for the five policies; (b) Monte-Carlo total-cost distributions, with red crosses marking means.*

# 4. Sensitivity, Convergence, Correlation, and Scaling

## 4.1 SAA convergence

Across three seeds per scenario count, out-of-sample expected cost is:

| \(S\) | 100 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|
| Mean expected cost | 429.655 | 429.102 | 429.063 | 429.022 | 428.992 |
| Std across seeds | 0.469 | 0.165 | 0.038 | 0.030 | 0.018 |
| Mean runtime (s) | 0.0068 | 0.0545 | 0.1272 | 0.4224 | 2.3947 |

Expected cost stabilizes as \(S\) grows, while seed variability decreases.

## 4.2 Capacity and penalty sensitivity

Expected cost / worst-case cost at \(\xi^{\max}\) for selected policies:

| \(B\) | Nominal | SAA | Robust | DRO |
|---|---|---|---|---|
| 80 | 525.02 / 911.50 | 499.05 / 932.54 | 637.38 / 870.00 | 547.90 / 899.00 |
| 100 | 436.29 / 806.50 | 429.63 / 784.29 | 537.93 / 730.00 | 511.06 / 742.00 |
| 120 | 436.29 / 806.50 | 403.87 / 635.62 | 479.54 / 600.00 | 464.28 / 602.00 |
| 140 | 436.29 / 806.50 | 403.75 / 628.83 | 424.22 / 480.00 | 424.22 / 480.00 |

At \(B=140\), robust and DRO coincide because capacity is sufficient to produce all upper demands. Scaling the shortage penalty by \(\gamma=0.8,1.0,1.2\) changes SAA expected cost to 408.845, 429.632, and 450.181, and robust expected cost to 500.219, 537.932, and 575.645; the robust policy retains the lower worst-case cost in each case.

## 4.3 Correlated demand and scaling

For the Gaussian copula, the equicorrelation matrix \(\Sigma\) has diagonal 1 and off-diagonal \(\rho=0.3\); its eigenvalues are \(1-\rho>0\) and \(1+(n-1)\rho>0\), so \(\Sigma\) is positive definite. Samples are generated by \(Z=Lz\) with \(L=\mathrm{chol}(\Sigma)\), \(z\sim\mathcal{N}(0,I)\), \(U=\Phi(Z)\), and \(\xi=\xi^{\min}+U(\xi^{\max}-\xi^{\min})\). With \(\rho=0.3\), independent-SAA and correlated-SAA expected costs are 429.218 and 429.212, and shortage probabilities are 0.8352 and 0.8361, respectively. DRO and robust policies have expected costs 510.404 and 537.329 under the correlated evaluation. The DRO objective is unchanged by dependence because the recourse is separable and the ambiguity sets are marginal.

Scaling tests with 500 SAA scenarios give runtimes of 0.0496 s (4 products), 0.1048 s (8), 0.3426 s (16), 1.3334 s (32), and 4.8133 s (64); robust LPs take about 0.002–0.003 s. All LPs are solved exactly by HiGHS, so there is no heuristic optimality gap.

![Capacity sensitivity and SAA convergence](figs/sensitivity_saa.png)

*Figure 2. (a) Expected cost versus capacity; (b) SAA out-of-sample expected cost versus scenario count, with seed standard deviations.*

## 5. Original Contributions

1. An exact chord-based DRO formulation for a multi-product production–inventory decision model with marginal mean-and-support ambiguity sets, including a complete proof, equality conditions, and the observation that no independence assumption is required for separable recourse.
2. A common out-of-sample evaluation framework comparing nominal, SAA, box-robust, DRO, and CVaR policies using shared Monte-Carlo scenarios, confidence intervals, and numerical audits of capacity feasibility and objective consistency.
3. SAA convergence, capacity/penalty sensitivity, Gaussian-copula correlation, and scaling studies, together with the structural finding that chance-constrained service policies are non-binding or infeasible at the tested capacity \(B=100\).

# 6. Limitations

The demand model uses illustrative independent uniform marginals, with only a copula sensitivity check; it is not estimated from real economic data. The study uses four products. A chance-constrained service policy was analyzed but is **non-binding or infeasible at \(B=100\)**: SAA already saturates capacity, so aggregate production lower bounds do not change the solution, while higher per-product service quantiles exceed capacity. Therefore no chance-constrained policy is claimed; a meaningful service constraint requires increasing capacity or changing the objective. Chance constraints are discussed in the literature [9]. Wasserstein DRO is also future work. CVaR is evaluated only at 95%. Sensitivity studies cover capacity, penalties, correlation, and scaling, but not all parameters jointly. Runtimes are machine-specific; the exact environment is recorded in `papers-2026/README.md` and `requirements.txt`. Some references were verified through publisher/index listings and require manual checking before journal submission.

# 7. Conclusions

In this production–inventory instance, SAA minimizes expected cost, the box-robust policy minimizes worst-case cost, DRO gives an intermediate distributionally robust compromise, and CVaR gives the lowest 95th-percentile cost. The exact robust/DRO reductions and numerical audits make these comparisons reproducible. The results do not imply a universally best policy: the choice depends on whether expected cost, tail risk, worst-case cost, or service level is prioritized.

# References

1. Kuhn, D., Shafiee, S., & Wiesemann, W. (2025). Distributionally robust optimization. *Acta Numerica*. https://www.cambridge.org/core/journals/acta-numerica/article/distributionally-robust-optimization/5B4E65E3A5A2AEF24E218A6B34E6EAA2
2. Zhen, J., Kuhn, D., & Wiesemann, W. (2021). A Unified Theory of Robust and Distributionally Robust Optimization via the Primal-Worst-Equals-Dual-Best Principle. arXiv:2105.00760. https://arxiv.org/abs/2105.00760
3. Li, C., & Grossmann, I. E. (2021). A Review of Stochastic Programming Methods for Optimization of Process Systems Under Uncertainty. *Frontiers in Chemical Engineering, 2*. https://doi.org/10.3389/fceng.2020.622241
4. Crespi, G. P., Radi, D., & Rocca, M. (2025). Insights on the Theory of Robust Games. *Computational Economics, 65*, 717–761. https://doi.org/10.1007/s10614-023-10486-0
5. Lau, T. T.-K., & Liu, H. (2022). Wasserstein Distributionally Robust Optimization with Wasserstein Barycenters. arXiv:2203.12136. https://arxiv.org/abs/2203.12136
6. Wang, Z., Jiang, S., Lin, Y., Tao, Y., & Chen, C. (2025). A review of algorithms for distributionally robust optimization using statistical distances. *AIMS Journals, 21*(3), 1749–1770. https://doi.org/10.3934/jimo.2024147
7. Dedu, S., & Șerban, F. (2025). Modeling Sustainable Economic Decisions Under Uncertainty: A Robust Optimization Framework via Nonlinear Scalarization. *Sustainability, 17*(13), 6157. https://doi.org/10.3390/su17136157
8. Lin, F., Fang, X., & Gao, Z. (2022). Distributionally Robust Optimization: A review on theory and applications. *Numerical Algebra, Control and Optimization, 12*(1), 159–212.
9. Küçükyavuz, S., & Jiang, R. (2021). Chance-Constrained Optimization under Limited Distributional Information: A Review of Reformulations Based on Sampling and Distributional Robustness. arXiv:2101.08746. https://arxiv.org/abs/2101.08746
10. Chapman, M. P., Fauss, M., & Smith, K. M. (2021). On Optimizing the Conditional Value-at-Risk of a Maximum Cost for Risk-Averse Safety Analysis. arXiv:2106.00776. https://arxiv.org/abs/2106.00776
11. Bertsimas, D., & Kim, C. W. (2024). A Machine Learning Approach to Two-Stage Adaptive Robust Optimization. *European Journal of Operational Research*. https://www.sciencedirect.com/science/article/abs/pii/S0377221724004600
12. Rahim, S., Wang, Z., & Ju, P. (2022). Overview and applications of Robust optimization in the avant-garde energy grid infrastructure: A systematic review. *Applied Energy*. https://www.sciencedirect.com/science/article/abs/pii/S0306261922005165
13. Fan, H., Wang, C., Liu, L., & Li, X. (2022). Review of Uncertainty Modeling for Optimal Operation of Integrated Energy System. *Frontiers in Energy Research, 9*. https://doi.org/10.3389/fenrg.2021.641337
14. Mugenga, I. R., Geletu, S. A., Mirau, S. S., & Li, P. (2026). Distributed Optimization Under Uncertainty: A Cross-Paradigm Review and Future Directions. *Mathematics, 14*(19), 3489. https://doi.org/10.3390/math14193489
15. Brenner, A., Khorramfar, R., Sun, J., & Amin, S. (2024). A Deep Generative Learning Approach for Two-stage Adaptive Robust Optimization. arXiv:2409.03731; ICLR 2024. https://arxiv.org/abs/2409.03731
16. Beiser, F., Keith, B., Urbainczyk, S., & Wohlmuth, B. (2023). Adaptive sampling strategies for risk-averse stochastic optimization with constraints. *IMA Journal of Numerical Analysis, 43*(6). https://academic.oup.com/imajna/article/43/6/3729/6991354
17. Qiu, H., Gu, W., Liu, P., Sun, Q., Wu, Z., & Lu, X. (2022). Application of two-stage robust optimization theory in power system scheduling under uncertainties: A review and perspective. *Energy*. https://www.sciencedirect.com/science/article/abs/pii/S0360544222008453
18. Biefel, C., Liers, F., Rolfes, J., Schewe, L., & Zöttl, G. (2022). Robust Market Equilibria under Uncertain Cost. *European Journal of Operational Research*. https://www.sciencedirect.com/science/article/abs/pii/S0377221722001357
19. Shapiro, A. (2021). Bayesian Distributionally Robust Optimization. arXiv:2112.08625; Optimization Online 2021/12/8729. https://arxiv.org/abs/2112.08625
