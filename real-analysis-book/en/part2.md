# Part II: Advanced Analysis

# Chapter 11: Metric Spaces and Basic Topology

## 11.1 Definition and Examples

> **Definition 11.1.** A **metric space** $(X, d)$ has $d : X \times X \to [0,\infty)$ with: $d(x,y)=0 \iff x=y$; symmetry; triangle inequality $d(x,z) \le d(x,y) + d(y,z)$.

**Examples:** $|x-y|$ on ℝ; Euclidean $d_2$ on ℝⁿ; the **discrete** metric ($d = 0$ or $1$) — any set becomes a metric space; $C[a,b]$ with $d_\infty(f,g) = \sup_{[a,b]}|f-g|$ — "convergence here means uniform convergence", linking Chapters 11 and 14; $\ell^2$ with $d(x,y) = \big(\sum (x_n - y_n)^2\big)^{1/2}$ (Chapter 16).

## 11.2 Open, Closed, Boundary

> **Definition 11.2.** Open ball $B(a,r) = \{x : d(x,a) < r\}$; $E$ is **open** if a union of open balls; **closed** if its complement is open, equivalently it contains all its **limit points**.

**Theorem 11.3.** Arbitrary unions of opens are open; finite intersections are open (not arbitrary: $\bigcap_n (-\frac{1}{n}, \frac{1}{n}) = \{0\}$).

**Theorem 11.4 (Sequential characterization).** $E$ closed ⟺ limits of sequences in $E$ stay in $E$.

**Pivotal counterexample:** ℚ in ℝ is neither open nor closed; $\overline{\mathbb{Q}} = \mathbb{R}$ — density without closure.

## 11.3 Convergence and Completeness

> **Definition 11.5.** $x_n \to x$ iff $d(x_n, x) \to 0$; $(x_n)$ is Cauchy iff $d(x_m, x_n) \to 0$; $X$ is **complete** if every Cauchy sequence converges.

**Theorem 11.6.** ℝⁿ and $(C[a,b], \|\cdot\|_\infty)$ are complete.

*Proof sketch (completeness of $C[a,b]$).* A sup-norm Cauchy sequence is pointwise Cauchy; define $f(t) = \lim f_n(t)$; passing the uniform estimate to the limit gives $\|f_n - f\|_\infty \to 0$; uniform convergence preserves continuity (Ch. 14), so $f \in C[a,b]$. $\blacksquare$

ℚ is **not** complete (approximants of $\sqrt{2}$); every metric space has a **completion** via Cauchy-sequence equivalence classes — Chapter 1's technique again.

## 11.4 Density and Separability

Dense sets: polynomials in $C[a,b]$ (Stone–Weierstrass, Ch. 15). **Separable** = countable dense subset: ℝ, ℝⁿ, $C[a,b]$, $\ell^2$ yes; $\ell^\infty$ no — the first fault line between countable and uncountable infinity.

## 11.5 Exercises

1. Prove the triangle inequality for $\ell^2$ (Cauchy–Schwarz).
2. Balls; $E$ open ⟺ $E^c$ closed.
3. Classify open/closed: $[0,1)$, $(0,\infty)$, $\mathbb{Z}$, $\{\frac{1}{n}\}$, $\{\frac{1}{n}\}\cup\{0\}$.
4. Arbitrary intersections of closed sets are closed; arbitrary unions may not be.
5. $d(f,g) = \int_0^1|f-g|$ is an **incomplete** metric on $C[0,1]$ — why the sup norm came first.
6. Limit points of a set form a closed set.

---

# Chapter 12: Compactness in Metric Spaces

## 12.1 Equivalent Definitions

> **Definition 12.1.** In a metric space, $K$ is: **cover-compact** (every open cover has a finite subcover); **sequentially compact** (every sequence has a convergent subsequence); **totally bounded** (finite ε-balls cover for every ε); **limit-point compact**.

**Theorem 12.2.** In metric spaces these four are equivalent. *Proof map.* Cover ⟹ sequential (contradiction via neighborhoods that meet the sequence finitely); sequential ⟹ totally bounded (else build an ε-separated sequence); totally bounded + complete ⟹ cover-compact (Lebesgue/Cantor reduction). $\blacksquare$

## 12.2 Main Results

**Theorem 12.3 (Heine–Borel, general).** In ℝⁿ: compact ⟺ closed + bounded. **Fails in infinite dimensions:** the closed unit ball of $\ell^2$ is not compact ($\|e_n - e_m\| = \sqrt{2}$ — no Cauchy subsequence); the raison d'être of Banach/Hilbert theory.

**Theorem 12.4.** Continuous images of compact sets are compact (pull back the finite subcover).

**Consequences:** extreme values in metric spaces; uniform continuity on compacts (sequential proof as in 7.6); distance from a point to a compact set is attained.

## 12.3 Compactness, Completeness, Total Boundedness

**Theorem 12.5.** Compact ⟹ complete; in complete spaces: closed + totally bounded ⟺ compact. **Arzelà–Ascoli:** compactness in $C[a,b]$ ⟺ bounded + **equicontinuous** (advanced exercise).

## 12.4 Exercises

1. Compact subsets of Hausdorff (metric) spaces are closed.
2. Finite unions and arbitrary intersections of compacts.
3. Continuous on compact ⟹ uniformly continuous (metric proof).
4. Failure of "closed + bounded ⟹ compact" in $\ell^2$ and $C[0,1]$.
5. (Advanced) Prove Arzelà–Ascoli.
6. (Advanced) Compact metric spaces are separable with a countable base.

---

# Chapter 13: Sequences and Series of Functions

## 13.1 Functions as Points

For $(f_n)$ on $E$: does $f_n \to f$, in what sense, and do properties (continuity, differentiability, integrability) survive the limit?

**Founding example 13.1.** $f_n(x) = x^n$ on $[0,1]$ converges pointwise to a **discontinuous** function — pointwise convergence fails to preserve continuity near 1.

**Example 13.2.** $f_n(x) = \frac{\sin(nx)}{\sqrt n}$ converges uniformly to 0 while $f_n'(x) = \sqrt n \cos(nx)$ diverges pointwise — uniform convergence of functions does not transfer to derivatives.

## 13.2 Series of Functions

> **Definition 13.3.** $\sum f_n$ converges pointwise/uniformly iff its partial sums do. Pointwise necessary condition: $f_n \to 0$.

Examples: $\sum x^n = \frac{1}{1-x}$ on $(-1,1)$ (pointwise, not uniform); $\sum \frac{\sin(nx)}{n^2}$ uniformly (M-test).

## 13.3 Exercises

1. Pointwise limits and continuity transfer for $\frac{nx}{1+n^2x^2}$, $\frac{x}{1+nx}$, $nxe^{-nx^2}$.
2. All $f_n$ differentiable, limit not differentiable.
3. Uniqueness of pointwise and uniform limits.
4. Convergence domains of $\sum \frac{x^n}{n!}$ and $\sum \frac{(-1)^n x^{2n}}{(2n)!}$.

---

# Chapter 14: Pointwise and Uniform Convergence

## 14.1 Definition and Criteria

> **Definition 14.1.** $f_n \to f$ **uniformly** on $E$ iff $\sup_{x\in E}|f_n(x) - f(x)| \to 0$ — one $N$ works for all points.

**Sup criterion** and **Weierstrass M-test:** $|f_n(x)| \le M_n$ with $\sum M_n < \infty$ ⟹ $\sum f_n$ converges uniformly.

**Worked:** $x^n$ uniform on $[0, 1-\delta]$ but not on $[0,1)$; $\sum \frac{(-1)^n x^n}{n}$ uniform on $[-1, 0]$ via uniform Leibniz.

## 14.2 Transfer Theorems — the Heart of the Chapter

**Theorem 14.2 (Continuity).** Uniform limit of functions continuous at $a$ is continuous at $a$. *Proof (three-ε split):*
$$|f(x)-f(a)| \le |f(x)-f_n(x)| + |f_n(x)-f_n(a)| + |f_n(a)-f(a)| < \frac{\varepsilon}{3}+\frac{\varepsilon}{3}+\frac{\varepsilon}{3}$$
— uniformity pins the outer terms for **all** $x$ at once. $\blacksquare$

**Theorem 14.3 (Integration).** Uniform $f_n \to f$ on $[a,b]$, integrable $f_n$ ⟹ $f$ integrable and $\lim \int_a^b f_n = \int_a^b f$ (estimate via $\int|f_n - f| \le \varepsilon(b-a)$).

**Theorem 14.4 (Differentiation, series form).** If $f_n$ differentiable, $(f_n(x_0))$ converges at one point, and $f_n' \to g$ **uniformly**, then $f_n \to f$ uniformly and $f' = g$ (via $f_n(x) = f_n(x_0) + \int_{x_0}^x f_n'$ and Theorem 14.3).

**Warnings (counterexamples):** pointwise convergence preserves neither continuity ($x^n$) nor integrals ($nxe^{-nx^2}$: $\int_0^1 f_n \to \frac12 \neq 0$); uniform convergence of $f_n$ does not transfer to $f_n'$ (Example 13.2); pointwise series may forbid swapping sums.

## 14.3 Methodological Summary

"Uniform convergence + enough strength in derivatives" is what licenses swapping limits with integrals and derivatives; the full theory of swapping is completed in measure theory — domination (Ch. 21) replaces uniformity by an integrable common bound.

## 14.4 Exercises

1. Classify convergence: $x^n$ on $[0,1]$ and $[0,\frac{1}{2}]$; $\frac{\sin nx}{n}$ on ℝ; $xe^{-nx}$ on $[0,\infty)$.
2. Prove the M-test and the uniform alternating test.
3. Prove Theorem 14.3 from the Riemann criterion.
4. Build pointwise-not-uniform convergence to a continuous limit (backtracking test: $f_n(x_n) \not\to f(x)$ for some $x_n \to x$).
5. Prove **Dini's theorem**: monotone pointwise convergence to a continuous limit on a compact set is uniform.
6. (Advanced) Uniform limits of uniformly continuous functions are uniformly continuous.

---

# Chapter 15: Term-by-Term Operations; Power Series; Stone–Weierstrass

## 15.1 Power Series

> **Definition 15.1.** $\sum c_n(x-a)^n$ has **radius of convergence** $R = \big(\limsup_n \sqrt[n]{|c_n|}\big)^{-1}$ (Cauchy–Hadamard): absolute convergence on $|x-a| < R$, divergence outside; endpoints case by case.

**Theorem 15.2.** Inside the open interval of convergence a power series is $C^\infty$, and
$$f'(x) = \sum_{n\ge1} n c_n (x-a)^{n-1}, \qquad \int_a^x f(t)\,dt = \sum_{n\ge0} \frac{c_n (x-a)^{n+1}}{n+1},$$
with the same radius. *Proof idea.* $\sqrt[n]{n} \to 1$ preserves $R$; the M-test with $\sum n|c_n|r^{n-1}$ (geometric-like for $r < R$) plus Theorems 14.3–14.4. $\blacksquare$

**Applications:** $\frac{1}{(1-x)^2} = \sum (n+1)x^n$; $e^x = \sum \frac{x^n}{n!}$; $\ln(1+x) = \sum \frac{(-1)^{n-1}x^n}{n}$; solving ODEs by series.

## 15.2 Approximation — Stone–Weierstrass

**Theorem 15.3 (Weierstrass).** Every continuous function on $[a,b]$ is a uniform limit of polynomials.

**Theorem 15.4 (Stone–Weierstrass).** A subalgebra $A \subseteq C(K)$ ($K$ compact) that separates points and contains the constants is uniformly dense in $C(K)$.

**Significance:** the basis of numerical analysis and harmonic approximation — every continuous function is uniformly approachable by computable objects.

## 15.3 Exercises

1. Radii: $\sum n! x^n$, $\sum \frac{x^n}{n^2}$, $\sum \frac{(2x)^n}{n}$; endpoint behavior.
2. Compute $\sum_{n\ge1} \frac{n}{2^n} = 2$ and $\sum \frac{1}{n2^n} = \ln 2$ term-wise.
3. Verify $y' = y,\ y(0)=1$ has the exponential series as solution.
4. Prove Cauchy–Hadamard.
5. (Advanced) Bernstein polynomials: $B_n(f)(x) \to f$ uniformly.

---

# Chapter 16: Function Spaces; Banach and Hilbert Spaces

## 16.1 Normed Spaces

> **Definition 16.1.** A **norm** satisfies $\|x\| = 0 \iff x=0$, homogeneity, triangle inequality; a **Banach space** is a complete normed space.

**Reference examples:** $\|x\|_p$ on $\ell^p$, $1 \le p \le \infty$; $C[a,b]$ with $\|\cdot\|_\infty$ (Banach, Ch. 11); on finite-dimensional ℝⁿ all norms are equivalent (same topology).

## 16.2 Hilbert Spaces

> **Definition 16.2.** An **inner product** is linear in the first slot, conjugate-symmetric, positive definite, with $\|x\|^2 = \langle x,x\rangle$.

**Theorem 16.3 (Cauchy–Schwarz).** $|\langle x,y\rangle| \le \|x\|\,\|y\|$. *Proof.* $0 \le \|x - \lambda y\|^2$ for all λ; optimize λ. $\blacksquare$

**Theorem 16.4.** Orthogonal families are linearly independent; Gram–Schmidt orthonormalizes; among finite orthonormal spans, the orthogonal projection is the best approximation.

**Theorem 16.5 (Fourier in Hilbert).** For an orthonormal basis $(e_n)$:
$$x = \sum_n \langle x, e_n\rangle e_n, \qquad \|x\|^2 = \sum_n |\langle x, e_n\rangle|^2 \quad \text{(Parseval)}.$$
Hilbert spaces are the "kindest" infinite-dimensional spaces: Euclidean geometry survives.

## 16.3 Signposts to Chapter 26

$\ell^1 \subsetneq \ell^2 \subsetneq \ell^\infty$; $C[a,b]$ with the Riemann $L^1$ norm is **incomplete**, while Lebesgue's $L^1$ is complete — the decisive dividend of measure theory; Fourier series fail in $(C, \|\cdot\|_\infty)$ (du Bois-Reymond) yet succeed in $L^2$.

## 16.4 Exercises

1. $\ell^p$ is Banach for every $1 \le p \le \infty$.
2. $\|\cdot\|_1$ and $\|\cdot\|_\infty$ are not equivalent on $C[0,1]$ (spike example).
3. Parseval for finite orthonormal sets, then pass to limits.
4. Gram–Schmidt on $\{1, x, x^2\}$ in $C[-1,1]$ with $\int fg$.
5. (Advanced) Separable Hilbert spaces have countable orthonormal bases.
