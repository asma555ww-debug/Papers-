# Part IV: Advanced Topics for Graduate Students

# Chapter 25: Introduction to Functional Analysis

## 25.1 Topological Vector Spaces

> **Definition 25.1.** A **topological vector space** is a vector space $X$ over ℝ (or ℂ) whose addition and scalar multiplication are continuous in a topology.

The natural ladder: metric (Ch. 11) → normed (Ch. 16) → topological linear. Normed spaces are the most productive; bare topologies are unavoidable for distributions and weak duals.

**Reference examples:** $C(K)$ with the sup norm; $L^p$ (Ch. 23); $\ell^p$; the distribution space $\mathcal{D}'$ (differentiating anything — the basis of modern PDE); Sobolev spaces $W^{k,p}$ (weak derivatives in $L^p$ — the key to weak solutions).

## 25.2 Why Functional Analysis?

Classical analysis studies one function; functional analysis studies **the whole space of functions as a geometric object**: its dimension, completeness, compact subsets, operators. **Guiding example:** the Mean Value Theorem (Ch. 8) in operator form — the differentiation operator $D : C^1[0,1] \to C[0,1]$; existence questions become questions about operators, resolved by fixed-point theorems (Ch. 29).

## 25.3 Exercises

1. Addition and scalar multiplication are continuous in normed spaces.
2. Sobolev embedding $W^{1,p}(0,1) \hookrightarrow C[0,1]$ for $p > 1$ (Morrey).
3. Read on distributions: $\mathcal{D}(\Omega)$, $\mathcal{D}'$, and the distributional derivative of the Heaviside function.

---

# Chapter 26: Bounded Linear Operators

## 26.1 Definition and the Operator Norm

> **Definition 26.1.** $T : X \to Y$ linear is **bounded** iff
> $$\|T\| = \sup_{\|x\| \le 1} \|Tx\| < \infty.$$
> $B(X,Y)$ with this norm is Banach whenever $Y$ is.

**Theorem 26.2.** Linear $T$: bounded ⟺ continuous at a point ⟺ continuous. *Proof.* Continuity at 0 makes the image of a ball bounded; linearity scales it. $\blacksquare$

## 26.2 Reference Examples

1. $D : C^1[0,1] \subset C[0,1] \to C[0,1]$ is **unbounded** ($\|D(\sin nt)\|_\infty = n$); the Volterra operator $Kf(t) = \int_0^t f(s)\,ds$ is bounded with $\|K\| \le 1$ — why differential equations are intrinsically "harder" than integral ones.
2. **Integral operators:** $(Kf)(x) = \int_a^b k(x,y)f(y)\,dy$ with continuous kernel: bounded, $\|K\| \le (b-a)\|k\|_\infty$; on $L^2$: $\|K\| \le \|k\|_{L^2}$ — the basis of Chapter 29.
3. **Functionals:** evaluation $f \mapsto f(a)$ on $C[a,b]$, norm 1; $f \mapsto \int fg$ — the duality of Ch. 23.

## 26.3 Compact Operators

> **Definition 26.3.** $T$ is **compact** iff the image of the unit ball is relatively compact — equivalently, images of bounded sequences have convergent subsequences.

**Theorem 26.4.** Compact operators form a two-sided ideal; a compact operator on an infinite-dimensional space is never boundedly invertible (else the unit ball would be compact — contradicting 12.3).

**Examples:** integral operators with continuous kernels are compact on $C[a,b]$ (Arzelà–Ascoli!) — the direct bridge to Fredholm theory; the diagonal operator $(\lambda_n)$ on $\ell^2$ is compact iff $\lambda_n \to 0$.

## 26.4 Exercises

1. $\|ST\| \le \|S\|\,\|T\|$; completeness of $B(X,Y)$.
2. Integral operators with continuous kernels are compact (Arzelà–Ascoli).
3. Compact operators map weakly convergent sequences to norm-convergent ones.
4. The diagonal operator on $\ell^2$: norm, spectrum, compactness criterion.
5. (Research) Singular values and the infinite-dimensional SVD.

---

# Chapter 27: The Hahn–Banach Theorem

## 27.1 Analytic Form

> **Theorem 27.1 (Hahn–Banach, real).** Let $p : X \to \mathbb{R}$ be sublinear ($p(x+y) \le p(x)+p(y)$; $p(\lambda x) = \lambda p(x)$ for $\lambda \ge 0$). If $f$ is linear on a subspace $M$ with $f \le p$ on $M$, then $f$ extends to a linear $F$ on $X$ with $F \le p$.

*Proof (one-dimensional extension).* Adding $x_0 \notin M$, we need $\alpha = F(x_0)$ with, for all $m_1, m_2 \in M$:
$$f(m_1) - p(m_1 - x_0) \le \alpha \le p(m_2 + x_0) - f(m_2).$$
The bounds meet because $f(m_1) + f(m_2) = f(m_1+m_2) \le p(m_1+m_2) \le p(m_1 - x_0) + p(m_2 + x_0)$. **All dimensions:** order partial extensions by inclusion; Zorn's lemma gives a maximal one; a smaller domain would allow one more extension — contradiction. $\blacksquare$

> **Theorem 27.2 (Normed form).** In a normed space, dominated extensions preserve the operator norm; and for every $x_0 \ne 0$ there is a functional $F$ with $\|F\| = 1$ and $F(x_0) = \|x_0\|$ (the separating corollary).

## 27.2 Applications

1. Nontrivial duals: every nonzero normed space has rich functionals — even when no explicit dual is known ($L^\infty$, $C_b$).
2. Geometric forms: separation of convex sets — the basis of convex programming.
3. Closure criteria via duals: membership in $\overline{\text{span}}$ tested by annihilators.
4. Reflexivity: $L^p$ reflexive for $1 < p < \infty$; $L^1$, $L^\infty$, $C(K)$ are not.

## 27.3 Methodological Note

This is the first theorem in the book **unprovable without the Axiom of Choice (Zorn)** — the promised return of Research Problem 3 of Chapter 1. In separable spaces one can dodge full choice (induction on a countable basis + completeness); in general, no.

## 27.4 Exercises

1. Complete the one-dimensional extension with well-definedness of α.
2. Derive the normed form (take $p(x) = \|f\|_M\|x\|$).
3. Closed subspaces of Banach spaces admit closed complementary subspaces? (Trick question — use HB to show the right statement.)
4. For $x \ne y$ construct a separating functional.
5. (Research) The Banach–Mazur distance.

---

# Chapter 28: Open Mapping and Closed Graph

## 28.1 The Uniform Boundedness Principle

> **Theorem 28.1 (Banach–Steinhaus).** $\{T_\alpha\} \subseteq B(X, Y)$, $X$ Banach: pointwise boundedness ($\sup_\alpha \|T_\alpha x\| < \infty$ for each $x$) implies uniform boundedness ($\sup_\alpha \|T_\alpha\| < \infty$).

*Proof idea.* $E_n = \{x : \sup_\alpha \|T_\alpha x\| \le n\}$ are closed and cover $X$; by **Baire's theorem** one has interior; a uniform bound on a ball rescales to the unit ball. $\blacksquare$

**Classic consequence:** there exists a continuous function whose Fourier series diverges at a point (du Bois-Reymond, via 28.1 on the partial-sum operators).

## 28.2 The Open Mapping Theorem

> **Theorem 28.2.** A bounded surjective linear $T$ between Banach spaces maps open sets to open sets.

*Proof idea.* By Baire, some $\overline{T(B(0, nr))}$ has interior; rescaling gives $B(0, \frac{s}{2}) \subseteq \overline{T(B(0,r))}$; a two-pass argument (approximate, then correct with a smaller ball, summing a convergent series of corrections) yields $B(0, \frac{s}{2}) \subseteq T(B(0, 2r))$. $\blacksquare$

> **Theorem 28.3 (Bounded inverse).** A continuous bijection between Banach spaces has a bounded inverse.

## 28.3 The Closed Graph Theorem

> **Definition 28.4.** A linear $T : D(T) \subseteq X \to Y$ is **closed** iff $x_n \to x$ in $D(T)$ and $Tx_n \to y$ imply $x \in D(T)$ and $Tx = y$.

> **Theorem 28.5 (Closed graph).** A closed linear operator defined on **all** of a Banach space is bounded.

*Proof idea.* The graph norm $\|x\| + \|Tx\|$ makes $X$ Banach (closedness); the identity between the two Banach norms is continuous both ways (bounded inverse); hence $\|Tx\| \le C\|x\|$. $\blacksquare$

**Application:** differential operators are **closed but unbounded** on their natural domains in $L^2$; instead of proving boundedness (impossible), one proves closedness (easy) and applies 28.5 or its relatives to control solutions.

## 28.4 Exercises

1. Prove Baire's theorem.
2. Full proof of Theorem 28.1.
3. Deduce du Bois-Reymond's divergence example.
4. Prove the bounded inverse theorem and its use for well-posedness of $Tx = y$.
5. Show differential operators on $C^1$ domains are closed and unbounded in $L^2$.
6. (Research) Interpolation spaces and Riesz–Thorin.

---

# Chapter 29: Applications to Integral Equations and Analysis

## 29.1 Fredholm Equations of the Second Kind

$$f(x) = g(x) + \lambda \int_a^b K(x, y) f(y)\,dy, \qquad (I - \lambda K)f = g$$
with continuous (or $L^2$) kernel $K$; $K$ is a compact operator (Ch. 26).

**Theorem 29.1 (Neumann series / Fredholm alternative).** If $|\lambda|\,\|K\| < 1$ there is a unique solution
$$f = (I - \lambda K)^{-1} g = \sum_{n=0}^\infty \lambda^n K^n g$$
(the Neumann series, convergent in norm). In general: the exceptional $\lambda$ form a discrete spectrum, and at an exceptional value either no solution exists or the solution space has dimension equal to $\dim\ker(I - \lambda K^*)$ (Fredholm's alternative for compact operators).

## 29.2 Volterra Equations and Successive Approximations

$$f(x) = g(x) + \lambda \int_a^x K(x,y) f(y)\,dy$$
The Volterra operator is compact with **spectrum $\{0\}$** — every λ works; the solution exists and is unique for all λ, constructed by Picard iteration $f_{n+1} = g + \lambda K f_n$. **The unification:** this is exactly the proof of existence and uniqueness for ODEs (Picard–Lindelöf) after rewriting the ODE as an integral equation — one fixed-point principle (Banach on complete spaces) governs all of these theorems.

## 29.3 Further Applications

1. **Weak PDE:** Sobolev spaces + Lebesgue = the standard framework for modern PDE; embeddings (Sobolev–Morrey) convert derivative information into regularity.
2. **Probability:** random variables live in $L^2$; least squares = Hilbert projection; stochastic processes run on $L^2$ machinery.
3. **Harmonic analysis:** the Fourier transform is unitary on $L^2(\mathbb{R})$ (Plancherel) — the infinite-dimensional completion of Chapter 16.
4. **Numerical analysis:** Galerkin/finite-element methods are projections onto finite-dimensional subspaces; convergence is governed by $L^2$ and $H^1$ norms — **Lebesgue theory at work in computational engineering.**

## 29.4 Exercises and Research Problems

1. Solve a separable-kernel Fredholm equation $K(x,y) = u(x)v(y)$ explicitly.
2. Prove convergence of the Neumann series in $C[a,b]$ and in $L^2$; compare the hypotheses.
3. Prove Picard–Lindelöf via the Volterra rewriting.
4. (Research) Self-adjoint compact operators and the spectral theorem — the bridge to quantum mechanics.
5. (Research) Transport/radiative-transfer equations and $C_0$-semigroups.

---

# Chapter 30: Selected Research Topics

## 30.1 The Map So Far

The reader now owns: the construction and completeness of ℝ (2–3); sequences and series (4–5); continuity, differentiation, Riemann integration (6–10); metric spaces and compactness (11–12); uniform convergence (13–15); Banach and Hilbert spaces (16); measure theory and the Lebesgue integral (17–22); $L^p$ (23); modes of convergence (24); functional analysis (25–29). **What lies beyond:**

## 30.2 Research Directions

1. **Modern harmonic analysis:** singular integrals, T(1) theorem — Hölder/Minkowski pushed to nonlinear operators.
2. **Bounded variation and BV functions:** the fine structure of the true FTC; geometric analysis of variation.
3. **Geometric measure theory:** Federer's rectifiability, currents, sets of finite perimeter — Lebesgue's world made geometric.
4. **Nonlinear functional analysis:** Morse theory, Sobolev maps, optimal transport (Villani: from Lebesgue to optimization).
5. **Advanced probability:** Brownian motion, SDEs, Itô calculus — all on $L^2$ and the modes of Chapter 24.
6. **Open contemporary problems:** unique ergodicity conjectures; infinite-dimensional compactness questions (Grothendieck); fine structure of non-self-adjoint compact operators.

## 30.3 Capstone Research Project

**Project:** solve a Fredholm equation $f = g + \lambda Kf$ (choose a kernel) three ways — (1) the theoretical Neumann series, (2) numerical Picard iteration, (3) a Galerkin finite-dimensional reduction — and write a report documenting: the convergence theory from Chapters 26 and 29, a numerical experiment (Python, exported figures), and a critical comparison. **Goal:** demonstrate the theoretical unity (Lebesgue + Banach) at work in computation — the essence of modern real analysis.

---

# Appendices

## Appendix A: Notation

| Symbol | Meaning |
|---|---|
| $\mathbb{N}, \mathbb{Z}, \mathbb{Q}, \mathbb{R}, \mathbb{C}$ | standard number sets |
| $\overline{\mathbb{R}}$ | ℝ with $\pm\infty$ |
| $\sup, \inf, \limsup, \liminf$ | suprema and infima (sets and sequences) |
| $\chi_E$, $1_E$ | indicator function |
| $m, m^*$ | Lebesgue measure, outer measure |
| $\mathcal{B}, \mathcal{L}$ | Borel and Lebesgue σ-algebras |
| a.e. | almost everywhere |
| $\|f\|_p, \|f\|_\infty$ | $L^p$ norms |
| $C[a,b], C^1, W^{k,p}$ | continuous, continuously differentiable, Sobolev |
| $B(X,Y), \|T\|$ | bounded operators and the operator norm |
| $\langle \cdot, \cdot \rangle$ | inner product |
| $d(x,y), B(x,r)$ | metric, open ball |
| $\sigma(\mathcal{E})$ | generated σ-algebra |

## Appendix B: Glossary (English–عربي)

| English | عربي |
|---|---|
| Metric space / metric | فضاء متري / مترية |
| Open / Closed / Boundary | مفتوح / مغلق / حدّي |
| Compact / Relatively compact | مدمج / مضبوط نسبيًا |
| Totally bounded / Separable | كليًا محدود / قابل للفصل |
| Pointwise / Uniform convergence | تقارب نقطي / منتظم |
| Weierstrass M-test | اختبار M |
| Power series / Radius of convergence | متسلسلة قوية / نصف قطر التقارب |
| Normed / Banach / Hilbert space | فضاء معياري / باناخ / هيلبرت |
| Inner product / Orthogonal | جداء داخلي / متعامد |
| σ-algebra | طور المجموعات |
| Outer measure / Lebesgue measure | قياس خارجي / قياس ليبيغ |
| Measurable / Simple function | قابل للقياس / دالة بسيطة |
| Monotone / Dominated convergence | تقارب رتيب / مهيمن |
| Lp space / Hölder / Minkowski | فضاء $L^p$ / هولدر / مينكوفسكي |
| In measure / Almost surely | في القياس / شبه مؤكد |
| Bounded / Compact operator | مؤثر محدود / مدمج |
| Linear functional / Dual space | وظيفة خطية / المزدوجة |
| Open mapping / Closed graph | تطبيق مفتوح / مجال مغلق |
| Neumann series / Fixed point | متسلسلة نيومان / نقطة ثابتة |
| Fredholm / Volterra equation | معادلة فريدولم / فولتيرا |

## Appendix C: References

1. W. Rudin, *Principles of Mathematical Analysis*, 3rd ed., McGraw-Hill, 1976.
2. S. Abbott, *Understanding Analysis*, 2nd ed., Springer, 2015.
3. T. Tao, *Analysis I & II*, 3rd ed., Springer, 2016.
4. H. Royden & P. Fitzpatrick, *Real Analysis*, 4th ed., Pearson, 2010.
5. G. B. Folland, *Real Analysis*, 2nd ed., Wiley, 1999.
6. E. M. Stein & R. Shakarchi, *Real Analysis*, Princeton, 2005.
7. W. Rudin, *Functional Analysis*, 2nd ed., McGraw-Hill, 1991.
8. E. Kreyszig, *Introductory Functional Analysis with Applications*, Wiley, 1978.
9. P. Halmos, *Measure Theory*, Van Nostrand, 1950.
10. J. Yeh, *Real Analysis*, 3rd ed., World Scientific, 2014.
11. D. L. Cohn, *Measure Theory*, 2nd ed., Birkhäuser, 2013.
12. L. C. Evans, *Partial Differential Equations*, 2nd ed., AMS, 2010.
13. O. Kallenberg, *Foundations of Modern Probability*, 3rd ed., Springer, 2021.
14. K. Falconer, *Fractal Geometry*, 3rd ed., Wiley, 2014.
15. H. Herrlich, *Axiom of Choice*, Springer, 2006.

## Appendix D: Reading Guide

Chapters 1–3: language and foundations. 4–5: sequences and series. 6–10: the classical core. 11–16: spaces, uniform convergence, Banach–Hilbert. 17–24: measure, Lebesgue, $L^p$, convergence modes. 25–30: functional analysis and applications. **Undergraduate track:** 1–10, 11–12, 13–15. **Graduate track:** everything, plus the research problems in each chapter.
