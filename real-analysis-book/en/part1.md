---
title: "Real Analysis — التحليل الحقيقي"
author: "A Complete Reference for Undergraduate and Graduate Students"
lang: en
---

# Part I: Foundations and Classical Analysis

# Chapter 1: Sets, Relations, and Functions

## 1.1 Introduction and Objectives

Real Analysis studies limits, continuity, differentiation, integration, sequences, and series with full rigor. This chapter builds the language: sets, relations, functions — and delivers the first genuine theorem-content: **cardinality theory**, revealing that ℚ is "hole-ridden" while ℝ is complete and uncountable.

**Objectives.** Master set operations and De Morgan's laws; distinguish order from equivalence relations; characterize surjectivity, injectivity, and invertibility; prove the cardinality theorems (countability of ℚ, uncountability of ℝ, Cantor's theorem, Cantor–Schröder–Bernstein).

**Prerequisites.** Basic algebra; no prior analysis required.

## 1.2 Sets

> **Definition 1.1.** A **set** is a collection of well-defined objects. $A = B$ iff they have the same elements (Axiom of Extensionality). $A \subseteq B$ iff every element of $A$ is in $B$. The **power set** is $\mathcal{P}(A) = \{B : B \subseteq A\}$; if $|A| = n$ then $|\mathcal{P}(A)| = 2^n$.

**Operations:** union, intersection, difference $A \setminus B$, complement $A^c$, symmetric difference $A \triangle B$, Cartesian product $A \times B$; generalized to indexed families:
$$\bigcup_{\alpha \in I} A_\alpha = \{x : \exists\,\alpha,\ x \in A_\alpha\}, \qquad \bigcap_{\alpha \in I} A_\alpha = \{x : \forall\,\alpha,\ x \in A_\alpha\}.$$

**Theorem 1.2 (De Morgan).** $\left(\bigcup_\alpha A_\alpha\right)^c = \bigcap_\alpha A_\alpha^c$ and $\left(\bigcap_\alpha A_\alpha\right)^c = \bigcup_\alpha A_\alpha^c$.

*Proof.* If $x \notin \bigcup_\alpha A_\alpha$ then $x$ lies in no $A_\alpha$, hence in every $A_\alpha^c$; conversely if $x$ lies in every $A_\alpha^c$ it lies in no $A_\alpha$, hence not in the union. $\blacksquare$

**Theorem 1.3 (Distributivity).** $A \cap (B \cup C) = (A \cap B) \cup (A \cap C)$, by double inclusion.

## 1.3 Relations

> **Definition 1.4.** A relation on $A$ is a subset of $A \times A$. Properties: **reflexive** ($xRx$), **symmetric** ($xRy \Rightarrow yRx$), **transitive** ($xRy, yRz \Rightarrow xRz$), **antisymmetric** ($xRy, yRx \Rightarrow x = y$).

A **partial order** is reflexive + antisymmetric + transitive; a **total order** adds comparability of any two elements. An **equivalence relation** is reflexive + symmetric + transitive; its **equivalence classes** $[x] = \{y : y \sim x\}$ form a **partition**: $x \in [x]$; $[x] = [y] \iff x \sim y$; any two classes are equal or disjoint. Key example: congruence mod 5 on ℤ gives five classes with $[2] = [7]$ — representatives don't matter; this "well-definedness" discipline is the construction technique used to build ℝ (Chapter 2).

## 1.4 Functions

> **Definition 1.5.** A function $f : A \to B$ assigns to each $x \in A$ exactly one $f(x) \in B$. **Surjective:** $f(A) = B$. **Injective:** $f(x_1) = f(x_2) \Rightarrow x_1 = x_2$. **Bijective:** both. **Composition:** $(g \circ f)(x) = g(f(x))$.

**Theorem 1.6.** Injectivity of $f, g$ implies injectivity of $g \circ f$; surjectivity of both implies surjectivity of the composite; conversely injectivity of $g\circ f$ forces only that of $f$, and surjectivity only that of $g$ (counterexamples in the exercises).

**Theorem 1.7 (Invertibility).** $f$ is invertible iff bijective, and the inverse is **unique**: if $g \circ f = \mathrm{id}$ and $f \circ h = \mathrm{id}$ then $g = g(f h) = (g f) h = h$ by associativity. Injective ⟺ admits a left inverse; surjective ⟺ admits a right inverse (the general form uses the Axiom of Choice).

## 1.5 Cardinality

> **Definition 1.8.** $A \sim B$ iff there is a bijection. $A$ is **countable** if finite or $\sim \mathbb{N}$; **uncountable** otherwise. $|A| \le |B|$ iff there is an injection $A \to B$.

**Milestone example:** $2\mathbb{N} \sim \mathbb{N}$ via $n \mapsto 2n$ — a proper subset equinumerous with the whole; this *characterizes* infinite sets (Dedekind).

**Theorem 1.9 (Foundational facts).** (1) Subsets of countable sets are countable (via well-ordering of ℕ and an inductive enumeration). (2) Images of countable sets are countable. (3) $\sim$ is an equivalence relation. (4) $\mathbb{N} \times \mathbb{N}$ is countable: $\pi(m,n) = 2^m(2n+1) - 1$ is injective by unique prime factorization and surjective by writing $k+1 = 2^m q$ with $q$ odd.

**Theorem 1.10.** A countable union of countable sets is countable: enumerate each $A_n$ by $f_n : \mathbb{N} \to A_n$ (with repetition if finite) and set $F(n,k) = f_n(k)$; the union is an image of the countable set $\mathbb{N}\times\mathbb{N}$.

**Theorem 1.11 (ℚ is countable).** $\mathbb{Z} = \{0\} \cup \mathbb{N} \cup (-\mathbb{N})$ is countable, and $\mathbb{Q} = \bigcup_{n\ge1}\{\frac{m}{n} : m \in \mathbb{Z}\}$, a countable union of countable sets. $\blacksquare$

**Theorem 1.12 (Cantor: ℝ is uncountable).** $[0,1]$ is uncountable.

*Proof (diagonal argument).* Suppose $[0,1] = \{x_1, x_2, \dots\}$ with unique decimal expansions not ending in all 9s: $x_i = 0.d_{i1}d_{i2}\dots$ Define $y = 0.e_1e_2\dots$ where $e_n = 1$ if $d_{nn} \ne 1$, else $e_n = 2$. Then $e_n \ne d_{nn}$ for all $n$, so $y \ne x_n$ for every $n$ — contradiction. $\blacksquare$

**Theorem 1.13 (Cantor).** There is no surjection $A \to \mathcal{P}(A)$: if $f$ were onto, $D = \{x : x \notin f(x)\} = f(d)$ forces $d \in D \iff d \notin D$. Hence $|A| < |\mathcal{P}(A)|$ always.

**Theorem 1.14 (Cantor–Schröder–Bernstein).** Injections $f : A \to B$ and $g : B \to A$ imply $A \sim B$.

*Proof.* Set $A_0 = A \setminus g(B)$, $A_{n+1} = g(f(A_n))$, $A_* = \bigcup_n A_n$, and
$$h(a) = \begin{cases} f(a) & a \in A_*,\\ g^{-1}(a) & a \notin A_*.\end{cases}$$
Well-defined since $a \notin A_0$ implies $a \in g(B)$. *Injective:* equal $h$-values inside $A_*$ give $a_1 = a_2$ by injectivity of $f$; outside, by that of $g$; mixed case forces $a_2 = g(f(a_1)) \in A_*$, contradiction. *Surjective:* given $b$, if $g(b) \notin A_*$ then $b = h(g(b))$; if $g(b) \in A_n$ then $n \ge 1$ (as $A_0 \cap g(B) = \varnothing$), so $b = f(a') = h(a')$ for some $a' \in A_{n-1}$. $\blacksquare$

**Application:** $|\mathbb{R}| = |\mathcal{P}(\mathbb{N})| = 2^{\aleph_0}$ via ternary expansions using digits $\{0,1\}$ (injective) and decimal expansions (injective the other way). Since $2^{\aleph_0} > \aleph_0$: **there is more than one infinity.**

## 1.6 Exercises

1. Compute set operations on explicit sets; prove $A \setminus (B \cap C) = (A\setminus B) \cup (A\setminus C)$ two ways.
2. Complete the second De Morgan law.
3. Prove divisibility on ℕ is a non-total partial order; congruence mod 5 is an equivalence.
4. Give examples: injective-not-surjective, surjective-not-injective, neither, bijective ≠ id; counterexamples to the reversed implications of Theorem 1.6.
5. Prove $|\mathcal{P}(A)| = 2^n$ by induction; prove $\mathbb{Z}\times\mathbb{Z}$ countable.
6. Prove the algebraic numbers are countable; deduce the transcendentals are uncountable (Cantor: existence without exhibiting one!).
7. Prove ℝ/ℚ is uncountable.
8. (Challenge) Prove $|\mathbb{R}^2| = |\mathbb{R}|$ by interleaving decimal digits, handling double representations.

## 1.7 Research Problems (Graduate)

- **Continuum Hypothesis** is independent of ZFC (Gödel 1940, Cohen 1963) — Jech, *Set Theory*.
- **Cardinal arithmetic** and Easton's theorem.
- **Axiom of Choice and weak forms** (AC_ω, Zorn) and their role in Hahn–Banach (Ch. 27) — Herrlich.
- **The Cantor set:** uncountable, nowhere dense, measure zero — the bridge to Chapter 18.
- **Nonstandard Analysis** (Robinson): hyperreals via equivalence classes of sequences.

## 1.8 Summary and Glossary

Sets are the language; equivalence relations yield partitions and drive constructions; bijectivity equals invertibility; the countable (ℚ) and the continuum (ℝ) differ in kind, not degree.

| Term | عربي |
|---|---|
| Subset / Power set | مجموعة جزئية / مجموعة القوى |
| Partial / Total order | ترتيب جزئي / كلي |
| Equivalence relation / class | علاقة تكافؤ / فئة |
| Surjectivity / Injectivity | شمولية / غمريّة |
| Countable / Uncountable | معدود / غير معدود |
| Diagonal argument / Pigeonhole | حجة القطر / حجرة الحمام |

---

# Chapter 2: The Real Number System

## 2.1 Ordered Fields

> **Definition 2.1.** A **field** $(F, +, \cdot)$ has associative-commutative operations with identity elements and inverses, linked by distributivity. An **ordered field** has a positive cone $P$ closed under $+$ and $\cdot$ with trichotomy; order via $x < y \iff y - x \in P$.

ℚ is an ordered field but **insufficient for analysis**: $x^2 = 2$ has no rational solution.

**Theorem 2.2 ($\sqrt{2} \notin \mathbb{Q}$).** *Proof.* Suppose $\sqrt{2} = \frac{m}{n}$ in lowest terms; then $m^2 = 2n^2$ makes $m$ even, say $m = 2k$; then $n^2 = 2k^2$ makes $n$ even — contradicting lowest terms. $\blacksquare$

## 2.2 Dedekind Cuts: Constructing ℝ

> **Definition 2.3 (Dedekind cut).** A set $\alpha \subset \mathbb{Q}$ such that $\alpha \neq \varnothing, \mathbb{Q}$; downward closed; no maximum.

Define ℝ as the set of cuts, ordered by inclusion, with $+$ and $\cdot$ defined case-wise. One proves $(\mathbb{R}, +, \cdot, <)$ is an ordered field containing a copy of ℚ and **complete**: every nonempty bounded-above set has a supremum — the bridge to Chapter 3. The alternative construction uses equivalence classes of Cauchy sequences in ℚ (Cantor); the two constructions are isomorphic (advanced exercise).

## 2.3 Basic Properties

**Theorem 2.4 (Archimedean property).** For every $x \in \mathbb{R}$ there is $n \in \mathbb{N}$ with $n > x$. *Proof.* If ℕ were bounded by $x$, completeness gives $s = \sup \mathbb{N}$; then $s - 1$ is not an upper bound, so some $n > s - 1$, i.e. $s < n + 1 \in \mathbb{N}$ — contradiction. $\blacksquare$

**Theorem 2.5 (Density of ℚ).** If $x < y$ in ℝ there is $q \in \mathbb{Q}$ with $x < q < y$. *Proof.* Choose $n$ with $n(y-x) > 1$; let $m$ be the least integer exceeding $nx$; then $x < \frac{m}{n} < y$. $\blacksquare$ Irrationals are likewise dense (add $\sqrt{2}/n$).

Also: triangle inequality $|x+y| \le |x|+|y|$ (by cases); decimal/ternary expansions and the double-representation phenomenon ($0.5 = 0.4999\dots$).

## 2.4 Exercises

1. Prove order-field rules: $x < y \Rightarrow -y < -x$; $0 < x < y \Rightarrow 0 < \frac{1}{y} < \frac{1}{x}$.
2. Prove $\sqrt{3} \notin \mathbb{Q}$ and generalize to primes.
3. Prove $||x| - |y|| \le |x - y|$.
4. Prove density of irrationals.
5. Prove the cuts are totally ordered with no gaps.
6. Prove any complete ordered field contains (is isomorphic to) ℝ.

---

# Chapter 3: Completeness, Suprema and Infima

## 3.1 Suprema and Infima

> **Definition 3.1.** $s$ is an **upper bound** of $E$ if $x \le s$ for all $x \in E$. The **supremum** $\sup E$ is the least upper bound; equivalently: $s$ is an upper bound and for every $\varepsilon > 0$ some $x \in E$ has $s - \varepsilon < x$ (else $s - \varepsilon$ would be smaller). **Infimum** dually.

**Key example:** $E = \{x \in \mathbb{Q} : x^2 < 2\}$ is bounded but has no supremum in ℚ; in ℝ, $\sup E = \sqrt{2}$. This is the **hole** completeness fills.

**Theorem 3.2 (Completeness Axiom).** Every nonempty bounded-above subset of ℝ has a supremum in ℝ.

*Proof (digit-by-digit bisection).* Take $E$ bounded above by $b$, with $a_1$ not an upper bound, $b_1$ an upper bound. At step $n$ test the midpoint $m = (a_n + b_n)/2$: if $m$ is an upper bound set $(a_{n+1}, b_{n+1}) = (a_n, m)$, else $(m, b_n)$. The nested intervals shrink to a common limit $s$; one verifies $s$ is an upper bound (each $b_n$ is) and the least one (each $a_n$ is not). $\blacksquare$

## 3.2 Equivalent Forms

**Theorem 3.3.** In an ordered field the following are equivalent: (1) least-upper-bound property; (2) monotone bounded sequences converge; (3) Bolzano–Weierstrass; (4) Cauchy completeness; (5) nested closed intervals; (6) Heine–Borel on closed bounded intervals. Proof chain: (1)⟹(2) (the limit is $\sup$); (2)⟹(3) (extract a monotone subsequence via peaks); (3)⟹(4); (4)⟹(5); (5)⟹(1); (6) equivalent too. This network powers every major theorem of Part I.

## 3.3 Exercises

1. Find sup/inf of $\{\frac{1}{n}\}$, $\{(-1)^n(1-\frac{1}{n})\}$, $(0,1)$, $\{x^2 : |x|<2\}$.
2. Prove uniqueness of $\sup E$.
3. Prove $\sup(A+B) = \sup A + \sup B$.
4. Prove (1)⟺(5) in detail.
5. Exhibit failures of each form of Theorem 3.3 inside ℚ.

---

# Chapter 4: Sequences and Convergence

## 4.1 Limits

> **Definition 4.1.** $x_n \to x$ iff for every $\varepsilon > 0$ there is $N$ with $n \ge N \Rightarrow |x_n - x| < \varepsilon$.

**Theorem 4.2 (Uniqueness).** *Proof.* If $x_n \to x, y$ with $x \ne y$, set $\varepsilon = |x-y|/2$; for large $n$, $|x - y| \le |x - x_n| + |x_n - y| < \varepsilon + \varepsilon = |x - y|$, contradiction. $\blacksquare$

**Theorem 4.3 (Algebra of limits).** Sums, products, quotients (nonzero denominator limit) behave as expected; the product proof uses $|x_ny_n - xy| \le |x_n||y_n-y| + |y||x_n-x|$ with boundedness of $(x_n)$.

**Theorem 4.4 (Squeeze).** $a_n \le b_n \le c_n$ eventually with $a_n, c_n \to L$ implies $b_n \to L$.

## 4.2 Monotone and Cauchy Sequences

**Theorem 4.5 (Monotone Convergence).** An increasing bounded sequence converges to $\sup\{x_n\}$. *Proof.* For $\varepsilon > 0$ pick $x_N > s - \varepsilon$; monotonicity gives $s - \varepsilon < x_n \le s$ for $n \ge N$. $\blacksquare$

> **Definition 4.6 (Cauchy).** $(x_n)$ is Cauchy if for every $\varepsilon > 0$ there is $N$ with $m, n \ge N \Rightarrow |x_m - x_n| < \varepsilon$.

**Theorem 4.7.** In ℝ: convergent ⟺ Cauchy. *Proof.* ($\Rightarrow$) triangle inequality. ($\Leftarrow$) Cauchy sequences are bounded; Bolzano–Weierstrass gives a convergent subsequence; then $|x_n - x| \le |x_n - x_{n_k}| + |x_{n_k} - x| \to 0$. $\blacksquare$

**Theorem 4.8 (Bolzano–Weierstrass).** Every bounded sequence has a convergent subsequence. *Proof.* Extract a monotone subsequence (peaks argument): infinitely many peaks give a decreasing subsequence; finitely many give an increasing one past the last peak; monotone + bounded converges. $\blacksquare$

## 4.3 limsup/liminf and Subsequences

$\limsup x_n = \lim_n \sup_{k \ge n} x_k$; $x_n$ converges iff $\limsup = \liminf$. A sequence converges iff all its subsequences do.

## 4.4 Worked Examples and Exercises

Examples: $(-1)^n(1+\frac{1}{n})$ diverges but has $\limsup = 1$, $\liminf = -1$; $\sqrt[n]{n} \to 1$; the recurrence $x_{n+1} = \sqrt{2 + x_n}$ analyzed via monotonicity.

Exercises: (1) ε-N proofs for $\frac{1}{n}$, $(2n+1)/(3n+2)$. (2) Decreasing bounded-below sequences converge to the inf. (3) Cauchy sequences are bounded. (4) Compute limsup/liminf for mixed sequences. (5) Show $\cos(n\pi/3)$ diverges, finding convergent subsequences. (6) (Advanced) Numerical invariants of recurrences.

---

# Chapter 5: Infinite Series

## 5.1 The Concept

> **Definition 5.1.** $\sum a_n$ converges to $S$ iff the partial sums $S_N = \sum_{n\le N} a_n$ converge. **Necessary condition:** $a_n \to 0$ — not sufficient: $\sum \frac{1}{n}$ diverges (Euler's blocking: sums over $2^k$-blocks each $\ge \frac{1}{2}$).

**Geometric series:** $\sum_{n\ge0} ar^n = \frac{a}{1-r}$ for $|r| < 1$ via $S_N - rS_N$.

## 5.2 Convergence Tests

**Theorem 5.2 (Comparison).** $0 \le a_n \le c_n$ eventually: convergence of $\sum c_n$ forces that of $\sum a_n$.

**Theorem 5.3 (Limit Comparison).** $a_n, b_n > 0$ with $\frac{a_n}{b_n} \to L \in (0,\infty)$: same behavior.

**Theorem 5.4 (Ratio/Root — d'Alembert, Cauchy).** With $L = \lim |a_{n+1}/a_n|$ (or $\limsup \sqrt[n]{|a_n|}$): converge if $L < 1$, diverge if $L > 1$, inconclusive if $L = 1$ (the $p$-series $\sum \frac{1}{n^p}$ converges iff $p > 1$).

**Theorem 5.5 (Leibniz, alternating).** $a_n \downarrow 0$ implies $\sum (-1)^{n+1}a_n$ converges, with remainder $\le a_{N+1}$. *Proof.* Even and odd partial sums are monotone and interlaced; their gap $a_{2k+1} \to 0$. $\blacksquare$

## 5.3 Absolute vs Conditional Convergence

**Theorem 5.6.** Absolute convergence implies convergence ($0 \le a_n + |a_n| \le 2|a_n|$, comparison).

**Theorem 5.7 (Riemann rearrangement).** If $\sum a_n$ converges conditionally, then for every $L \in \mathbb{R} \cup \{\pm\infty\}$ some rearrangement converges to $L$. *Idea:* positive and negative parts each diverge (else absolute); overshoot $L$ with positives, dip under with negatives; gaps shrink since $a_n \to 0$. Absolutely convergent series are rearrangement-invariant.

## 5.4 Exercises

1. Classify $\sum \frac{n}{n^2+1}$, $\sum \frac{(-1)^n}{\sqrt n}$, $\sum \frac{n!}{n^n}$, $\sum \frac{1}{n\ln n}$.
2. Prove the integral test for decreasing nonnegative functions.
3. Prove $\sum \frac{1}{n^p}$ converges iff $p > 1$.
4. Prove $\sum \sin \frac{n}{n^2}$ converges absolutely and $\sum \sin \frac{n}{n}$ conditionally (Abel summation).
5. (Advanced) Cauchy condensation: $\sum a_n$ and $\sum 2^k a_{2^k}$ share behavior for decreasing $a_n \ge 0$.

---

# Chapter 6: Limits and Continuity

## 6.1 Limits of Functions

> **Definition 6.1 (ε-δ).** $\lim_{x\to a} f(x) = L$ iff for every $\varepsilon > 0$ there is $\delta > 0$ with $0 < |x-a| < \delta \Rightarrow |f(x) - L| < \varepsilon$. (The point $x = a$ is deliberately excluded.)

**Theorem 6.2 (Sequential criterion).** $\lim_{x\to a} f(x) = L$ iff $f(x_n) \to L$ for every sequence $x_n \to a$, $x_n \ne a$. *Proof.* ($\Rightarrow$) compose the δ and N choices. ($\Leftarrow$) by contraposition: failure for some $\varepsilon_0$ yields $x_n$ with $|x_n - a| < \frac{1}{n}$ but $|f(x_n) - L| \ge \varepsilon_0$. $\blacksquare$

## 6.2 Continuity

> **Definition 6.3.** $f$ is **continuous at $a$** iff $\lim_{x\to a} f(x) = f(a)$; continuous on $E$ if continuous at every point.

**Theorem 6.4.** Composites of continuous functions are continuous; sums, products, quotients (nonzero denominators) are continuous.

**Examples:** polynomials, rationals, $\sin, \cos$ ($|\sin x - \sin a| \le |x - a|$), $\sqrt{x}$ on $[0,\infty)$.

**Counterexamples:** the Dirichlet function $1_\mathbb{Q}$ is nowhere continuous (rational and irrational sequences); **Thomae's function** ($x$ on rationals, $0$ on irrationals) is continuous exactly at the irrationals — continuity at a point need not extend to a neighborhood.

## 6.3 Intermediate Value Theorem

**Theorem 6.5 (IVT).** $f$ continuous on $[a,b]$, $u$ between $f(a)$ and $f(b)$ ⟹ $f(c) = u$ for some $c$.

*Proof.* Assume $f(a) < u < f(b)$; let $S = \{x : f(x) < u\}$, $c = \sup S$ (completeness). Sequences from $S$ approaching $c$ give $f(c) \le u$; sequences from outside give $f(c) \ge u$. $\blacksquare$ Continuity is essential: a jump function skips values.

## 6.4 Exercises

1. ε-δ proofs: $\lim_{x\to2}(3x-5) = 1$; $\lim_{x\to3}x^2 = 9$; $\lim_{x\to0}\frac{\sin x}{x} = 1$.
2. Prove continuity of $\sqrt{x}$ and $|x|$.
3. Show $x^3 - x - 1 = 0$ has a root in $(1,2)$ via IVT.
4. Analyze continuity of $x\sin(\frac{1}{x})$ (extendable) vs $\sin(\frac{1}{x})$ (not).
5. Prove the continuous image of an interval is an interval.

---

# Chapter 7: Uniform Continuity and Compactness

## 7.1 Uniform Continuity

> **Definition 7.1.** $f : E \to \mathbb{R}$ is **uniformly continuous** iff for every $\varepsilon > 0$ there is one δ working for **all** pairs $x, y \in E$ with $|x-y| < \delta$.

Pointwise continuity lets δ depend on the point; uniformity forbids it. Counterexample: $\frac{1}{x}$ on $(0,1)$ (pairs $\frac{1}{n}, 1/(n+1)$); also $x^2$ on ℝ (though uniformly continuous on each bounded interval).

**Theorem 7.2 (Sequential criterion).** $f$ uniformly continuous iff $x_n - y_n \to 0$ implies $f(x_n) - f(y_n) \to 0$.

## 7.2 Compactness on ℝ

> **Definition 7.3.** $E$ is **compact** iff every open cover admits a finite subcover.

**Theorem 7.4 (Heine–Borel).** $E \subseteq \mathbb{R}$ compact ⟺ closed and bounded. *Proof idea.* ($\Leftarrow$) bisection: a closed interval with no finite subcover yields nested intervals of length $(b-a)/2^n$ without one; the common point lies in some cover element whose neighborhood swallows a small interval — contradiction. ($\Rightarrow$) boundedness via centered intervals; closedness via a boundary point outside. $\blacksquare$

**Theorem 7.5 (Weierstrass extreme value).** A continuous function on a nonempty compact set attains max and min. *Proof idea.* $M = \sup f(E)$; take $f(x_n) \to M$; a subsequence $x_{n_k} \to x \in E$ (closedness); continuity gives $f(x) = M$. $\blacksquare$

**Theorem 7.6.** Continuous on compact ⟹ uniformly continuous. *Proof idea.* Otherwise pick $x_n, y_n$ with $|x_n - y_n| < \frac{1}{n}$ but $|f(x_n) - f(y_n)| \ge \varepsilon_0$; a subsequence $x_{n_k} \to x$ forces $y_{n_k} \to x$, and continuity at $x$ gives $f(x_{n_k}) - f(y_{n_k}) \to 0$ — contradiction. $\blacksquare$

**Looking ahead:** "compact = closed + bounded" **fails** in infinite dimensions (the unit ball of $\ell^2$), the transition point toward functional analysis (Chapter 12).

## 7.3 Exercises

1. Prove $x^2$ is uniformly continuous on $[-M, M]$ but not on ℝ.
2. Lipschitz ⟹ uniformly continuous.
3. $\sin(\frac{1}{x})$ on $(0,1]$ is not uniformly continuous.
4. Prove Theorem 7.2.
5. A continuous function tending to 0 at $\pm\infty$ is uniformly continuous.

---

# Chapter 8: Differentiation

## 8.1 Definition and Rules

> **Definition 8.1.** $f'(a) = \lim_{h\to0}\frac{f(a+h)-f(a)}{h}$ when it exists.

**Theorem 8.2.** Differentiability implies continuity: $f(a+h) - f(a) = \frac{f(a+h)-f(a)}{h}\cdot h \to f'(a)\cdot 0$. Converse fails: $|x|$ at $0$; and $x^2\sin(\frac{1}{x})$ is differentiable everywhere with discontinuous derivative at 0.

Rules: sum, product (Leibniz), quotient, chain $(g\circ f)'(a) = g'(f(a))f'(a)$ — the chain proof handles the case $f(x) = f(a)$ via the auxiliary continuous function $\varphi(y)$ equal to the difference quotient off $f(a)$ and $g'(f(a))$ at it.

## 8.2 Mean Value Theorems

**Theorem 8.3 (Rolle).** $f(a) = f(b)$, continuous on $[a,b]$, differentiable on $(a,b)$ ⟹ some $f'(c) = 0$. *Proof.* Extremes attained (Theorem 7.5); if not constant, an interior extremum has zero derivative (one-sided inequalities). $\blacksquare$

**Theorem 8.4 (MVT).** Without $f(a) = f(b)$: $f'(c) = \frac{f(b)-f(a)}{b-a}$ for some $c$. *Proof.* Rolle on $f(x) - [f(a) + \frac{f(b)-f(a)}{b-a}(x-a)]$. $\blacksquare$ Generalization (Cauchy): $\frac{f(b)-f(a)}{g(b)-g(a)} = \frac{f'(c)}{g'(c)}$ — the engine of l'Hôpital.

**Consequences:** monotonicity ($f' > 0$ ⟹ strictly increasing); constants ($f' = 0$ ⟹ constant — proving identities like $\sin^2 + \cos^2 = 1$); inequalities ($\sin x \le x$, Bernoulli, $e^x \ge 1+x$).

## 8.3 l'Hôpital and Taylor

**l'Hôpital** (0/0, ∞/∞): if $\lim f'/g' = L$ then $\lim \frac{f}{g} = L$ — via Cauchy's MVT on small intervals.

**Theorem 8.5 (Taylor with remainder).** If $f$ is $(n+1)$-times differentiable,
$$f(x) = \sum_{k=0}^n \frac{f^{(k)}(a)}{k!}(x-a)^k + \frac{f^{(n+1)}(c)}{(n+1)!}(x-a)^{n+1}$$
for some $c$ between $a$ and $x$ (Lagrange form; induction + generalized Rolle).

## 8.4 Exercises

1. Prove the product and chain rules in full.
2. Verify $x^2\sin(\frac{1}{x})$ (with $f(0)=0$) is differentiable at 0 with discontinuous derivative there.
3. Prove $(1+x)^n \ge 1 + nx$ and $e^x \ge 1 + x$ by differentiation.
4. Prove $|\sin a - \sin b| \le |a - b|$ via MVT.
5. Prove Darboux's theorem: derivatives have the intermediate value property despite possible discontinuity.
6. Compute $\lim_{x\to0}\frac{x - \sin x}{x^3} = \frac{1}{6}$ three ways.

---

# Chapter 9: Riemann Integration

## 9.1 Darboux Sums

> **Definition 9.1.** For a partition $P: a = t_0 < \cdots < t_n = b$ and bounded $f$:
> $$U(f,P) = \sum M_i \Delta t_i, \qquad L(f,P) = \sum m_i \Delta t_i.$$
> The upper/lower integrals are $\inf_P U$, $\sup_P L$; $f$ is **Riemann integrable** when they agree.

**Theorem 9.2 (Riemann criterion).** $f$ integrable ⟺ for every $\varepsilon > 0$ some partition has $U(f,P) - L(f,P) < \varepsilon$.

*Proof.* ($\Leftarrow$) both integrals are squeezed between common $L, U$. ($\Rightarrow$) take partitions realizing each integral within ε/2 and merge them. $\blacksquare$

**Theorem 9.3 (Integrable classes).** (1) Continuous on $[a,b]$: integrable (uniform continuity gives $U - L \le \varepsilon(b-a)$). (2) Monotone: integrable. (3) Bounded with countably many discontinuities: integrable. (4) **Counterexample:** Dirichlet's $1_\mathbb{Q}$ is not Riemann integrable (every subinterval sees $M_i = 1$, $m_i = 0$) — yet its Lebesgue integral is 1 (Chapter 20).

## 9.2 Properties

Linearity, additivity over intervals, monotonicity, $|\int f| \le \int|f|$, and the mean value theorem for integrals ($\int_a^b f = f(c)(b-a)$ for continuous $f$).

## 9.3 Fundamental Theorems

**Theorem 9.4 (FTC I).** If $f$ continuous on $[a,b]$, then $F(x) = \int_a^x f$ satisfies $F' = f$. *Proof.* $\frac{F(x+h)-F(x)}{h} - f(x) = \frac1h\int_x^{x+h}(f(t)-f(x))dt$, bounded by the uniform continuity of $f$ at $x$. $\blacksquare$

**Theorem 9.5 (FTC II).** If $F' = f$ and $f$ Riemann integrable, then $\int_a^b f = F(b) - F(a)$ (partition + MVT on each subinterval).

Consequences: integration by parts, limits under the integral.

## 9.4 Exercises

1. Compute $\int_0^1 x^2 dx$ from the definition.
2. Prove Thomae's function is integrable with integral 0, contrasting Dirichlet (nature of the discontinuity set).
3. Prove linearity and additivity from the criterion.
4. Changing finitely many values does not affect integrability or the integral.
5. (Advanced) A derivative can never have a single jump discontinuity (Darboux/Volterra).

---

# Chapter 10: Improper Integrals

## 10.1 Two Types

> **Definition 10.1.** (1) Infinite interval: $\int_a^\infty f = \lim_{R\to\infty}\int_a^R f$. (2) Singularity: $\int_a^b f = \lim_{t\to b^-}\int_a^t f$ when $f$ unbounded near $b$.

**Standard p-tests:** $\int_1^\infty \frac{dx}{x^p}$ converges iff $p > 1$; $\int_0^1 \frac{dx}{x^p}$ converges iff $p < 1$; $\int_1^\infty \frac{dx}{x} = \infty$.

## 10.2 Tests

**Theorem 10.2 (Comparison).** For nonnegative functions: dominance decides convergence both ways.

**Theorem 10.3 (Absolute convergence).** $\int|f| < \infty$ implies $\int f$ converges; converse fails ($\int_1^\infty \frac{\sin x}{x}dx = \pi/2$, conditionally — Abel summation).

**Abel summation for integrals:** if $\varphi$ decreases to 0 with integrable derivative and $F' = f$ with $\int|F| \le M$, then $\int f\varphi$ converges — the engine of conditional convergence.

## 10.3 Applications

- **Gamma function:** $\Gamma(s) = \int_0^\infty t^{s-1}e^{-t}dt$ converges for $s > 0$ (near 0 by $s-1 > -1$; at ∞ by exponential decay).
- Integrable operators (Chapter 29) require convergence.
- The integral test links this chapter to series (Theorem 5.3).

## 10.4 Exercises

1. Classify $\int_1^\infty \frac{dx}{x\sqrt{1+x^2}}$, $\int_0^1 \frac{dx}{\sqrt x (1+x)}$, $\int_2^\infty \frac{dx}{\ln x}$ (diverges — compare carefully).
2. Prove $\int_0^\infty e^{-x^2}dx$ converges (error function, no elementary form).
3. Prove the limit-comparison test for integrals.
4. Prove $\int_1^\infty \frac{\sin x}{x^p}dx$ converges absolutely iff $p > 1$, conditionally iff $p > 0$.
5. (Advanced) Conditional convergence and "rearrangement" via substitutions.
