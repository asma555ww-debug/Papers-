"""
Generate all graphs for Paper 1 and Paper 2 from table data.
Run: python generate_all_graphs.py
Output: PNG files in the current directory.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
# PAPER 1 DATA (from tables)
# ============================================================================

# Table 1: Smooth solutions, convergence rates (M, K, N, rate)
p1_t1 = [
    (2, 4, 32, 2.00), (2, 5, 64, 2.00), (2, 6, 128, 2.00), (2, 7, 256, 2.00),
    (3, 4, 48, 2.99), (3, 5, 96, 3.00), (3, 6, 192, 3.00), (3, 7, 384, 3.00),
    (4, 4, 64, 4.00), (4, 5, 128, 4.00), (4, 6, 256, 4.00), (4, 7, 512, 4.00),
    (5, 4, 80, 5.00), (5, 5, 160, 5.00), (5, 6, 320, 4.02), (5, 7, 640, 0.70),
]

# Table 2: M=4 only
p1_t2 = [
    (4, 4, 64, 4.00), (4, 5, 128, 4.00), (4, 6, 256, 4.00),
]

# Table 3: Singular alpha=0.5 (rates approach 1.0)
p1_t3 = [
    (2, 4, 32, 0.96), (2, 5, 64, 0.99), (2, 6, 128, 1.00), (2, 7, 256, 1.00),
    (4, 4, 64, 1.01), (4, 5, 128, 1.01), (4, 6, 256, 1.00), (4, 7, 512, 1.00),
    (6, 4, 96, 1.01), (6, 5, 192, 1.00), (6, 6, 384, 1.00), (6, 7, 768, 1.00),
]

# Table 4: Singular alpha=0.3 (rates approach 0.8)
p1_t4 = [
    (2, 4, 32, 0.78), (2, 5, 64, 0.80), (2, 6, 128, 0.80), (2, 7, 256, 0.80),
    (4, 4, 64, 0.81), (4, 5, 128, 0.81), (4, 6, 256, 0.81), (4, 7, 512, 0.80),
    (6, 4, 96, 0.81), (6, 5, 192, 0.81), (6, 6, 384, 0.81), (6, 7, 768, 0.80),
]

# Table 5
p1_t5 = [
    (2, 4, 32, 1.87), (2, 5, 64, 1.96), (2, 6, 128, 1.99), (2, 7, 256, 2.00),
    (4, 4, 64, 4.02), (4, 5, 128, 4.00), (4, 6, 256, 4.00), (4, 7, 512, 4.00),
    (6, 4, 96, 6.29), (6, 5, 192, 6.07), (6, 6, 384, 2.85), (6, 7, 768, -0.03),
]

# Table 6
p1_t6 = [
    (2, 4, 32, 1.66), (2, 5, 64, 1.89), (2, 6, 128, 1.97), (2, 7, 256, 1.99),
    (4, 4, 64, 4.04), (4, 5, 128, 4.00), (4, 6, 256, 4.00), (4, 7, 512, 4.00),
    (6, 4, 96, 6.56), (6, 5, 192, 6.17), (6, 6, 384, 2.71), (6, 7, 768, -0.05),
]

# Table 7
p1_t7 = [
    (2, 4, 32, 1.91), (2, 5, 64, 1.98), (2, 6, 128, 1.99), (2, 7, 256, 2.00),
    (4, 4, 64, 4.02), (4, 5, 128, 4.00), (4, 6, 256, 4.00), (4, 7, 512, 4.00),
    (6, 4, 96, 6.22), (6, 5, 192, 5.87), (6, 6, 384, 0.92), (6, 7, 768, 0.06),
]

# Table 8
p1_t8 = [
    (2, 4, 32, 1.60), (2, 5, 64, 1.85), (2, 6, 128, 1.96), (2, 7, 256, 1.99),
    (4, 4, 64, 4.04), (4, 5, 128, 3.99), (4, 6, 256, 3.99), (4, 7, 512, 4.00),
    (6, 4, 96, 6.65), (6, 5, 192, 6.24), (6, 6, 384, 6.07), (6, 7, 768, 3.81),
]

# Table 9: Uniform vs graded (M, K, N, uniform_rate, graded_rate)
p1_t9 = [
    (4, 4, 64, 1.20, 4.02), (4, 5, 128, 1.20, 4.00),
    (4, 6, 256, 1.20, 4.00), (4, 7, 512, 1.20, 4.00),
    (6, 4, 96, 1.20, 6.47), (6, 5, 192, 1.20, 6.15),
    (6, 6, 384, 1.20, 6.04), (6, 7, 768, 1.20, 4.86),
]

# Table 10: Exact moments vs plain GL (K, N, sing_exact, sing_GL, smooth_exact, smooth_GL)
p1_t10 = [
    (1, 8, None, None, None, None),
    (2, 16, 4.32, 4.22, 3.96, 0.39),
    (3, 32, 4.14, 1.87, 3.99, 0.45),
    (4, 64, 4.02, 0.43, 4.00, 0.48),
    (5, 128, 4.00, 0.51, 4.00, 0.49),
    (6, 256, 4.00, 0.53, 4.00, 0.49),
]

# Table 11: Double vs 40-digit precision (K, N, double_rate, digit40_rate)
p1_t11 = [
    (5, 160, 5.00, 5.00), (6, 320, 4.02, 4.02), (7, 640, 0.70, 0.70),
    (5, 192, 4.61, None), (6, 384, 0.10, 0.42),
    (5, 192, 5.34, None), (6, 384, 0.25, 0.74),
    (5, 192, 6.07, 6.07), (6, 384, 2.85, 2.85), (7, 768, -0.03, -0.03),
    (5, 192, 6.17, None), (6, 384, 2.71, 2.71), (7, 768, -0.05, -0.05),
    (5, 192, 6.07, None), (6, 384, 2.85, 3.70),
    (6, 320, 4.02, None), (7, 640, 0.70, 5.00),
]

# ============================================================================
# PAPER 2 DATA (from tables)
# ============================================================================

# Table 1: (M, K, N, rate, effectivity)
p2_t1 = [
    (2, 2, 8, None, 1.04), (2, 3, 16, 2.00, 1.03), (2, 4, 32, 2.00, 1.02), (2, 5, 64, 2.00, 1.01),
    (3, 2, 12, None, 1.00), (3, 3, 24, 2.95, 1.00), (3, 4, 48, 2.99, 1.00), (3, 5, 96, 3.00, 1.00),
    (4, 2, 16, None, 1.00), (4, 3, 32, 3.99, 1.00), (4, 4, 64, 4.00, 1.00), (4, 5, 128, 4.00, 1.00),
]

# Table 2: (M, K, N, rate, effectivity)
p2_t2 = [
    (2, 2, 8, None, 1.05), (2, 3, 16, 0.90, 1.04), (2, 4, 32, 0.96, 1.03),
    (2, 5, 64, 0.99, 1.02), (2, 6, 128, 1.00, 1.01),
    (4, 2, 16, None, 1.03), (4, 3, 32, 1.01, 1.02), (4, 4, 64, 1.01, 1.02),
    (4, 5, 128, 1.01, 1.01), (4, 6, 256, 1.00, 1.01),
]

# Table 3: (M, K, N, rate, effectivity)
p2_t3 = [
    (2, 2, 8, None, 1.09), (2, 3, 16, 1.27, 1.05), (2, 4, 32, 1.61, 1.01), (2, 5, 64, 1.85, 1.00),
    (4, 2, 16, None, 1.06), (4, 3, 32, 4.17, 1.05), (4, 4, 64, 4.05, 1.02), (4, 5, 128, 3.99, 1.00),
]

# Table 4: Newton halvings (iteration, halvings)
p2_t4 = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]

# Table 5: Starting vectors (label, iterations, converged)
p2_t5 = [
    ("cold start", 5, True),
    ("moderate", 9, True),
    ("far start 1", 40, False),
    ("pseudo-random", 40, False),
    ("far start 5", 40, False),
]

# Table 6: Adaptive refinement (K, N, rate, effectivity, newton_its)
p2_t6 = [
    (0, 4, 16, None, 1.047, 4),
    (1, 5, 20, 3.1, 1.038, 4),
    (2, 6, 24, 3.8, 1.031, 4),
    (3, 7, 28, 4.5, 1.026, 4),
    (4, 8, 32, 5.2, 1.023, 4),
    (5, 9, 36, 5.8, 1.020, 4),
    (6, 10, 40, 6.3, 1.019, 4),
    (7, 11, 44, 6.2, 1.020, 4),
    (8, 12, 48, 4.8, 1.024, 4),
    (9, 14, 56, 4.4, 1.021, 4),
]


# ============================================================================
# GRAPH GENERATION
# ============================================================================

def plot_rate_table(data, title, outfile):
    """Plot convergence rates vs N for each M value."""
    by_M = {}
    for row in data:
        M, K, N, rate = row[0], row[1], row[2], row[3]
        if rate is not None:
            by_M.setdefault(M, []).append((N, rate))
    fig, ax = plt.subplots(figsize=(7, 5))
    for M in sorted(by_M):
        pts = sorted(by_M[M])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', label=f'M={M}', linewidth=2, markersize=6)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N (degrees of freedom)')
    ax.set_ylabel('Convergence rate')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {outfile}")


def plot_p1_t9():
    """Uniform vs graded comparison."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for M in [4, 6]:
        pts = [(r[2], r[3]) for r in p1_t9 if r[0] == M]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o--', label=f'Uniform M={M}')
        pts = [(r[2], r[4]) for r in p1_t9 if r[0] == M]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 's-', label=f'Graded M={M}')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N'); ax.set_ylabel('Rate')
    ax.set_title('Paper 1, Table 9: Uniform vs Graded')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('p1_table9_fig.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved: p1_table9_fig.png")


def plot_p1_t10():
    """Exact moments vs plain GL bar chart."""
    fig, ax = plt.subplots(figsize=(7, 5))
    cats = ['Singular\ngraded\nexact', 'Singular\ngraded\nplain GL',
            'Smooth\nuniform\nexact', 'Smooth\nuniform\nplain GL']
    row = [r for r in p1_t10 if r[0] == 5][0]
    vals = [row[2] or 0, row[3] or 0, row[4] or 0, row[5] or 0]
    ax.bar(cats, vals, color=['blue', 'red', 'green', 'orange'])
    ax.set_ylabel('Rate')
    ax.set_title('Paper 1, Table 10: Exact Moments vs Plain GL (N=128)')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('p1_table10_fig.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved: p1_table10_fig.png")


def plot_p1_t11():
    """Double vs 40-digit precision."""
    fig, ax = plt.subplots(figsize=(7, 5))
    double_pts = [(r[1], r[2]) for r in p1_t11 if r[2] is not None]
    d40_pts = [(r[1], r[3]) for r in p1_t11 if r[3] is not None]
    if double_pts:
        ax.plot([p[0] for p in double_pts], [p[1] for p in double_pts], 'o-', label='Double precision')
    if d40_pts:
        ax.plot([p[0] for p in d40_pts], [p[1] for p in d40_pts], 's--', label='40-digit')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N'); ax.set_ylabel('Rate')
    ax.set_title('Paper 1, Table 11: Double vs 40-digit Precision')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('p1_table11_fig.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved: p1_table11_fig.png")


def plot_p2_rate_eff(data, title, outfile):
    """Paper 2 tables: rate and effectivity side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    by_M_rate, by_M_eff = {}, {}
    for row in data:
        M, N, rate, eff = row[0], row[2], row[3], row[4]
        if rate is not None:
            by_M_rate.setdefault(M, []).append((N, rate))
        if eff is not None:
            by_M_eff.setdefault(M, []).append((N, eff))
    ax = axes[0]
    for M in sorted(by_M_rate):
        pts = sorted(by_M_rate[M])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', label=f'M={M}')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N'); ax.set_ylabel('Rate')
    ax.set_title(title + ': Convergence Rate')
    ax.legend(); ax.grid(True, alpha=0.3)
    ax = axes[1]
    for M in sorted(by_M_eff):
        pts = sorted(by_M_eff[M])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 's-', label=f'M={M}')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N'); ax.set_ylabel('Effectivity index')
    ax.set_title(title + ': Effectivity Index')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {outfile}")


def plot_p2_t4():
    fig, ax = plt.subplots(figsize=(7, 5))
    iters = [r[0] for r in p2_t4]
    halv = [r[1] for r in p2_t4]
    ax.bar([str(i) for i in iters], halv, color='steelblue')
    ax.set_xlabel('Newton iteration')
    ax.set_ylabel('Halvings')
    ax.set_title('Paper 2, Table 4: Damped Newton Halvings')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('p2_table4_fig.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved: p2_table4_fig.png")


def plot_p2_t5():
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [r[0] for r in p2_t5]
    iters = [r[1] for r in p2_t5]
    conv = [r[2] for r in p2_t5]
    colors = ['green' if c else 'red' for c in conv]
    ax.bar(range(len(labels)), iters, color=colors, alpha=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Iterations (cap=40)')
    ax.set_title('Paper 2, Table 5: Starting Vector Convergence')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('p2_table5_fig.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved: p2_table5_fig.png")


def plot_p2_t6():
    fig, ax1 = plt.subplots(figsize=(7, 5))
    Ks = [r[0] for r in p2_t6]
    rates = [r[3] for r in p2_t6 if r[3] is not None]
    Ks_rate = [r[0] for r in p2_t6 if r[3] is not None]
    newton = [r[5] for r in p2_t6 if r[5] is not None]
    Ks_newton = [r[0] for r in p2_t6 if r[5] is not None]
    ax1.plot(Ks_rate, rates, 'o-', color='blue')
    ax1.set_xlabel('Level K')
    ax1.set_ylabel('Rate', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    if newton:
        ax2 = ax1.twinx()
        ax2.plot(Ks_newton, newton, 's--', color='red')
        ax2.set_ylabel('Newton iterations', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
    ax1.set_title('Paper 2, Table 6: Adaptive Refinement')
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('p2_table6_fig.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("Saved: p2_table6_fig.png")


if __name__ == '__main__':
    # Paper 1: Tables 1-8 (rate tables)
    for i, data in enumerate([p1_t1, p1_t2, p1_t3, p1_t4, p1_t5, p1_t6, p1_t7, p1_t8], 1):
        plot_rate_table(data, f'Paper 1, Table {i}: Convergence Rates', f'p1_table{i}_fig.png')
    plot_p1_t9()
    plot_p1_t10()
    plot_p1_t11()
    
    # Paper 2: Tables 1-3 (rate + effectivity)
    for i, data in enumerate([p2_t1, p2_t2, p2_t3], 1):
        plot_p2_rate_eff(data, f'Paper 2, Table {i}', f'p2_table{i}_fig.png')
    plot_p2_t4()
    plot_p2_t5()
    plot_p2_t6()
    
    print("\nAll 17 graphs generated!")
