"""Adaptive multilevel (quadtree, continuous piecewise-bilinear) solver for the
2D time-fractional subdiffusion equation

    D_t^alpha u - Lap u = f   in (0,1)^2,  u = 0 on boundary,  u(.,0) = u0,

with the L1 scheme on graded time meshes and a residual-type a posteriori
estimator (Verfuerth-type: volume + normal-flux jump terms).
"""
import math
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

SIDES = {'E': (1, 0), 'W': (-1, 0), 'N': (0, 1), 'S': (0, -1)}
KLOC = (1.0 / 6.0) * np.array([[4, -1, -2, -1], [-1, 4, -1, -2],
                               [-2, -1, 4, -1], [-1, -2, -1, 4]], float)
MLOC = (1.0 / 36.0) * np.array([[4, 2, 1, 2], [2, 4, 2, 1],
                                [1, 2, 4, 2], [2, 1, 2, 4]], float)
CORN = [(0, 0), (1, 0), (1, 1), (0, 1)]  # SW, SE, NE, NW


class QuadMesh:
    def __init__(self, lmin=2):
        self.cells = {}
        n = 1 << lmin
        for i in range(n):
            for j in range(n):
                self.cells[(lmin, i, j)] = True
        self._closure()

    def _maxlevel(self):
        return max(k[0] for k in self.cells)

    def cell_at(self, x, y):
        L = self._maxlevel()
        h = 2.0 ** (-L)
        n = 1 << L
        i = min(max(int(x / h), 0), n - 1)
        j = min(max(int(y / h), 0), n - 1)
        for l in range(L, -1, -1):
            key = (l, i >> (L - l), j >> (L - l))
            if key in self.cells:
                return key
        return None

    def refine(self, keys):
        ch = []
        for (l, i, j) in keys:
            if (l, i, j) in self.cells:
                del self.cells[(l, i, j)]
                ch += [(l + 1, 2 * i, 2 * j), (l + 1, 2 * i + 1, 2 * j),
                       (l + 1, 2 * i, 2 * j + 1), (l + 1, 2 * i + 1, 2 * j + 1)]
        for k in ch:
            self.cells[k] = True

    def _side_opp(self, l, i, j, side):
        """Opposing cells across a side (excluding boundary sides).
        Returns list of (m, ii, jj). Empty list => 2:1 violation on that side."""
        di, dj = SIDES[side]
        if (l, i + di, j + dj) in self.cells:
            return [(l, i + di, j + dj)]
        if side == 'E':
            base = (2 * (i + 1), 2 * j); vert = True
        elif side == 'W':
            base = (2 * (i - 1) + 1, 2 * j); vert = True
        elif side == 'N':
            base = (2 * i, 2 * (j + 1)); vert = False
        else:
            base = (2 * i, 2 * (j - 1) + 1); vert = False
        if vert:
            cands = [(l + 1, base[0], base[1]), (l + 1, base[0], base[1] + 1)]
        else:
            cands = [(l + 1, base[0], base[1]), (l + 1, base[0] + 1, base[1])]
        ex = [c for c in cands if c in self.cells]
        if ex:
            return ex
        h = 2.0 ** (-l)
        x0, y0 = i * h, j * h
        eps = 1e-13
        if side == 'E':
            p = (x0 + h + eps, y0 + h / 2)
        elif side == 'W':
            p = (x0 - eps, y0 + h / 2)
        elif side == 'N':
            p = (x0 + h / 2, y0 + h + eps)
        else:
            p = (x0 + h / 2, y0 - eps)
        c = self.cell_at(*p)
        if c is not None and c[0] <= l - 1:
            return [c]
        return []

    def _coarser_out(self, l, i, j, side):
        h = 2.0 ** (-l)
        x0, y0 = i * h, j * h
        d = h * 0.01
        if side == 'E':
            p = (x0 + h + d, y0 + h / 2)
        elif side == 'W':
            p = (x0 - d, y0 + h / 2)
        elif side == 'N':
            p = (x0 + h / 2, y0 + h + d)
        else:
            p = (x0 + h / 2, y0 - d)
        return self.cell_at(*p)

    def _side_out(self, l, i, j, side):
        h = 2.0 ** (-l)
        x0, y0 = i * h, j * h
        d = h * 1e-6
        if side == 'E':
            return (x0 + h + d, y0 + h / 2)
        if side == 'W':
            return (x0 - d, y0 + h / 2)
        if side == 'N':
            return (x0 + h / 2, y0 + h + d)
        return (x0 + h / 2, y0 - d)

    def _closure(self):
        """Restore 2:1 balance by refinement only.  When the neighbour across
        a side is finer than level l+1 the cell itself is refined; when it is
        coarser than level l-1 the coarser neighbour is refined."""
        for _ in range(300):
            to_ref = []
            for (l, i, j) in list(self.cells.keys()):
                h = 2.0 ** (-l)
                x0, y0 = i * h, j * h
                for side in 'EWNS':
                    if side == 'E' and x0 + h >= 1 - 1e-15:
                        continue
                    if side == 'W' and x0 <= 1e-15:
                        continue
                    if side == 'N' and y0 + h >= 1 - 1e-15:
                        continue
                    if side == 'S' and y0 <= 1e-15:
                        continue
                    di, dj = SIDES[side]
                    if (l, i + di, j + dj) in self.cells:
                        continue
                    if side == 'E':
                        base = (2 * (i + 1), 2 * j); vert = True
                    elif side == 'W':
                        base = (2 * (i - 1) + 1, 2 * j); vert = True
                    elif side == 'N':
                        base = (2 * i, 2 * (j + 1)); vert = False
                    else:
                        base = (2 * i, 2 * (j - 1) + 1); vert = False
                    if vert:
                        cands = [(l + 1, base[0], base[1]),
                                 (l + 1, base[0], base[1] + 1)]
                    else:
                        cands = [(l + 1, base[0], base[1]),
                                 (l + 1, base[0] + 1, base[1])]
                    if all(c in self.cells for c in cands):
                        continue
                    if any(c in self.cells for c in cands):
                        if (l, i, j) not in to_ref:
                            to_ref.append((l, i, j))
                        continue
                    c = self.cell_at(*self._side_out(l, i, j, side))
                    if c is None:
                        continue
                    if c[0] <= l - 2:
                        if c not in to_ref:
                            to_ref.append(c)
                    elif c[0] >= l + 2:
                        if (l, i, j) not in to_ref:
                            to_ref.append((l, i, j))
            if not to_ref:
                break
            self.refine(to_ref)

    def mark_refine(self, marked):
        """Refine marked cells and restore 2:1 balance."""
        self.refine(list(marked))
        self._closure()

    # ---------- nodes / assembly ----------
    def build_nodes(self):
        nodes = {}
        cellnode = {}
        keys = sorted(self.cells.keys())
        for (l, i, j) in keys:
            h = 2.0 ** (-l)
            x0, y0 = i * h, j * h
            ids = []
            for (dx, dy) in CORN:
                p = (x0 + dx * h, y0 + dy * h)
                if p not in nodes:
                    nodes[p] = len(nodes)
                ids.append(nodes[p])
            cellnode[(l, i, j)] = ids
        self.nodes = nodes
        self.cellnode = cellnode
        # hanging nodes: midpoints of split sides (seen from the coarser cell)
        hanging = {}
        for (l, i, j) in keys:
            for side in 'EWNS':
                if side == 'E':
                    nb = [(l + 1, 2 * (i + 1), 2 * j), (l + 1, 2 * (i + 1), 2 * j + 1)]
                elif side == 'W':
                    nb = [(l + 1, 2 * (i - 1), 2 * j), (l + 1, 2 * (i - 1), 2 * j + 1)]
                elif side == 'N':
                    nb = [(l + 1, 2 * i, 2 * (j + 1)), (l + 1, 2 * i + 1, 2 * (j + 1))]
                else:
                    nb = [(l + 1, 2 * i, 2 * (j - 1)), (l + 1, 2 * i + 1, 2 * (j - 1))]
                if nb[0] in self.cells:
                    ids = self.cellnode[(l, i, j)]
                    if side == 'E':
                        a, b, m = ids[1], ids[2], None
                    elif side == 'W':
                        a, b, m = ids[0], ids[3], None
                    elif side == 'N':
                        a, b, m = ids[2], ids[3], None
                    else:
                        a, b, m = ids[0], ids[1], None
                    # midpoint node: find it among node keys
                    h = 2.0 ** (-l)
                    x0, y0 = i * h, j * h
                    if side == 'E':
                        p = (x0 + h, y0 + h / 2)
                    elif side == 'W':
                        p = (x0, y0 + h / 2)
                    elif side == 'N':
                        p = (x0 + h / 2, y0 + h)
                    else:
                        p = (x0 + h / 2, y0)
                    m = nodes[p]
                    hanging[m] = (a, b)
        self.hanging = hanging
        def isbnd(p):
            x, y = p
            return (abs(x) < 1e-14 or abs(x - 1) < 1e-14 or
                    abs(y) < 1e-14 or abs(y - 1) < 1e-14)
        free = [nid for nid, p in enumerate(nodes) if not isbnd(p) and nid not in hanging]
        self.free = free
        self.dof_of = {nid: k for k, nid in enumerate(free)}
        self.isbnd = isbnd

    def _node_map(self, nid):
        """Map of a node value onto free dofs: list of (dof, coef)."""
        if nid in self.hanging:
            a, b = self.hanging[nid]
            out = []
            for q in (a, b):
                out += self._node_map(q)
            # weights 0.5 each; _node_map of a free/bnd node returns coef list
            return [(d, 0.5 * c) for (d, c) in out]
        if nid in self.dof_of:
            return [(self.dof_of[nid], 1.0)]
        return []  # boundary

    def assemble(self):
        self.build_nodes()
        nfree = len(self.free)
        Ki, Kj, Kv = [], [], []
        Mi, Mj, Mv = [], [], []
        cellgeo = {}
        for (l, i, j), ids in self.cellnode.items():
            h = 2.0 ** (-l)
            x0, y0 = i * h, j * h
            cellgeo[(l, i, j)] = (x0, y0, h, ids)
            maps = [self._node_map(nid) for nid in ids]
            for a in range(4):
                for (ga, wa) in maps[a]:
                    for b in range(4):
                        for (gb, wb) in maps[b]:
                            Kv.append(KLOC[a, b] * wa * wb)
                            Ki.append(ga); Kj.append(gb)
                            Mv.append(MLOC[a, b] * h * h * wa * wb)
                            Mi.append(ga); Mj.append(gb)
        K = coo_matrix((Kv, (Ki, Kj)), shape=(nfree, nfree)).tocsc()
        M = coo_matrix((Mv, (Mi, Mj)), shape=(nfree, nfree)).tocsc()
        # micro-faces for the estimator
        faces = []
        seen = set()
        cidx = {k: n for n, k in enumerate(sorted(self.cells.keys()))}
        for (l, i, j), (x0, y0, h, ids) in cellgeo.items():
            ia = cidx[(l, i, j)]
            for side in 'EWNS':
                if side == 'E' and x0 + h >= 1 - 1e-15: continue
                if side == 'W' and x0 <= 1e-15: continue
                if side == 'N' and y0 + h >= 1 - 1e-15: continue
                if side == 'S' and y0 <= 1e-15: continue
                opp = self._side_opp(l, i, j, side)
                di, dj = SIDES[side]
                for (m, ii, jj) in opp:
                    jb = cidx[(m, ii, jj)]
                    key = (min(ia, jb), max(ia, jb))
                    # segment + midpoint
                    hm = 2.0 ** (-m)
                    xm0, ym0 = ii * hm, jj * hm
                    if side == 'E':
                        seg = ((x0 + h, ym0), (x0 + h, ym0 + hm)); nx, ny = 1.0, 0.0
                    elif side == 'W':
                        seg = ((x0, ym0), (x0, ym0 + hm)); nx, ny = -1.0, 0.0
                    elif side == 'N':
                        seg = ((xm0, y0 + h), (xm0 + hm, y0 + h)); nx, ny = 0.0, 1.0
                    else:
                        seg = ((xm0, y0), (xm0 + hm, y0)); nx, ny = 0.0, -1.0
                    mid = ((seg[0][0] + seg[1][0]) / 2, (seg[0][1] + seg[1][1]) / 2)
                    fk = (key, round(mid[0], 13), round(mid[1], 13))
                    if fk in seen:
                        continue
                    seen.add(fk)
                    ln = math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
                    faces.append((ia, jb, seg, (nx, ny), ln, l, m))
        return dict(M=M, B=K, nfree=nfree, cellgeo=cellgeo, faces=faces,
                    keys=sorted(self.cells.keys()))

    # ---------- solution values ----------
    def node_values(self, U, assemb):
        """Full nodal values (dict node_id -> value) incl. hanging & boundary."""
        vals = np.zeros(len(self.nodes))
        for nid, g in self.dof_of.items():
            vals[nid] = U[g]
        for nid, (a, b) in self.hanging.items():
            vals[nid] = 0.5 * (vals[a] + vals[b])
        return vals

    def cell_grad(self, geo, vals, x, y):
        x0, y0, h, ids = geo
        xi = (x - x0) / h
        eta = (y - y0) / h
        v = [vals[q] for q in ids]  # SW SE NE NW
        ux = (-v[0] * (1 - eta) + v[1] * (1 - eta) + v[2] * eta - v[3] * eta) / h
        uy = (-v[0] * (1 - xi) - v[1] * xi + v[2] * xi + v[3] * (1 - xi)) / h
        return ux, uy


def graded_mesh(T, N, r):
    n = np.arange(N + 1)
    return T * (n / N) ** r


def L1_coeffs(tgrid, n, alpha):
    """A_{n,j}, j=1..n  for time level n (1-based), tgrid[0]=0.
    A_{n,j} = [(t_n-t_{j-1})^{1-a} - (t_n-t_j)^{1-a}] / (Gamma(2-a) k_j)."""
    gam = math.gamma(2.0 - alpha)
    t_n = tgrid[n]
    tj = tgrid[1:n + 1]          # t_1..t_n
    tjm = tgrid[0:n]             # t_0..t_{n-1}
    k = tj - tjm
    A = ((t_n - tjm) ** (1 - alpha) - (t_n - tj) ** (1 - alpha)) / (gam * k)
    return A


def solve_time(mesh, assemb, tgrid, alpha, u0, fcell=None, save_hist=True):
    """L1 scheme. u0: callable. fcell: callable (t, cells) -> per-cell f values
    at 4x4 Gauss points, or None. Returns U (N+1, nfree)."""
    M = assemb['M'].tocsr(); B = assemb['B']
    nfree = assemb['nfree']
    N = len(tgrid) - 1
    nodes = mesh.nodes
    pts = np.array(list(nodes.keys()))
    U = np.zeros((N + 1, nfree))
    pf = pts[mesh.free]
    U[0] = u0(pf[:, 0], pf[:, 1])
    W = np.zeros((N + 1, nfree))
    W[0] = M @ U[0]
    L = None
    if fcell is not None:
        L = np.zeros((N + 1, nfree))
        geo = assemb['cellgeo']
        for nn in range(N + 1):
            L[nn] = load_vector(mesh, assemb, lambda x, y: fcell(tgrid[nn], x, y))
    for n in range(1, N + 1):
        k_n = tgrid[n] - tgrid[n - 1]
        A_nn = k_n ** (-alpha) / math.gamma(2.0 - alpha)
        A = L1_coeffs(tgrid, n, alpha)
        rhs = A[0] * W[0]
        if n > 1:
            beta = A[:-1] - A[1:]     # A_j - A_{j+1}, j=1..n-1
            rhs = rhs - beta @ W[1:n]
        if L is not None:
            rhs = rhs + L[n]
        mat = (A_nn * M + B).tocsc()
        U[n] = splu(mat).solve(rhs)
        W[n] = M @ U[n]
    return U


# ---------- quadrature helpers ----------
GX, GW = np.polynomial.legendre.leggauss(4)


def quad_points_cell(geo):
    x0, y0, h, ids = geo
    xs = x0 + h * (GX + 1) / 2
    ys = y0 + h * (GX + 1) / 2
    w = np.outer(GW, GW) * (h / 2) ** 2
    return xs, ys, w


def load_vector(mesh, assemb, f):
    nfree = assemb['nfree']
    F = np.zeros(nfree)
    ids_all = assemb['cellgeo']
    for (l, i, j), geo in ids_all.items():
        xs, ys, w = quad_points_cell(geo)
        fv = f(xs[:, None], ys[None, :])
        # phi_k(xi) values at Gauss points, derivative-free mass assembly
        for a in range(4):
            (dx, dy) = CORN[a]
            # local basis value at (xi,eta): product of 1D hats
            xi = (xs[:, None] - geo[0]) / geo[2]
            eta = (ys[None, :] - geo[1]) / geo[2]
            if a == 0:
                ph = (1 - xi) * (1 - eta)
            elif a == 1:
                ph = xi * (1 - eta)
            elif a == 2:
                ph = xi * eta
            else:
                ph = (1 - xi) * eta
            contrib = np.sum(w * fv * ph)
            for (g, c) in mesh._node_map(geo[3][a]):
                F[g] += c * contrib
    return F


def energy_and_l2_error(mesh, assemb, U, uexact, dudexact):
    """Exact-solution errors at one time level. Returns (H1 semi, L2)."""
    vals = mesh.node_values(U, assemb)
    e2 = 0.0
    eH1 = 0.0
    for (l, i, j), geo in assemb['cellgeo'].items():
        xs, ys, w = quad_points_cell(geo)
        xg = xs[:, None]; yg = ys[None, :]
        ux_ex, uy_ex = dudexact(xg, yg)
        ue = uexact(xg, yg)
        ux_h = np.empty_like(xg); uy_h = np.empty_like(xg)
        ux, uy = mesh.cell_grad(geo, vals, 0, 0)
        # gradient of bilinear: linear in each coordinate; evaluate via formula
        x0, y0, h, ids = geo
        v = [vals[q] for q in ids]
        xi = (xg - x0) / h; eta = (yg - y0) / h
        ux_h = (-v[0] * (1 - eta) + v[1] * (1 - eta) + v[2] * eta - v[3] * eta) / h
        uy_h = (-v[0] * (1 - xi) - v[1] * xi + v[2] * xi + v[3] * (1 - xi)) / h
        eH1 += np.sum(w * ((ux_ex - ux_h) ** 2 + (uy_ex - uy_h) ** 2))
        e2 += np.sum(w * (ue - (v[0] * (1 - xi) * (1 - eta) + v[1] * xi * (1 - eta)
                                + v[2] * xi * eta + v[3] * (1 - xi) * eta)) ** 2)
    return math.sqrt(eH1), math.sqrt(e2)


def estimator(mesh, assemb, U):
    """Residual estimator at one time level. Returns (eta_total, eta_per_cell)."""
    vals = mesh.node_values(U, assemb)
    cellkeys = assemb['keys']
    cid = {k: n for n, k in enumerate(cellkeys)}
    eta2 = np.zeros(len(cellkeys))
    evol2 = np.zeros(len(cellkeys))
    # volume residual: f handled by caller if needed (f=0 here)
    for (ia, jb, seg, (nx, ny), ln, la, lb) in assemb['faces']:
        geoa = assemb['cellgeo'][cellkeys[ia]]
        geob = assemb['cellgeo'][cellkeys[jb]]
        mx, my = (seg[0][0] + seg[1][0]) / 2, (seg[0][1] + seg[1][1]) / 2
        tx, ty = seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]
        c2 = 0.0
        for s in (-1.0 / (2 * math.sqrt(3)), 1.0 / (2 * math.sqrt(3))):
            qx, qy = mx + s * tx, my + s * ty
            uxa, uya = mesh.cell_grad(geoa, vals, qx, qy)
            uxb, uyb = mesh.cell_grad(geob, vals, qx, qy)
            jump = (uxa - uxb) * nx + (uya - uyb) * ny
            c2 += jump * jump
        c2 *= 0.5 * ln * ln
        eta2[cid[cellkeys[ia]]] += 0.5 * c2
        eta2[cid[cellkeys[jb]]] += 0.5 * c2
    return math.sqrt(eta2.sum()), np.sqrt(eta2), np.sqrt(evol2)
