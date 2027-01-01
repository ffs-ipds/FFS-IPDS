"""The mixed-integer linear programming model of the article (Section 3.2) for both shipping modes, its solution with HiGHS
(scipy.optimize.milp) and a check of given solutions against all its constraints.

Every constraint has the number of its equation in the article: (3)-(30) for order-based shipping; in sub-lot-based shipping the changed
constraints are (15'), (16'), ... and (31), (32) are added. Orders, sub-lots, stages, machines and vehicles are numbered from 0, node 0 is
the depot, node j + 1 the customer of order j, a trip is the pair k = (v, r), and w = 0 is the dummy start and end of a machine sequence."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class Model:
    """Variables and constraint rows with the numbers of their equations."""

    def __init__(self):
        self.lb, self.ub, self.integer = [], [], []
        self.rows, self.rlb, self.rub, self.tags = [], [], [], []

    def var(self, lb=0.0, ub=np.inf, integer=False):
        self.lb.append(lb)
        self.ub.append(ub)
        self.integer.append(1 if integer else 0)
        return len(self.lb) - 1

    def binary(self):
        return self.var(0, 1, True)

    def con(self, terms, lb, ub, tag):
        row = {}
        for k, c in terms:
            row[k] = row.get(k, 0.0) + c
        self.rows.append(row)
        self.rlb.append(lb)
        self.rub.append(ub)
        self.tags.append(tag)
        return len(self.rows) - 1

    def matrix(self):
        r = [i for i, row in enumerate(self.rows) for _ in row]
        c = [k for row in self.rows for k in row]
        v = [x for row in self.rows for x in row.values()]
        return coo_matrix((v, (r, c)), shape=(len(self.rows), len(self.lb))).tocsr()


def big_m(ins, L_bar, R_bar):
    """Big-M constant U (Appendix B): all processing, setups, loading, unloading and travel one after another."""
    J, S, M = range(ins.J), range(ins.S), range(ins.M)
    s_max = max([ins.setup[ins.J][j][s][m] for j in J for s in S for m in M]
                + [ins.setup[l][j][s][m] for l in J for j in J if l != j for s in S for m in M])
    t_max = max(max(row) for row in ins.t)
    production = sum(ins.q[j] * max(ins.p[s]) for j in J for s in S) + (ins.S * ins.J * L_bar + 1) * s_max
    return production + sum(ins.psi_y) + sum(ins.psi_b) + 2 * R_bar * t_max


def build(ins, mode):
    """Model of the shipping mode 'order' or 'sublot': (model, coefficients of MLT, coefficients of TC, numbers of the variables).
    The last two rows are no constraints of the model; they bound TC and MLT in the epsilon-constraint method."""
    sub = mode == 'sublot'
    L_bar = ins.L_max
    R_bar = ins.J * L_bar if sub else ins.J
    J, S, M, V = range(ins.J), range(ins.S), range(ins.M), range(ins.V)
    last, q, Q, t, INF = ins.S - 1, ins.q, ins.Q, ins.t, np.inf
    nodes = range(ins.J + 1)
    Om = [(j, a) for j in J for a in range(L_bar)]
    Om0 = [0] + Om
    K = [(v, r) for v in V for r in range(R_bar)]
    U = big_m(ins, L_bar, R_bar)
    bits = {j: range(q[j].bit_length()) for j in J}                    # Theta_j = {0, ..., floor(log2 q_j)}
    g = Model()
    x = {}
    x['l'] = {ja: g.var(0, q[ja[0]], True) for ja in Om}
    x['e'] = {ja: g.binary() for ja in Om}
    x['X'] = {(ja, s, m): g.binary() for ja in Om for s in S for m in M}
    x['H'] = {(ja, s, m): g.var() for ja in Om for s in S for m in M}
    x['Phi'] = {(s, m, w, w2): g.binary() for s in S for m in M for w in Om0 for w2 in Om0 if w != w2}
    x['B'] = {(ja, s): g.var() for ja in Om for s in S}
    x['C'] = {(ja, s): g.var() for ja in Om for s in S}
    x['W'] = {(i, h, k): g.binary() for k in K for i in nodes for h in nodes if i != h}
    x['u'] = {k: g.binary() for k in K}
    x['T'] = {k: g.var() for k in K}
    x['D'] = {k: g.var() for k in K}
    x['E'] = {k: g.var() for k in K}
    x['Delta'] = {ja: g.var() for ja in Om}
    x['beta'] = {(ja, n): g.binary() for ja in Om for n in bits[ja[0]]}
    x['Gamma'] = {(ja, n): g.var() for ja in Om for n in bits[ja[0]]}
    x['MLT'] = g.var()
    if sub:
        x['Z'] = {(ja, k): g.binary() for ja in Om for k in K}
        x['Y'] = {(j, k): g.binary() for j in J for k in K}
        x['xi'] = {(ja, k): g.var() for ja in Om for k in K}
        x['A'] = {(j, k): g.var() for j in J for k in K}
    else:
        x['O'] = {j: g.var() for j in J}
        x['Z'] = {(j, k): g.binary() for j in J for k in K}
        x['A'] = {j: g.var() for j in J}
    l, e, X, H, Phi, B, C, W, u = (x[n] for n in ('l', 'e', 'X', 'H', 'Phi', 'B', 'C', 'W', 'u'))
    T, D, E, Z, A = x['T'], x['D'], x['E'], x['Z'], x['A']

    # (1), (2) objectives
    tc = [(H[ja, s, m], ins.gamma[s][m]) for ja in Om for s in S for m in M]
    tc += [(Phi[s, m, 0, ja], ins.c_setup * ins.setup[ins.J][ja[0]][s][m]) for s in S for m in M for ja in Om]
    tc += [(Phi[s, m, ja, lb], ins.c_setup * ins.setup[ja[0]][lb[0]][s][m])
           for s in S for m in M for ja in Om for lb in Om if ja[0] != lb[0]]
    tc += [(e[ja], ins.c_tr * (ins.S - 1)) for ja in Om]
    tc += [(u[k], ins.F) for k in K]
    tc += [(W[i, h, k], ins.cd[i][h]) for i, h, k in W]
    tc += [(x['Gamma'][ja, n], ins.c_h * 2 ** n) for ja, n in x['Gamma']]

    # (3)-(5) sub-lots
    for j in J:
        g.con([(l[j, a], 1) for a in range(L_bar)], q[j], q[j], '3')
    for ja in Om:
        g.con([(l[ja], 1), (e[ja], -ins.l_min[ja[0]])], 0, INF, '4')
        g.con([(l[ja], 1), (e[ja], -q[ja[0]])], -INF, 0, '4')
    for j in J:
        for a in range(L_bar - 1):
            g.con([(e[j, a + 1], 1), (e[j, a], -1)], -INF, 0, '5')
            g.con([(l[j, a + 1], 1), (l[j, a], -1)], -INF, 0, '5')
    # (6)-(9) production
    for ja in Om:
        for s in S:
            g.con([(X[ja, s, m], 1) for m in M] + [(e[ja], -1)], 0, 0, '6')
            for m in M:
                g.con([(H[ja, s, m], 1), (X[ja, s, m], -q[ja[0]])], -INF, 0, '7')
            g.con([(H[ja, s, m], 1) for m in M] + [(l[ja], -1)], 0, 0, '7')
            g.con([(C[ja, s], 1), (B[ja, s], -1)] + [(H[ja, s, m], -ins.p[s][m]) for m in M], 0, 0, '8')
            if s < last:
                g.con([(B[ja, s + 1], 1), (C[ja, s], -1)], 0, INF, '9')
    # (10)-(14) machine sequences and setups
    for s in S:
        for m in M:
            for w in Om:
                g.con([(Phi[s, m, w2, w], 1) for w2 in Om0 if w2 != w] + [(X[w, s, m], -1)], 0, 0, '10')
                g.con([(Phi[s, m, w, w2], 1) for w2 in Om0 if w2 != w] + [(X[w, s, m], -1)], 0, 0, '10')
            g.con([(Phi[s, m, 0, w], 1) for w in Om] + [(Phi[s, m, w, 0], -1) for w in Om], 0, 0, '11')
            g.con([(Phi[s, m, 0, w], 1) for w in Om], -INF, 1, '11')
            for ja in Om:
                g.con([(B[ja, s], 1), (Phi[s, m, 0, ja], -ins.setup[ins.J][ja[0]][s][m])], 0, INF, '12')
                for lb in Om:
                    if lb != ja:
                        su = 0.0 if lb[0] == ja[0] else ins.setup[ja[0]][lb[0]][s][m]
                        g.con([(B[lb, s], 1), (C[ja, s], -1), (Phi[s, m, ja, lb], -U)], su - U, INF, '13')
    if not sub:
        for ja in Om:
            g.con([(x['O'][ja[0]], 1), (C[ja, last], -1)], 0, INF, '14')
    # (15)-(18), (31), (32) trips
    if sub:
        xi, Y = x['xi'], x['Y']
        for ja in Om:
            g.con([(Z[ja, k], 1) for k in K] + [(e[ja], -1)], 0, 0, "15'")
            g.con([(xi[ja, k], 1) for k in K] + [(l[ja], -1)], 0, 0, '31')
            for k in K:
                g.con([(xi[ja, k], 1), (Z[ja, k], -q[ja[0]])], -INF, 0, '31')
                g.con([(Z[ja, k], 1), (Y[ja[0], k], -1)], -INF, 0, '32')
        for k in K:
            g.con([(xi[ja, k], 1) for ja in Om] + [(u[k], -Q)], -INF, 0, "16'")
            for j in J:
                g.con([(Y[j, k], 1)] + [(Z[(j, a), k], -1) for a in range(L_bar)], -INF, 0, '32')
        visit, tag17 = Y, "17'"
    else:
        for j in J:
            g.con([(Z[j, k], 1) for k in K], 1, 1, '15')
        for k in K:
            g.con([(Z[j, k], q[j]) for j in J] + [(u[k], -Q)], -INF, 0, '16')
        visit, tag17 = Z, '17'
    for j in J:
        for k in K:
            g.con([(W[i, j + 1, k], 1) for i in nodes if i != j + 1] + [(visit[j, k], -1)], 0, 0, tag17)
            g.con([(W[j + 1, h, k], 1) for h in nodes if h != j + 1] + [(visit[j, k], -1)], 0, 0, tag17)
    for k in K:
        g.con([(W[0, j + 1, k], 1) for j in J] + [(u[k], -1)], 0, 0, '18')
        g.con([(W[j + 1, 0, k], 1) for j in J] + [(u[k], -1)], 0, 0, '18')
    # (19)-(26) times; loading and unloading in proportion to the units carried (order-based: the whole order)
    if sub:
        unload = lambda j, k, c: [(x['xi'][(j, a), k], c * ins.psi_b[j] / q[j]) for a in range(L_bar)]
        arr = lambda j, k: A[j, k]
        const = lambda j: 0.0
        for ja in Om:
            for k in K:
                g.con([(T[k], 1), (C[ja, last], -1), (Z[ja, k], -U)], -U, INF, "19'")
        for k in K:
            g.con([(D[k], 1), (T[k], -1)] + [(x['xi'][ja, k], -ins.psi_y[ja[0]] / q[ja[0]]) for ja in Om], 0, 0, "21'")
        pr = "'"
    else:
        unload = lambda j, k, c: []
        arr = lambda j, k: A[j]
        const = lambda j: ins.psi_b[j]
        for j in J:
            for k in K:
                g.con([(T[k], 1), (x['O'][j], -1), (Z[j, k], -U)], -U, INF, '19')
        for k in K:
            g.con([(D[k], 1), (T[k], -1)] + [(Z[j, k], -ins.psi_y[j]) for j in J], 0, 0, '21')
        pr = ''
    for v in V:
        for r in range(R_bar - 1):
            g.con([(T[v, r + 1], 1), (E[v, r], -1)], 0, INF, '20')
            g.con([(u[v, r + 1], 1), (u[v, r], -1)], -INF, 0, '25')
        if v + 1 < ins.V:
            g.con([(u[v + 1, 0], 1), (u[v, 0], -1)], -INF, 0, '25')
    for k in K:
        g.con([(E[k], 1), (D[k], -1)], 0, INF, '24' + pr)
        for j in J:
            g.con([(arr(j, k), 1), (D[k], -1), (W[0, j + 1, k], -U)], t[0][j + 1] - U, INF, '22' + pr)
            for h in J:
                if h != j:
                    g.con([(arr(h, k), 1), (arr(j, k), -1), (W[j + 1, h + 1, k], -U)] + unload(j, k, -1.0),
                          const(j) + t[j + 1][h + 1] - U, INF, '23' + pr)
            g.con([(E[k], 1), (arr(j, k), -1), (W[j + 1, 0, k], -U)] + unload(j, k, -1.0),
                  const(j) + t[j + 1][0] - U, INF, '24' + pr)
            if sub:
                g.con([(x['MLT'], 1), (A[j, k], -1), (x['Y'][j, k], -U)] + unload(j, k, -1.0), -U, INF, "26'")
    if not sub:
        for j in J:
            g.con([(x['MLT'], 1), (A[j], -1)], ins.psi_b[j], INF, '26')
    # (27)-(29) waiting cost
    for ja in Om:
        for k in K:
            g.con([(x['Delta'][ja], 1), (T[k], -1), (C[ja, last], 1), (Z[(ja if sub else ja[0]), k], -U)], -U, INF,
                  '27' + pr)
        g.con([(l[ja], 1)] + [(x['beta'][ja, n], -2 ** n) for n in bits[ja[0]]], 0, 0, '28')
        for n in bits[ja[0]]:
            g.con([(x['Gamma'][ja, n], 1), (x['Delta'][ja], -1), (x['beta'][ja, n], -U)], -U, INF, '29')
    g.con(tc, -INF, INF, 'eps TC')
    g.con([(x['MLT'], 1)], -INF, INF, 'eps MLT')
    c_mlt, c_tc = np.zeros(len(g.lb)), np.zeros(len(g.lb))
    c_mlt[x['MLT']] = 1.0
    for k, c in tc:
        c_tc[k] += c
    x.update(mode=mode, L_bar=L_bar, R_bar=R_bar, Om=Om, K=K, U=U)
    return g, c_mlt, c_tc, x


def solve(g, c, eps_tc=np.inf, eps_mlt=np.inf, time_limit=7200, gap=1e-6):
    """Smallest value of the objective c with TC <= eps_tc and MLT <= eps_mlt."""
    rub = list(g.rub)
    rub[-2], rub[-1] = eps_tc, eps_mlt
    return milp(c, constraints=LinearConstraint(g.matrix(), g.rlb, rub), integrality=np.array(g.integer),
                bounds=Bounds(g.lb, g.ub), options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False))


class Checker:
    """Checks given values of the variables against all rows, bounds and integrality conditions of a model."""

    def __init__(self, g):
        self.g, self.A = g, g.matrix()
        self.rlb, self.rub = np.array(g.rlb), np.array(g.rub)
        self.lb, self.ub, self.integer = np.array(g.lb), np.array(g.ub), np.array(g.integer, dtype=bool)

    def violations(self, vec, tol=1e-6):
        """Numbers of the equations that are not satisfied."""
        ax = self.A @ vec
        bad = np.flatnonzero((ax < self.rlb - tol) | (ax > self.rub + tol))
        out = [self.g.tags[i] for i in bad]
        if np.any(np.abs(vec - np.round(vec))[self.integer] > tol):
            out.append('integrality')
        if np.any((vec < self.lb - tol) | (vec > self.ub + tol)):
            out.append('bounds')
        return out
