"""Second formulation of the model, written equation by equation from the text of the article (Section 3.2, (1)-(32) and the primed ones)
without model.py, and a comparison of the two models row by row.

Indices start at 1 as in the article: orders j = 1..|J|, sub-lots a = 1..L_bar, stages s = 1..|S|, machines m = 1..|M_s|, vehicles v,
trips r; node 0 = depot; 0 in Omega_0 = dummy start and end. The parameters are computed here from the data of the instance in the form of
the article (p_jsm, gamma_jsm with the index of the order)."""
import math
from collections import Counter


class Lin:
    """Linear expression: {name: coefficient} and a constant."""

    def __init__(self, terms=None, const=0.0):
        self.t, self.c = dict(terms or {}), const

    def _add(self, other, f):
        other = other if isinstance(other, Lin) else Lin(const=other)
        t = dict(self.t)
        for k, v in other.t.items():
            t[k] = t.get(k, 0.0) + f * v
        return Lin(t, self.c + f * other.c)

    def __add__(self, o): return self._add(o, 1.0)
    def __radd__(self, o): return self._add(o, 1.0)
    def __sub__(self, o): return self._add(o, -1.0)
    def __rsub__(self, o): return (self * -1.0)._add(o, 1.0)
    def __mul__(self, f): return Lin({k: v * f for k, v in self.t.items()}, self.c * f)
    __rmul__ = __mul__
    def __ge__(self, o): return ('>=', self - o)
    def __le__(self, o): return ('<=', self - o)
    def eq(self, o): return ('=', self - o)


def parameters(ins):
    """Parameters of the article from the data of the instance: sizes, coordinates, speeds and setup times."""
    params, setup, xy = ins.params, ins.setup, ins.xy
    P = lambda: None
    P.J, P.S, P.M, P.V = range(1, ins.J + 1), range(1, ins.S + 1), range(1, ins.M + 1), range(1, ins.V + 1)
    P.N = [0] + list(P.J)
    P.q = {j: ins.q[j - 1] for j in P.J}
    P.Q = int(params['Q_CAP'])
    P.lmin = {j: min(int(params['L_MIN']), P.q[j]) for j in P.J}
    P.p = {(j, s, m): 1.0 / (ins.rho[s - 1] * ins.nu[s - 1][m - 1]) for j in P.J for s in P.S for m in P.M}
    P.gamma = {(j, s, m): params['KAPPA'] * P.p[j, s, m] * ins.nu[s - 1][m - 1] ** 2 for j in P.J for s in P.S for m in P.M}
    P.sigma = {(l, j, s, m): setup[(l - 1) if l else ins.J][j - 1][s - 1][m - 1] for l in [0] + list(P.J) for j in P.J if l != j
               for s in P.S for m in P.M}
    P.c_sigma = {k: params['KAPPA'] * v for k, v in P.sigma.items()}
    P.c_tr, P.c_h, P.F, P.c_d = params['C_TR'], params['C_H'], params['F_TRIP'], params['C_D']
    P.psi_y = {j: params['LOAD_RATE'] * P.q[j] for j in P.J}
    P.psi_b = {j: params['UNLOAD_RATE'] * P.q[j] for j in P.J}
    P.d = {(i, h): math.hypot(xy[i][0] - xy[h][0], xy[i][1] - xy[h][1]) for i in P.N for h in P.N}
    P.t = {k: v / params['SPEED'] for k, v in P.d.items()}
    return P


def article_model(ins, mode):
    """(variables {name: (lower, upper, integer)}, constraints [(number of the equation, relation)], MLT, TC, U)"""
    P, Lbar = parameters(ins), ins.L_max
    J, S, M, V, N, q = P.J, P.S, P.M, P.V, P.N, P.q
    order = mode == 'order'
    Lam = range(1, Lbar + 1)
    Omega = [(j, a) for j in J for a in Lam]
    Omega0 = [0] + Omega
    Rbar = len(J) if order else len(J) * Lbar
    K = [(v, r) for v in V for r in range(1, Rbar + 1)]
    Theta = {j: range(0, int(math.floor(math.log2(q[j]))) + 1) for j in J}
    last = len(S)
    var, con = {}, []
    INF = math.inf

    def declare(kind, *key):
        name = key
        var[name] = {'binary': (0, 1, True), 'integer': (0, INF, True), 'real': (0, INF, False)}[kind]

    x = lambda *key: Lin({key: 1.0})
    total = lambda it: sum(it, Lin())

    # ---------------------------------------------------------------- (30), (30')
    for j, a in Omega:
        declare('integer', 'l', j, a)
        declare('binary', 'e', j, a)
        declare('real', 'Delta', j, a)
        for s in S:
            declare('real', 'B', j, a, s)
            declare('real', 'C', j, a, s)
            for m in M:
                declare('binary', 'X', j, a, s, m)
                declare('real', 'H', j, a, s, m)
        for n in Theta[j]:
            declare('binary', 'beta', j, a, n)
            declare('real', 'Gamma', j, a, n)
    for s in S:
        for m in M:
            for w in Omega0:
                for w2 in Omega0:
                    if w != w2:
                        declare('binary', 'Phi', w, w2, s, m)
    for k in K:
        declare('binary', 'u', k)
        for n in 'TDE':
            declare('real', n, k)
        for i in N:
            for h in N:
                if i != h:
                    declare('binary', 'W', i, h, k)
    declare('real', 'MLT')
    if order:
        for j in J:
            declare('real', 'O', j)
            declare('real', 'A', j)
            for k in K:
                declare('binary', 'Z', j, k)
    else:
        for j in J:
            for k in K:
                declare('binary', 'Y', j, k)
                declare('real', 'A', j, k)
                for a in Lam:
                    declare('binary', 'Z', j, a, k)
                    declare('real', 'xi', j, a, k)
    add = lambda tag, relation: con.append((tag, relation))

    # ---------------------------------------------------------------- U (Appendix B)
    smax, tmax = max(P.sigma.values()), max(P.t.values())
    U = (sum(q[j] * sum(max(P.p[j, s, m] for m in M) for s in S) + P.psi_y[j] + P.psi_b[j] for j in J)
         + (len(S) * len(J) * Lbar + 1) * smax + 2 * Rbar * tmax)

    # ---------------------------------------------------------------- (1), (2)
    MLT = x('MLT')
    TC = (total(P.gamma[j, s, m] * x('H', j, a, s, m) for j, a in Omega for s in S for m in M)
          + total(P.c_sigma[0, j, s, m] * x('Phi', 0, (j, a), s, m) for s in S for m in M for j, a in Omega)
          + total(P.c_sigma[j, l, s, m] * x('Phi', (j, a), (l, b), s, m)
                  for s in S for m in M for j, a in Omega for l, b in Omega if l != j)
          + P.c_tr * (len(S) - 1) * total(x('e', j, a) for j, a in Omega)
          + P.F * total(x('u', k) for k in K)
          + P.c_d * total(P.d[i, h] * x('W', i, h, k) for k in K for i in N for h in N if h != i)
          + P.c_h * total(2 ** n * x('Gamma', j, a, n) for j, a in Omega for n in Theta[j]))

    # ---------------------------------------------------------------- (3)-(5)
    for j in J:
        add('3', total(x('l', j, a) for a in Lam).eq(q[j]))
    for j, a in Omega:
        add('4', P.lmin[j] * x('e', j, a) <= x('l', j, a))
        add('4', x('l', j, a) <= q[j] * x('e', j, a))
    for j in J:
        for a in Lam:
            if a < Lbar:
                add('5', x('e', j, a + 1) <= x('e', j, a))
                add('5', x('l', j, a + 1) <= x('l', j, a))
    # ---------------------------------------------------------------- (6)-(9)
    for j, a in Omega:
        for s in S:
            add('6', total(x('X', j, a, s, m) for m in M).eq(x('e', j, a)))
            for m in M:
                add('7', x('H', j, a, s, m) <= q[j] * x('X', j, a, s, m))
            add('7', total(x('H', j, a, s, m) for m in M).eq(x('l', j, a)))
            add('8', x('C', j, a, s).eq(x('B', j, a, s) + total(P.p[j, s, m] * x('H', j, a, s, m) for m in M)))
            if s != last:
                add('9', x('B', j, a, s + 1) >= x('C', j, a, s))
    # ---------------------------------------------------------------- (10)-(14)
    for j, a in Omega:
        for s in S:
            for m in M:
                add('10', total(x('Phi', w, (j, a), s, m) for w in Omega0 if w != (j, a)).eq(x('X', j, a, s, m)))
                add('10', total(x('Phi', (j, a), w, s, m) for w in Omega0 if w != (j, a)).eq(x('X', j, a, s, m)))
                add('12', x('B', j, a, s) >= P.sigma[0, j, s, m] * x('Phi', 0, (j, a), s, m))
                for l, b in Omega:
                    if (l, b) != (j, a):
                        bar = P.sigma[j, l, s, m] if l != j else 0.0
                        add('13', x('B', l, b, s) >= x('C', j, a, s) + bar - U * (1 - x('Phi', (j, a), (l, b), s, m)))
    for s in S:
        for m in M:
            add('11', total(x('Phi', 0, w, s, m) for w in Omega).eq(total(x('Phi', w, 0, s, m) for w in Omega)))
            add('11', total(x('Phi', 0, w, s, m) for w in Omega) <= 1)
    if order:
        for j, a in Omega:
            add('14', x('O', j) >= x('C', j, a, last))
    # ---------------------------------------------------------------- (15)-(18), (31), (32)
    if order:
        for j in J:
            add('15', total(x('Z', j, k) for k in K).eq(1))
        for k in K:
            add('16', total(q[j] * x('Z', j, k) for j in J) <= P.Q * x('u', k))
        visit, tag = lambda j, k: x('Z', j, k), '17'
    else:
        for j, a in Omega:
            add("15'", total(x('Z', j, a, k) for k in K).eq(x('e', j, a)))
            for k in K:
                add('31', x('xi', j, a, k) <= q[j] * x('Z', j, a, k))
                add('32', x('Z', j, a, k) <= x('Y', j, k))
            add('31', total(x('xi', j, a, k) for k in K).eq(x('l', j, a)))
        for k in K:
            add("16'", total(x('xi', j, a, k) for j, a in Omega) <= P.Q * x('u', k))
            for j in J:
                add('32', x('Y', j, k) <= total(x('Z', j, a, k) for a in Lam))
        visit, tag = lambda j, k: x('Y', j, k), "17'"
    for k in K:
        for j in J:
            add(tag, total(x('W', i, j, k) for i in N if i != j).eq(visit(j, k)))
            add(tag, total(x('W', j, h, k) for h in N if h != j).eq(visit(j, k)))
        add('18', total(x('W', 0, j, k) for j in J).eq(x('u', k)))
        add('18', total(x('W', j, 0, k) for j in J).eq(x('u', k)))
    # ---------------------------------------------------------------- (19)-(26)
    for v in V:
        for r in range(1, Rbar):
            add('20', x('T', (v, r + 1)) >= x('E', (v, r)))
            add('25', x('u', (v, r + 1)) <= x('u', (v, r)))
        if v < len(V):
            add('25', x('u', (v + 1, 1)) <= x('u', (v, 1)))
    if order:
        for k in K:
            for j in J:
                add('19', x('T', k) >= x('O', j) - U * (1 - x('Z', j, k)))
                add('22', x('A', j) >= x('D', k) + P.t[0, j] - U * (1 - x('W', 0, j, k)))
                for h in J:
                    if h != j:
                        add('23', x('A', h) >= x('A', j) + P.psi_b[j] + P.t[j, h] - U * (1 - x('W', j, h, k)))
                add('24', x('E', k) >= x('A', j) + P.psi_b[j] + P.t[j, 0] - U * (1 - x('W', j, 0, k)))
            add('24', x('E', k) >= x('D', k))
            add('21', x('D', k).eq(x('T', k) + total(P.psi_y[j] * x('Z', j, k) for j in J)))
        for j in J:
            add('26', x('MLT') >= x('A', j) + P.psi_b[j])
    else:
        unload = lambda j, k: (P.psi_b[j] / q[j]) * total(x('xi', j, a, k) for a in Lam)
        for k in K:
            for j, a in Omega:
                add("19'", x('T', k) >= x('C', j, a, last) - U * (1 - x('Z', j, a, k)))
            for j in J:
                add("22'", x('A', j, k) >= x('D', k) + P.t[0, j] - U * (1 - x('W', 0, j, k)))
                for h in J:
                    if h != j:
                        add("23'", x('A', h, k) >= x('A', j, k) + unload(j, k) + P.t[j, h] - U * (1 - x('W', j, h, k)))
                add("24'", x('E', k) >= x('A', j, k) + unload(j, k) + P.t[j, 0] - U * (1 - x('W', j, 0, k)))
                add("26'", x('MLT') >= x('A', j, k) + unload(j, k) - U * (1 - x('Y', j, k)))
            add("24'", x('E', k) >= x('D', k))
            add("21'", x('D', k).eq(x('T', k) + total((P.psi_y[j] / q[j]) * total(x('xi', j, a, k) for a in Lam) for j in J)))
    # ---------------------------------------------------------------- (27)-(29)
    for j, a in Omega:
        for k in K:
            if order:
                add('27', x('Delta', j, a) >= x('T', k) - x('C', j, a, last) - U * (1 - x('Z', j, k)))
            else:
                add("27'", x('Delta', j, a) >= x('T', k) - x('C', j, a, last) - U * (1 - x('Z', j, a, k)))
        add('28', x('l', j, a).eq(total(2 ** n * x('beta', j, a, n) for n in Theta[j])))
        for n in Theta[j]:
            add('29', x('Gamma', j, a, n) >= x('Delta', j, a) - U * (1 - x('beta', j, a, n)))
    return var, con, MLT, TC, U


# ---------------------------------------------------------------- comparison with model.build
def code_names(x, sub):
    """Number of a variable in model.py -> its name here."""
    w1 = lambda w: 0 if w == 0 else (w[0] + 1, w[1] + 1)
    k1 = lambda k: (k[0] + 1, k[1] + 1)
    name = {x['MLT']: ('MLT',)}
    for n in ('l', 'e', 'Delta'):
        name.update({c: (n, j + 1, a + 1) for (j, a), c in x[n].items()})
    for n in ('beta', 'Gamma'):
        name.update({c: (n, j + 1, a + 1, b) for ((j, a), b), c in x[n].items()})
    for n in ('X', 'H'):
        name.update({c: (n, j + 1, a + 1, s + 1, m + 1) for ((j, a), s, m), c in x[n].items()})
    for n in ('B', 'C'):
        name.update({c: (n, j + 1, a + 1, s + 1) for ((j, a), s), c in x[n].items()})
    name.update({c: ('Phi', w1(w), w1(w2), s + 1, m + 1) for (s, m, w, w2), c in x['Phi'].items()})
    name.update({c: ('W', i, h, k1(k)) for (i, h, k), c in x['W'].items()})
    for n in ('u', 'T', 'D', 'E'):
        name.update({c: (n, k1(k)) for k, c in x[n].items()})
    if sub:
        for n in ('Z', 'xi'):
            name.update({c: (n, j + 1, a + 1, k1(k)) for ((j, a), k), c in x[n].items()})
        for n in ('Y', 'A'):
            name.update({c: (n, j + 1, k1(k)) for (j, k), c in x[n].items()})
    else:
        name.update({c: ('Z', j + 1, k1(k)) for (j, k), c in x['Z'].items()})
        for n in ('O', 'A'):
            name.update({c: (n, j + 1) for j, c in x[n].items()})
    return name


def _num(v):
    return v if math.isinf(v) else float(f'{v:.10g}') + 0.0


def canonical(terms, lo, hi):
    """Row lo <= terms <= hi in a unique form: names sorted, first coefficient 1, 10 significant digits."""
    t = sorted(((repr(k), c) for k, c in terms.items() if c != 0.0))
    f = t[0][1]
    lo, hi = (lo / f, hi / f) if f > 0 else (hi / f, lo / f)
    return tuple((k, _num(c / f)) for k, c in t), _num(lo), _num(hi)


def article_rows(con):
    out = {}
    for tag, (rel, e) in con:
        rhs = -e.c
        lo, hi = {'>=': (rhs, math.inf), '<=': (-math.inf, rhs), '=': (rhs, rhs)}[rel]
        out.setdefault(tag, Counter())[canonical(e.t, lo, hi)] += 1
    return out


def compare(ins, mode, g, c_mlt, c_tc, x):
    """(rows of every equation in the two formulations and equal rows, is everything else equal: variables, types, bounds, objectives, U)"""
    var, con, MLT, TC, U = article_model(ins, mode)
    name = code_names(x, x['mode'] == 'sublot')
    code = {}
    for row, lo, hi, tag in zip(g.rows[:-2], g.rlb, g.rub, g.tags):      # without the two epsilon rows
        code.setdefault(tag, Counter())[canonical({name[k]: c for k, c in row.items()}, lo, hi)] += 1
    text = article_rows(con)
    rows = []
    for tag in sorted(set(code) | set(text), key=lambda t: (int(t.rstrip("'")), t)):
        a, b = text.get(tag, Counter()), code.get(tag, Counter())
        rows.append(dict(equation=tag, rows_text=sum(a.values()), rows_model=sum(b.values()), rows_equal=sum((a & b).values())))
    same = set(name.values()) == set(var) and len(name) == len(g.lb) == len(var) and abs(U - x['U']) < 1e-6
    for c, n in name.items():
        lo, hi, integer = var[n]
        if n[0] == 'l':
            hi = ins.q[n[1] - 1]                                 # model.py has l_ja <= q_j, which follows from (4), also as a bound
        same &= (g.lb[c], g.ub[c], bool(g.integer[c])) == (lo, hi, integer)
        same &= max(abs(c_mlt[c] - MLT.t.get(n, 0.0)), abs(c_tc[c] - TC.t.get(n, 0.0))) < 1e-9
    return rows, same
