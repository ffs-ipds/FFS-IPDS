"""The decoding procedure of the article (Section 4) in Python, written separately from the C program. It makes the solutions with which the
model is checked.

Chromosome: pi production sequence of the orders, L number of sub-lots of every order, mu machine of every sub-lot and stage (DJS), lam time-cost
weight (ECBS), piD delivery sequence, theta consolidation threshold (FFFDVA).

Production: the sub-lots enter stage 1 in the sequence pi and the later stages first come, first served; the machine is given by mu (DJS) or has
the smallest weighted completion time and cost (ECBS). Delivery: CCVA cuts the sequence piD into trips by the vehicle capacity; FFFDVA loads what is
completed first and waits while the load is below theta x capacity. Routing: SDR has the shortest tour, EDR the earliest last delivery. In
order-based shipping the units that are shipped are the orders, in sub-lot-based shipping the sub-lots."""
import itertools

MASK = (1 << 64) - 1
TWO_M53 = 1.0 / 9007199254740992.0          # 2^-53
EPS = 1e-9


# ---------------------------------------------------------------- random numbers and chromosomes
def _rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & MASK


class Rng:
    """xoshiro256** seeded through splitmix64, as in the C program."""
    def __init__(self, seed):
        z = seed & MASK
        s = []
        for _ in range(4):
            z = (z + 0x9E3779B97F4A7C15) & MASK
            x = z
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
            s.append(x ^ (x >> 31))
        self.s = s

    def next_u64(self):
        s0, s1, s2, s3 = self.s
        result = (_rotl((s1 * 5) & MASK, 7) * 9) & MASK
        t = (s1 << 17) & MASK
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl(s3, 45)
        self.s = [s0, s1, s2, s3]
        return result

    def random(self):
        """Uniform double in [0, 1)."""
        return (self.next_u64() >> 11) * TWO_M53

    def below(self, n):
        """Integer in [0, n)."""
        r = int(self.random() * n)
        return n - 1 if r >= n else r

    def permutation(self, n):
        """Random permutation of 0..n-1 (Fisher-Yates from the end)."""
        a = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.below(i + 1)
            a[i], a[j] = a[j], a[i]
        return a


class Chromosome:
    def __init__(self, pi, L, mu, lam, piD, theta):
        self.pi, self.L, self.mu, self.lam, self.piD, self.theta = pi, L, mu, lam, piD, theta


def random_chromosome(ins, rng):
    J, S, M, Lm = ins.J, ins.S, ins.M, ins.L_max
    pi = rng.permutation(J)
    piD = rng.permutation(J)
    L = [1 + rng.below(Lm) for _ in range(J)]
    mu = [[[rng.below(M) for _ in range(S)] for _ in range(Lm)] for _ in range(J)]
    lam = rng.random()
    theta = rng.random()
    return Chromosome(pi, L, mu, lam, piD, theta)


def clarke_wright(ins):
    """Savings algorithm on distances under the capacity limit; returns routes (lists of orders)."""
    J, Q, q, d = ins.J, ins.Q, ins.q, ins.cd
    routes = {j: [j] for j in range(J)}
    where = list(range(J))
    load = {j: q[j] for j in range(J)}
    savings = [(d[0][i + 1] + d[0][j + 1] - d[i + 1][j + 1], i, j) for i in range(J) for j in range(i + 1, J)]
    savings.sort(reverse=True)                     # largest saving first; ties: larger i, then larger j
    for _, i, j in savings:
        ri, rj = where[i], where[j]
        if ri == rj or load[ri] + load[rj] > Q:
            continue
        a, b = routes[ri], routes[rj]
        if a[-1] == i and b[0] == j:
            new = a + b
        elif a[0] == i and b[-1] == j:
            new = b + a
        elif a[0] == i and b[0] == j:
            new = a[::-1] + b
        elif a[-1] == i and b[-1] == j:
            new = a + b[::-1]
        else:
            continue
        routes[ri] = new
        load[ri] += load.pop(rj)
        del routes[rj]
        for x in new:
            where[x] = ri
    return [routes[r] for r in sorted(routes)]


def spt_order(ins):
    """Orders by their total processing time on the fastest machine of every stage (ties: order index)."""
    speed = 0.0
    for s in range(ins.S):
        speed += min(ins.p[s])
    return sorted(range(ins.J), key=lambda j: (ins.q[j] * speed, j))


def heuristic_chromosomes(ins):
    """SPT entry order and Clarke-Wright delivery sequence; speed-oriented (lam = theta = 0, fastest machines) and
    cost-oriented (lam = theta = 1, cheapest machines), each with L_max and with one sub-lot per order."""
    J, S, M, Lm = ins.J, ins.S, ins.M, ins.L_max
    pi = spt_order(ins)
    piD = [j for r in clarke_wright(ins) for j in r]
    out = []
    for table, g in ((ins.p, 0.0), (ins.gamma, 1.0)):
        best = []
        for s in range(S):
            m_best = 0
            for m in range(1, M):
                if table[s][m] < table[s][m_best]:
                    m_best = m
            best.append(m_best)
        for Lv in (Lm, 1):
            out.append(Chromosome(list(pi), [Lv] * J, [[list(best) for _ in range(Lm)] for _ in range(J)], g,
                                  list(piD), g))
    return out


# ---------------------------------------------------------------- production
def split_lot(q, L, l_min):
    """q units into min(L, q // l_min) equal integer sub-lots (consistent sub-lots, largest first)."""
    L = max(1, min(L, q // l_min))
    b, r = divmod(q, L)
    return [b + 1 if a < r else b for a in range(L)]


def setup_time(ins, last, j, s, m):
    if last < 0:
        return ins.setup[ins.J][j][s][m]
    if last == j:
        return 0.0
    return ins.setup[last][j][s][m]


def ecbs_choice(options, lam):
    """Index of the machine with the smallest weighted scaled time and cost; options[m] = (start, end, cost)."""
    c1 = min(o[1] for o in options)
    c2 = max(o[1] for o in options)
    k1 = min(o[2] for o in options)
    k2 = max(o[2] for o in options)
    best, best_val = 0, None
    for k, o in enumerate(options):
        val = (1 - lam) * (o[1] - c1) / (c2 - c1 + 1e-9) + lam * (o[2] - k1) / (k2 - k1 + 1e-9)
        if best_val is None or val < best_val:
            best, best_val = k, val
    return best


def production(ins, ch, rule):
    """Schedule all sub-lots; return (lots, completion at the last stage, processing cost, setup cost, records)."""
    S, M = ins.S, ins.M
    lots = []                                          # (order, sub-lot index, size), stage-1 sequence
    for j in ch.pi:
        for a, n in enumerate(split_lot(ins.q[j], ch.L[j], ins.l_min[j])):
            lots.append((j, a, n))
    nl = len(lots)
    ready = [0.0] * nl
    cost_proc = 0.0
    cost_setup = 0.0
    machine = [[0] * S for _ in range(nl)]
    order = list(range(nl))
    for s in range(S):
        if s > 0:
            order = sorted(range(nl), key=lambda x: (ready[x], x))
        free = [0.0] * M
        last = [-1] * M
        p_s, g_s = ins.p[s], ins.gamma[s]
        for x in order:
            j, a, n = lots[x]
            if rule == 'DJS':
                m = ch.mu[j][a][s]
                su = setup_time(ins, last[m], j, s, m)
                start = max(ready[x], free[m] + su)
                end = start + p_s[m] * n
            else:
                options = []
                for k in range(M):
                    su_k = setup_time(ins, last[k], j, s, k)
                    st = max(ready[x], free[k] + su_k)
                    options.append((st, st + p_s[k] * n, g_s[k] * n + ins.c_setup * su_k, su_k))
                m = ecbs_choice(options, ch.lam)
                start, end, _, su = options[m]
            free[m] = end
            last[m] = j
            cost_proc += g_s[m] * n
            cost_setup += ins.c_setup * su
            ready[x] = end
            machine[x][s] = m
    return lots, ready, cost_proc, cost_setup, machine


# ---------------------------------------------------------------- routing
def tour_time(ins, route):
    t, cur, tot = ins.t, 0, 0.0
    for c in route:
        tot += t[cur][c + 1]
        cur = c + 1
    return tot + t[cur][0]


def edr_key(ins, route):
    """(time from the depot to the last customer, depot-to-depot tour time)."""
    t, cur, tot = ins.t, 0, 0.0
    for c in route:
        tot += t[cur][c + 1]
        cur = c + 1
    return tot, tot + t[cur][0]


def better(ins, new, cur, routing):
    if routing == 'SDR':
        return tour_time(ins, new) < tour_time(ins, cur) - EPS
    no, nc = edr_key(ins, new)
    co, cc = edr_key(ins, cur)
    return no < co - EPS or (abs(no - co) <= EPS and nc < cc - EPS)


def nearest_neighbour(ins, customers):
    t, rest, route, cur = ins.t, list(customers), [], 0
    while rest:
        best = rest[0]
        bv = t[cur][best + 1]
        for c in rest[1:]:
            if t[cur][c + 1] < bv:
                best, bv = c, t[cur][c + 1]
        route.append(best)
        rest.remove(best)
        cur = best + 1
    return route


def improve_route(ins, route, routing):
    """All visiting orders for at most three customers, 2-opt for longer routes."""
    n = len(route)
    if n <= 3:
        best, best_key = None, None
        for perm in itertools.permutations(route):
            key = tour_time(ins, perm) if routing == 'SDR' else edr_key(ins, perm)
            if best is None or key < best_key:
                best, best_key = perm, key
        return list(best)
    r, improved = list(route), True
    while improved:
        improved = False
        for i in range(n - 1):
            for k in range(i + 1, n):
                new = r[:i] + r[i:k + 1][::-1] + r[k + 1:]
                if better(ins, new, r, routing):
                    r, improved = new, True
    return r


def make_route(ins, customers, routing):
    return improve_route(ins, nearest_neighbour(ins, customers), routing)


# ---------------------------------------------------------------- trips
def trip_customers(unit_order, unit_size, units):
    """Distinct customers of a trip in order of first appearance and the units carried to each."""
    customers, carried = [], {}
    for u in units:
        j = unit_order[u]
        if j not in carried:
            customers.append(j)
            carried[j] = 0
        carried[j] += unit_size[u]
    return customers, carried


def run_trip(ins, start, route, carried):
    """Load from 'start', leave, unload at each customer, return; (departure, return, arrivals, fractions, distance)."""
    t, cd = ins.t, ins.cd
    frac = {c: carried[c] / ins.q[c] for c in route}
    tm = start + sum(ins.psi_y[c] * frac[c] for c in route)
    depart, cur, arrive, dist = tm, 0, {}, 0.0
    for c in route:
        tm += t[cur][c + 1]
        dist += cd[cur][c + 1]
        arrive[c] = tm
        tm += ins.psi_b[c] * frac[c]
        cur = c + 1
    return depart, tm + t[cur][0], arrive, frac, dist + cd[cur][0]


def first_free(free):
    v = 0
    for k in range(1, len(free)):
        if free[k] < free[v]:
            v = k
    return v


def shipping_units(ins, lots, completion, mode):
    """Shipping units: (order, size, ready time, sub-lot indices, sub-lot index a) lists."""
    if mode == 'order':
        J = ins.J
        lot_of = [[] for _ in range(J)]
        ready = [0.0] * J
        for x, (j, a, n) in enumerate(lots):
            lot_of[j].append(x)
            ready[j] = max(ready[j], completion[x])
        return list(range(J)), list(ins.q), ready, lot_of, [0] * J
    order = [j for j, a, n in lots]
    size = [n for j, a, n in lots]
    return order, size, list(completion), [[x] for x in range(len(lots))], [a for j, a, n in lots]


def ccva(ins, ch, units, mode, routing):
    unit_order, unit_size, unit_ready, _, unit_a = units
    if mode == 'order':
        seq = list(ch.piD)
    else:
        by_order = [[] for _ in range(ins.J)]
        for u in range(len(unit_order)):
            by_order[unit_order[u]].append(u)
        seq = []
        for j in ch.piD:
            seq += sorted(by_order[j], key=lambda u: (unit_ready[u], unit_a[u]))
    groups, cur, load = [], [], 0
    for u in seq:
        if load + unit_size[u] > ins.Q:
            groups.append(cur)
            cur, load = [], 0
        cur.append(u)
        load += unit_size[u]
    groups.append(cur)
    trips = []
    for g in groups:
        customers, carried = trip_customers(unit_order, unit_size, g)
        trips.append((max(unit_ready[u] for u in g), g, make_route(ins, customers, routing), carried))
    trips.sort(key=lambda x: x[0])                       # stable: ties keep the piD order
    free = [0.0] * ins.V
    plan = []
    for ready, g, route, carried in trips:
        v = first_free(free)
        start = max(ready, free[v])
        depart, back, arrive, frac, dist = run_trip(ins, start, route, carried)
        free[v] = back
        plan.append((v, start, depart, back, route, g, arrive, frac, dist))
    return plan


def fffdva(ins, ch, units, mode, routing):
    unit_order, unit_size, unit_ready, _, unit_a = units
    Q = ins.Q
    pos = [0] * ins.J
    for k, j in enumerate(ch.piD):
        pos[j] = k
    seq = sorted(range(len(unit_order)), key=lambda u: (unit_ready[u], pos[unit_order[u]], unit_a[u]))
    n = len(seq)
    free = [0.0] * ins.V
    plan, queue, k = [], [], 0

    def select():
        sel, load = [], 0
        for u in queue:
            if load + unit_size[u] <= Q:
                sel.append(u)
                load += unit_size[u]
        return sel, load

    while k < n or queue:
        v = first_free(free)
        if queue:
            now = max(free[v], max(unit_ready[u] for u in queue))
        else:
            now = max(free[v], unit_ready[seq[k]])
        while k < n and unit_ready[seq[k]] <= now + EPS:
            queue.append(seq[k])
            k += 1
        sel, load = select()
        while k < n and load < ch.theta * Q and load + unit_size[seq[k]] <= Q:
            now = unit_ready[seq[k]]
            while k < n and unit_ready[seq[k]] <= now + EPS:
                queue.append(seq[k])
                k += 1
            sel, load = select()
        for u in sel:
            queue.remove(u)
        customers, carried = trip_customers(unit_order, unit_size, sel)
        route = make_route(ins, customers, routing)
        depart, back, arrive, frac, dist = run_trip(ins, now, route, carried)
        free[v] = back
        plan.append((v, now, depart, back, route, sel, arrive, frac, dist))
    return plan


# ---------------------------------------------------------------- objectives
def evaluate(ins, ch, variant):
    """variant = (production, delivery, routing strategy, shipping mode). Returns (MLT, TC, sub-lots, their machines, trips)."""
    rule, strategy, routing, mode = variant
    lots, completion, cost_proc, cost_setup, machine = production(ins, ch, rule)
    units = shipping_units(ins, lots, completion, mode)
    plan = (ccva if strategy == 'CCVA' else fffdva)(ins, ch, units, mode, routing)
    mlt = distance = waiting = 0.0
    for v, start, depart, back, route, group, arrive, frac, dist in plan:
        distance += dist
        mlt = max([mlt] + [arrive[c] + ins.psi_b[c] * frac[c] for c in route])
        waiting += sum(ins.c_h * lots[x][2] * (start - completion[x]) for u in group for x in units[3][u])
    tc = cost_proc + cost_setup + ins.c_tr * (ins.S - 1) * len(lots) + ins.F * len(plan) + distance + waiting
    return mlt, tc, lots, machine, plan
