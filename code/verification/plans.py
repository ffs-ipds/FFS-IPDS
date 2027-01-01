"""Plans (all decisions of a solution): evaluation with the rules of the problem, without the model and without the decoder, and the
translations decoder -> plan -> variables of the model -> plan.

A plan is a dict:
  lots    {(j, a): size}                      sub-lots used
  start   {((j, a), s): start time}           start of processing at stage s
  seq     {(s, m): [(j, a), ...]}             processing order on every machine
  trips   {(v, r): dict(route=[j, ...], load=[(j, a), ...], start=loading start)}
"""
import numpy as np

TOL = 1e-6


def evaluate_plan(ins, mode, plan, tol=TOL):
    """(MLT, TC, cost terms, times, broken rules), computed from the decisions only. A rule on times may be missed by tol minutes."""
    lots, start, seq, trips = plan['lots'], plan['start'], plan['seq'], plan['trips']
    broken, last = [], ins.S - 1

    def not_before(time, bound, message):
        if time < bound - tol:
            broken.append(message)

    for j in range(ins.J):
        sizes = [n for (i, a), n in sorted(lots.items()) if i == j]
        if sum(sizes) != ins.q[j]:
            broken.append(f'order {j}: sub-lots add up to {sum(sizes)}, not {ins.q[j]}')
        if min(sizes) < ins.l_min[j] or len(sizes) > ins.L_max:
            broken.append(f'order {j}: sub-lot size or number out of range')
    comp = {}
    c_proc = c_setup = 0.0
    for s in range(ins.S):
        if sorted(w for m in range(ins.M) for w in seq[s, m]) != sorted(lots):
            broken.append(f'stage {s}: not every sub-lot is processed exactly once')
        for m in range(ins.M):
            free, prev = 0.0, None
            for ja in seq[s, m]:
                j = ja[0]
                su = ins.setup[ins.J][j][s][m] if prev is None else (0.0 if prev == j else ins.setup[prev][j][s][m])
                b = start[ja, s]
                not_before(b, free + su, f'stage {s} machine {m}: {ja} starts before the machine is ready')
                if s > 0:
                    not_before(b, comp[ja, s - 1], f'stage {s}: {ja} starts before stage {s - 1} is finished')
                comp[ja, s] = free = b + ins.p[s][m] * lots[ja]
                prev = j
                c_proc += ins.gamma[s][m] * lots[ja]
                c_setup += ins.c_setup * su
    ready = {ja: comp[ja, last] for ja in lots}
    order_ready = {j: max(t for (i, a), t in ready.items() if i == j) for j in range(ins.J)}
    if sorted(ja for tr in trips.values() for ja in tr['load']) != sorted(lots):
        broken.append('not every sub-lot is on exactly one trip')
    delivered, back, dist, wait = {}, {}, 0.0, 0.0
    times = {}
    for (v, r) in sorted(trips):
        tr = trips[v, r]
        customers = {j for j, a in tr['load']}
        if sorted(tr['route']) != sorted(customers):
            broken.append(f'trip {(v, r)}: route and load do not match')
        if sum(lots[ja] for ja in tr['load']) > ins.Q:
            broken.append(f'trip {(v, r)}: capacity exceeded')
        if mode == 'order':
            for j in customers:
                if {ja for ja in lots if ja[0] == j} - set(tr['load']):
                    broken.append(f'order {j} is split over trips')
        T = tr['start']
        need = max([order_ready[j] for j in customers] if mode == 'order' else [ready[ja] for ja in tr['load']])
        not_before(T, need, f'trip {(v, r)} loads before its load is ready')
        not_before(T, back.get(v, 0.0), f'trip {(v, r)} loads before vehicle {v} is back')
        carried = {j: sum(lots[ja] for ja in tr['load'] if ja[0] == j) for j in customers}
        depart = T + sum(ins.psi_y[j] * carried[j] / ins.q[j] for j in customers)
        tm, cur, arrive = depart, 0, {}
        for j in tr['route']:
            tm += ins.t[cur][j + 1]
            dist += ins.cd[cur][j + 1]
            arrive[j] = tm
            tm += ins.psi_b[j] * carried[j] / ins.q[j]
            delivered[j] = max(delivered.get(j, 0.0), tm)
            cur = j + 1
        back[v] = tm + ins.t[cur][0]
        dist += ins.cd[cur][0]
        wait += sum(ins.c_h * lots[ja] * (T - ready[ja]) for ja in tr['load'])
        times[v, r] = dict(depart=depart, back=back[v], arrive=arrive)
    cost = dict(processing=c_proc, setup=c_setup, transfer=ins.c_tr * (ins.S - 1) * len(lots),
                fixed=ins.F * len(trips), distance=dist, waiting=wait)
    return max(delivered.values()), sum(cost.values()), cost, dict(comp=comp, ready=ready, order_ready=order_ready,
                                                                   trips=times), broken


def plan_from_decoder(ins, mode, lots_, machine, decoded):
    """Plan of a decoded chromosome: the sub-lots, their machines and the trips are taken from the decoder. The machine sequences and the
    start times are made again here: stage 1 in the sequence of the sub-lots, later stages first come, first served."""
    n = len(lots_)
    lots = {(j, a): size for j, a, size in lots_}
    ready, start = [0.0] * n, {}
    seq = {(s, m): [] for s in range(ins.S) for m in range(ins.M)}
    for s in range(ins.S):
        order = range(n) if s == 0 else sorted(range(n), key=lambda i: (ready[i], i))
        free, prev = [0.0] * ins.M, [None] * ins.M
        for i in order:
            j, a, size = lots_[i]
            m = machine[i][s]
            su = ins.setup[ins.J][j][s][m] if prev[m] is None else (0.0 if prev[m] == j else ins.setup[prev[m]][j][s][m])
            b = max(ready[i], free[m] + su)
            seq[s, m].append((j, a))
            start[(j, a), s] = b
            ready[i] = free[m] = b + ins.p[s][m] * size
            prev[m] = j
    count, trips = {}, {}
    for v, T, route, units in sorted((tr[0], tr[1], tr[4], tr[5]) for tr in decoded):
        r = count.get(v, 0)
        count[v] = r + 1
        trips[v, r] = dict(route=list(route), start=T, load=[lots_[i][:2] for i in range(n) if (lots_[i][0] if mode == 'order' else i) in units])
    return dict(lots=lots, start=start, seq=seq, trips=trips)


def plan_to_vector(ins, g, x, plan, times, mlt):
    """Values of the variables of the model for a plan; unused sub-lots and trips get values that the constraints allow at no cost."""
    vec = np.zeros(len(g.lb))
    sub, last = x['mode'] == 'sublot', ins.S - 1
    lots, comp = plan['lots'], times['comp']
    trip_of = {ja: k for k, tr in plan['trips'].items() for ja in tr['load']}
    for ja, n in lots.items():
        vec[x['l'][ja]], vec[x['e'][ja]] = n, 1
        for s in range(ins.S):
            vec[x['B'][ja, s]], vec[x['C'][ja, s]] = plan['start'][ja, s], comp[ja, s]
    for (s, m), order in plan['seq'].items():
        for ja in order:
            vec[x['X'][ja, s, m]], vec[x['H'][ja, s, m]] = 1, lots[ja]
        if order:
            for w, w2 in zip([0] + order, order + [0]):
                vec[x['Phi'][s, m, w, w2]] = 1
    for v in range(ins.V):                                    # unused trips: at the last return of the vehicle
        now = 0.0
        for r in range(x['R_bar']):
            k = (v, r)
            if k in plan['trips']:
                tr, tt = plan['trips'][k], times['trips'][k]
                vec[x['u'][k]] = 1
                vec[x['T'][k]], vec[x['D'][k]], vec[x['E'][k]] = tr['start'], tt['depart'], tt['back']
                now = tt['back']
                for i, h in zip([0] + [j + 1 for j in tr['route']], [j + 1 for j in tr['route']] + [0]):
                    vec[x['W'][i, h, k]] = 1
                for ja in tr['load']:
                    if sub:
                        vec[x['Z'][ja, k]], vec[x['xi'][ja, k]] = 1, lots[ja]
                for j, at in tt['arrive'].items():
                    if sub:
                        vec[x['Y'][j, k]], vec[x['A'][j, k]] = 1, at
                    else:
                        vec[x['Z'][j, k]], vec[x['A'][j]] = 1, at
            else:
                vec[x['T'][k]] = vec[x['D'][k]] = vec[x['E'][k]] = now
    if not sub:
        for j in range(ins.J):
            vec[x['O'][j]] = times['order_ready'][j]
    order_trip = {ja[0]: k for ja, k in trip_of.items()}
    for ja in x['Om']:
        T = plan['trips'][trip_of[ja] if ja in lots else order_trip[ja[0]]]['start']
        if ja in lots:
            delta = T - times['ready'][ja]
        else:                                                 # not used: (27) still links it to the trip of the order
            delta = 0.0 if sub else T
        vec[x['Delta'][ja]] = delta
        for n in range(ins.q[ja[0]].bit_length()):
            if lots.get(ja, 0) >> n & 1:
                vec[x['beta'][ja, n]], vec[x['Gamma'][ja, n]] = 1, delta
    vec[x['MLT']] = mlt
    return vec


def plan_from_vector(ins, x, vec):
    """Decisions of a solution of the model (binary variables, sizes, starts of the operations and of the loadings)."""
    on = lambda i: round(vec[i]) == 1
    sub = x['mode'] == 'sublot'
    lots = {ja: int(round(vec[x['l'][ja]])) for ja in x['Om'] if on(x['e'][ja])}
    start = {(ja, s): vec[x['B'][ja, s]] for ja in lots for s in range(ins.S)}
    seq = {}
    for s in range(ins.S):
        for m in range(ins.M):
            order, cur = [], 0
            while True:
                nxt = [w for w in [0] + x['Om'] if w != cur and on(x['Phi'][s, m, cur, w])]
                if not nxt or nxt[0] == 0:
                    break
                cur = nxt[0]
                order.append(cur)
            seq[s, m] = order
    trips = {}
    for k in x['K']:
        if on(x['u'][k]):
            route, cur = [], 0
            while True:
                h = next(h for h in range(ins.J + 1) if h != cur and on(x['W'][cur, h, k]))
                if h == 0:
                    break
                route.append(h - 1)
                cur = h
            load = [ja for ja in lots if on(x['Z'][(ja if sub else ja[0]), k])]
            trips[k] = dict(route=route, load=load, start=vec[x['T'][k]])
    return dict(lots=lots, start=start, seq=seq, trips=trips)
