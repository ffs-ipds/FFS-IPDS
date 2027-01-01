"""Verification of the mixed-integer linear programming model (Section 3.2 and Appendix B of the article).

    python verification/verify_model.py            everything; the exact solution takes most of the time
    python verification/verify_model.py --quick    only the checks of the equations and of the solutions

1. Equations. equations.py, written from the text of the article, and model.py, which is solved here, must have the same constraint rows
   (five instances with 3, 4, 5, 6 and 20 orders).
2. Solutions. Solutions of the decoding procedure must satisfy all constraints, and the objective functions of the model must give the MLT and
   TC that are calculated without the model. If one rule is broken in such a solution, the model must reject it.
3. Exact solution. Pareto points of the instance with three orders are found with HiGHS and the epsilon-constraint method: MLT is minimised
   under a limit on TC, then TC at this MLT. The decisions are read from the solution and evaluated without the model. The points are compared
   with the runs of the algorithms on the same instance, which run_verification.bat (Linux: make verification) makes before with the C program.

Results: results_verification/csv and results_verification/excel/Additional Results/Model Verification.xlsx. Exact points that are already in
csv/exact_points.csv are not solved again; delete the file to repeat them."""
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from decoder import Rng, evaluate, heuristic_chromosomes, random_chromosome
from equations import compare
from instance import load_instances
from model import Checker, build, solve
from plans import evaluate_plan, plan_from_decoder, plan_from_vector, plan_to_vector

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
OUT = os.path.join(CODE, 'results_verification')
CSV = os.path.join(OUT, 'csv')
sys.path.append(os.path.join(CODE, 'analysis'))
from excel_writer import BOLD, BOTTOM, HEAD, LEFT_TEXT, TWO, WHOLE, plain, write_book  # noqa: E402

MODES = {'order': 'Order-based', 'sublot': 'Sub-lot-based'}
VARIANTS = [(p, d, r) for p in ('DJS', 'ECBS') for d in ('CCVA', 'FFFDVA') for r in ('SDR', 'EDR')]
ORDERS = (3, 4, 5, 6, 20)                        # instances of the checks
TOLERANCE = 1e-6                                 # decoded solutions
SOLVER_TOLERANCE = 1e-3                          # minutes; the solver satisfies a constraint up to 1e-6 x U


def instance(orders):
    """Instance with 3 to 6 orders of small_instances.txt, with 20 orders the first test instance of the article."""
    if orders == 20:
        return load_instances(os.path.join(CODE, '..', 'instances', 'instances.txt'), 'main')[0]
    ins = load_instances(os.path.join(HERE, 'small_instances.txt'), 'calibration')[orders - 3]
    if orders == 3:
        return ins
    seed, L_max = {4: (7, 3), 5: (8, 2), 6: (9, 5)}[orders]
    r = random.Random(seed)                      # sequence-dependent setup times, 1 to 8 minutes
    return ins.variant(L_max, [[[[float(r.randint(1, 8)) for _ in range(ins.M)] for _ in range(ins.S)] for _ in range(ins.J)]
                               for _ in range(ins.J + 1)])


# ---------------------------------------------------------------- 1. equations
def check_equations(orders, mode):
    ins = instance(orders)
    rows, same = compare(ins, mode, *build(ins, mode))
    d = pd.DataFrame(rows).assign(mode=mode, orders=orders)
    print(f'equations, {orders} orders, {MODES[mode]}: {d["rows_model"].sum():,} rows, {d["rows_equal"].sum():,} equal; '
          f'variables, bounds and objective functions {"equal" if same else "NOT EQUAL"}', flush=True)
    return d.assign(rest_equal=same)


# ---------------------------------------------------------------- 2. solutions
def broken(ins, x, plan, vec, rng):
    """One rule of a valid solution (CCVA) is broken at a time."""
    ja, s, k = rng.choice(sorted(plan['lots'])), rng.randrange(ins.S), rng.choice(sorted(plan['trips']))
    for rule, changes in (('one unit too many in a sub-lot', {x['l'][ja]: 1}),
                          ('operation starts 1 min too early', {x['B'][ja, s]: -1, x['C'][ja, s]: -1}),
                          ('loading starts 1 min too early', {x['T'][k]: -1, x['D'][k]: -1}),
                          ('MLT 1 min too small', {x['MLT']: -1}),
                          ('waiting time 1 min too small', {x['Delta'][ja]: -1})):
        v = vec.copy()
        for i, change in changes.items():
            v[i] += change
        yield rule, v


def check_solutions(orders):
    """Four rule-based and 100 (20 orders: 15) random chromosomes, decoded with all strategies in both shipping modes."""
    ins, out = instance(orders), []
    models = {m: build(ins, m) for m in MODES}
    checkers = {m: Checker(models[m][0]) for m in MODES}

    def count(mode, solution, rejected, difference=0.0):
        out.append(dict(mode=mode, solution=solution, orders=orders, rejected=bool(rejected), difference=difference))
    for mode in MODES:
        rng, choice = Rng(1), random.Random(1)
        for variant in VARIANTS:
            for ch in heuristic_chromosomes(ins) + [random_chromosome(ins, rng) for _ in range(15 if orders == 20 else 100)]:
                mlt, tc, lots, machine, trips = evaluate(ins, ch, (*variant, mode))
                plan = plan_from_decoder(ins, mode, lots, machine, trips)
                mlt2, tc2, _, times, rules = evaluate_plan(ins, mode, plan)
                for m in MODES if mode == 'order' else ['sublot']:           # order-based solutions: in both models
                    g, c_mlt, c_tc, x = models[m]
                    vec = plan_to_vector(ins, g, x, plan, times, mlt2)
                    difference = max(abs(mlt2 - mlt), abs(tc2 - tc), abs(c_mlt @ vec - mlt), abs(c_tc @ vec - tc))
                    count(m, 'decoded' if m == mode else 'decoded, order-based', rules or checkers[m].violations(vec) or difference > TOLERANCE, difference)
                    if m == mode and variant[1] == 'CCVA':
                        for rule, v in broken(ins, x, plan, vec, choice):
                            count(m, rule, checkers[m].violations(v))
    d = pd.DataFrame(out).groupby(['mode', 'solution', 'orders'], sort=False).agg(number=('rejected', 'size'), rejected=('rejected', 'sum'),
                                                                                 difference=('difference', 'max')).reset_index()
    valid = d['solution'].str.startswith('decoded')
    print(f'solutions, {orders} orders: {d.loc[valid, "number"].sum():,} decoded, {d.loc[valid, "rejected"].sum()} of them rejected; '
          f'{d.loc[~valid, "number"].sum():,} with a broken rule, {d.loc[~valid, "rejected"].sum():,} of them rejected', flush=True)
    return d


# ---------------------------------------------------------------- 3. exact solution
def exact_points(mode, equal, inner=3):
    """Pareto points of the instance with three orders; equal: only the smallest MLT with orders in one or two equal sub-lots
    (TC is not minimised at this MLT)."""
    ins = instance(3)
    g, c_mlt, c_tc, x = build(ins, mode)
    if equal:                                    # l_j2 = floor(q_j / 2) e_j2; l_j1 is the rest of the order by (3)
        for j in range(ins.J):
            g.rows.insert(0, {x['l'][j, 1]: 1.0, x['e'][j, 1]: -float(ins.q[j] // 2)})
            g.rlb.insert(0, 0.0)
            g.rub.insert(0, 0.0)
            g.tags.insert(0, 'equal')
    out = []

    def point(name, limit=np.inf, first=c_mlt, second=c_tc):
        start = time.time()
        r = [solve(g, first, eps_tc=limit)]
        if r[0].x is not None and not equal:
            best = float(first @ r[0].x) + 1e-5
            r.append(solve(g, second, **(dict(eps_tc=best) if first is c_tc else dict(eps_tc=limit, eps_mlt=best))))
        if any(a.status for a in r):
            raise SystemExit(f'{name}: {r[-1].message}')
        plan = plan_from_vector(ins, x, r[-1].x)
        mlt, tc, cost, _, rules = evaluate_plan(ins, mode, plan, SOLVER_TOLERANCE)
        out.append(dict(mode=mode, sizes='equal' if equal else 'free', point=name, MLT=mlt, TC=tc, MLT_model=c_mlt @ r[-1].x, TC_model=c_tc @ r[-1].x,
                        broken_rules='; '.join(rules) or 'none', gap=max(a.mip_gap for a in r), **{f'cost_{k}': v for k, v in cost.items()},
                        trips=len(plan['trips']), sublots=len(plan['lots']),
                        sizes_of_sublots=', '.join(f'{j + 1}.{a + 1}: {n}' for (j, a), n in sorted(plan['lots'].items())),
                        loads='; '.join(f'vehicle {v + 1}, trip {n + 1}: ' + ' '.join(f'{j + 1}.{a + 1}' for j, a in sorted(t['load']))
                                        for (v, n), t in sorted(plan['trips'].items()))))
        print(f'exact solution, {MODES[mode]}{", equal sub-lots" if equal else ""}, {name}: MLT {mlt:.3f}, TC {tc:.3f}, broken rules: {out[-1]["broken_rules"]} '
              f'({time.time() - start:.0f} s)', flush=True)
        return out[-1]

    a = point('smallest MLT')
    if not equal:
        b = point('smallest TC', first=c_tc, second=c_mlt)
        step = (a['TC_model'] - b['TC_model']) / (inner + 1)
        limit = a['TC_model'] - step
        while limit > b['TC_model'] + 0.25 * step:
            limit = min(limit, point(f'TC <= {limit:.2f}', limit)['TC_model']) - step
    return pd.DataFrame(out).sort_values('MLT')


def algorithms():
    """Points of the runs of the C program on the instance with three orders: 16 combinations x 3 methods x 3 runs in both modes."""
    P = []
    for name in ('NSGA2', 'Q20', 'Q80'):
        p = pd.read_csv(os.path.join(CSV, name + '_points.csv'))
        r = pd.read_csv(os.path.join(CSV, name + '_runs.csv'))
        if len(r) != 96:
            raise SystemExit(f'{name}_runs.csv has {len(r)} runs instead of 96; start run_verification.bat (Linux: make verification) again')
        P.append(p.merge(r[['run_id', 'mode', 'combination']], on='run_id'))
    return pd.concat(P)


def table_b2(exact, points):
    """Rows of Table B2 and below them the numbers given in the text."""
    ins, T = instance(3), {}
    for m in MODES:
        g = build(ins, m)[0]
        e, p = exact[(exact['mode'] == m) & (exact['sizes'] == 'free')], points[points['mode'] == m]
        runs = p.groupby('run_id').agg(MLT=('MLT', 'min'), TC=('TC', 'min'), combination=('combination', 'first'))
        mlt, tc = runs['MLT'].min(), runs['TC'].min()
        fast = runs[runs['MLT'] < mlt + 1e-6]
        dominated = [((p['MLT'] < a + 1e-4) & (p['TC'] < b + 1e-4) & ((p['MLT'] < a - 1e-4) | (p['TC'] < b - 1e-4))).any() for a, b in zip(e['MLT'], e['TC'])]
        T[m] = [('Number of variables', len(g.lb)), ('of these integer variables', sum(g.integer)), ('Number of constraints', len(g.rows) - 2),
                ('Smallest MLT, model (min)', e['MLT'].min()),
                ('Smallest MLT, model with equal sub-lots (min)', exact.loc[(exact['mode'] == m) & (exact['sizes'] == 'equal'), 'MLT'].min()),
                ('Smallest MLT, algorithms (min)', mlt), ('Difference in MLT from the model (%)', 100 * (mlt / e['MLT'].min() - 1)),
                ('Smallest TC, model (TL)', e['TC'].min()), ('Smallest TC, algorithms (TL)', tc), ('Difference in TC from the model (%)', 100 * (tc / e['TC'].min() - 1)),
                ('Runs of the algorithms', len(runs)), ('Runs with the smallest MLT', len(fast)), ('of these with DJS', int(fast['combination'].str.startswith('DJS').sum())),
                ('Runs with the smallest TC', int((runs['TC'] < tc + 1e-6).sum())), ('Exact Pareto points', len(e)), ('of these dominated by an algorithm', sum(dominated))]
    return [(a, b, c) for (a, b), (_, c) in zip(T['order'], T['sublot'])]


# ---------------------------------------------------------------- Excel file
def excel(equations, solutions, exact=None, table=None):
    sheets = {}
    if exact is not None:
        whole = lambda v: isinstance(v, (int, np.integer))
        sheets['Table B2 - Exact solutions'] = dict(
            rows=[[(c, HEAD + BOTTOM) for c in ('Measure', *MODES.values())]] + [[(a, LEFT_TEXT), (b, WHOLE if whole(b) else TWO), (c, WHOLE if whole(c) else TWO)] for a, b, c in table],
            widths=[48, 16, 16], freeze=(1, 0))
        names = {'mode': 'Shipping mode', 'point': 'Point', 'MLT': 'MLT', 'TC': 'TC', 'broken_rules': 'Broken rules', **{f'cost_{k}': f'{k.capitalize()} cost' for k in (
            'processing', 'setup', 'transfer', 'fixed', 'distance', 'waiting')}, 'trips': 'Trips', 'sublots': 'Sub-lots', 'sizes_of_sublots': 'Sizes of the sub-lots', 'loads': 'Sub-lots on the trips'}
        sheets['App B - Exact Pareto points'] = plain(exact.loc[exact['sizes'] == 'free', list(names)].replace({'mode': MODES}).rename(columns=names))
    s = solutions.groupby(['mode', 'solution'], sort=False).agg(number=('number', 'sum'), rejected=('rejected', 'sum'), difference=('difference', 'max')).reset_index()
    valid = s['solution'].str.startswith('decoded')
    s = pd.concat([s[valid].sort_values('solution'), s[~valid]])
    s = s.assign(accepted=s['number'] - s['rejected'], order=s['mode'].map({'order': 0, 'sublot': 1})).sort_values('order', kind='stable')
    sheets['App B - Check of solutions'] = plain(pd.DataFrame({'Model': s['mode'].map(MODES), 'Solutions': s['solution'], 'Number': s['number'], 'Accepted': s['accepted'], 'Rejected': s['rejected'],
                                                              'Largest difference of MLT or TC': s['difference'].where(s['solution'].str.startswith('decoded'))}))
    rows = ['rows_text', 'rows_model', 'rows_equal']
    e = equations.groupby(['mode', 'equation'], sort=False)[rows].sum().reset_index()
    e['number'] = e['equation'].str.rstrip("'").astype(int)
    e = pd.concat([pd.concat([d.sort_values('number'), pd.DataFrame([dict(mode=m, equation='all', **d[rows].sum())])]) for m, d in e.groupby('mode')])
    e['equation'] = e['equation'].map(lambda t: t if t == 'all' else f'({t})')
    sheets['App B - Check of equations'] = plain(e[['mode', 'equation', *rows]].replace({'mode': MODES}).rename(columns={
        'mode': 'Model', 'equation': 'Equation', 'rows_text': 'Rows, text of the article', 'rows_model': 'Rows, solved model', 'rows_equal': 'Equal rows'}))
    return write_book(os.path.join(OUT, 'excel'), 'Additional Results/Model Verification', sheets)


def main():
    quick = '--quick' in sys.argv[1:]
    os.makedirs(CSV, exist_ok=True)
    saved = os.path.join(CSV, 'exact_points.csv')
    points = None if quick else algorithms()
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [] if quick or os.path.isfile(saved) else [pool.submit(exact_points, m, e) for e in (True, False) for m in ('sublot', 'order')]
        eq = [pool.submit(check_equations, n, m) for n in reversed(ORDERS) for m in MODES]
        so = [pool.submit(check_solutions, n) for n in ORDERS[1:]]
        equations, solutions = (pd.concat([j.result() for j in reversed(a)], ignore_index=True) for a in (eq, so))
        equations.to_csv(os.path.join(CSV, 'equations.csv'), index=False)
        solutions.to_csv(os.path.join(CSV, 'solutions.csv'), index=False)
        if jobs:
            pd.concat([j.result() for j in jobs]).sort_values(['mode', 'sizes', 'MLT']).to_csv(saved, index=False)
    if quick:
        print(excel(equations, solutions))
        return
    exact = pd.read_csv(saved)
    table = table_b2(exact, points)
    for a, b, c in table:
        print(f'{a:<48}{b:>14,.2f}{c:>14,.2f}')
    print(excel(equations, solutions, exact, table))


if __name__ == '__main__':
    main()
