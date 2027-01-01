"""Tables of the other Excel files of the main experiment."""
import numpy as np
import pandas as pd
from scipy import stats

from data import COMBINATIONS, CONTROL, COSTS, METHODS, MODES, PARTS, SIZE, load, non_dominated
from excel_writer import box_plots, plain, wide, write_book
from statistical_analysis import GROUPS, MODE, part

MORE = 'Additional Results/'
ALL = METHODS | CONTROL
NSGA = METHODS['NSGA2']
POINTS = ['Speed-oriented', 'Balanced', 'Cost-oriented']


def algorithms(runs, methods):
    """Algorithms with runs, in the order of the files."""
    there = set(runs['Algorithm'])
    return [a for a in (f'{m} {c}' for m in methods.values() for c in COMBINATIONS) if a in there]


def side_by_side(d, index, columns):
    """One row per instance (and run), values of every algorithm: (factors, {column: table with one column per algorithm})."""
    t = d.pivot(index=index, columns='Algorithm', values=columns)
    return t.index.to_frame(index=False), {c: t[c] for c in columns}


# ---------------------------------------------------------------- single runs and solutions
def all_runs(out, runs, columns):
    sheets = {}
    for section, text, methods in (('5.4', '', METHODS), ('5.6', ' control', CONTROL)):
        for m in MODE:
            d = runs[(runs['Shipping mode'] == m) & runs['Method'].isin(methods.values())]
            if len(d):
                left, T = side_by_side(d, SIZE + ['Instance', 'Run'], columns)
                sheets[f'Sec {section} - {m}{text}'] = wide(left, [(a, [('', {c: T[c][a] for c in columns})])
                                                                   for a in algorithms(d, methods)])
    return write_book(out, 'Results of All Runs', sheets)


def solutions(out, folder, name, mode):
    """All saved solutions of a method and a shipping mode: one file per production strategy, one sheet per combination."""
    runs, points = load(folder, name)
    columns = list(points.columns[1:])
    runs = runs[runs['Shipping mode'] == mode]
    p = points.join(runs[SIZE + ['Instance', 'Run', 'Combination']], on='row', how='inner')
    p = p.assign(a=p['MLT'].round(6), b=p['TC'].round(6)).sort_values(['Combination', 'Instance', 'Run', 'a', 'b'], kind='stable')
    before = p.groupby('row')['b'].cummin().shift().where(p.duplicated('row'), np.inf)
    p['Solution'], p['Non-dominated'] = p.groupby('row').cumcount() + 1, (p['b'] < before).astype(int)
    p[columns] = p[columns].round(4)
    files = []
    for production in ('DJS', 'ECBS'):
        there = [c for c in COMBINATIONS if c.startswith(production + '-') and c in set(runs['Combination'])]
        if there:
            sheets = {c: plain(p.loc[p['Combination'] == c, SIZE + ['Instance', 'Run', 'Solution', 'Non-dominated'] + columns])
                      for c in there}
            files.append(write_book(out, f'All Solutions/{ALL[name].replace("(", "").replace("%)", "")} - {mode} - {production}', sheets,
                                    6))
    return '\n'.join(files)


# ---------------------------------------------------------------- means of the instances
def overall(out, means):
    left, T = side_by_side(means, SIZE + ['Instance', 'Shipping mode'],
                           ['MLT', 'TC', 'HV', 'RDI', 'D1R', 'NNS', 'CPU', 'Smallest MLT', 'Smallest TC'])
    order = left.sort_values(['Shipping mode'] + SIZE + ['Instance']).index
    left, T = left.loc[order].reset_index(drop=True), {c: t.iloc[order].reset_index(drop=True) for c, t in T.items()}
    first = T['MLT'].columns[0]
    low = {y: T[f'Smallest {y}'][first] for y in ('MLT', 'TC')}
    rpd = {y: T[y].div(low[y], axis=0) - 1 for y in low}
    files, measures = [], ['HV', 'RDI', 'D1R', 'NNS']

    def instances(names, columns):
        return wide(left, [('', [('Minimum', low)])] + [(a, [('RPD', {y: rpd[y][a] for y in rpd}), ('', {c: T[c][a] for c in columns})])
                                                        for a in names])
    names, control = algorithms(means, METHODS), algorithms(means, CONTROL)
    groups = [left[c] for c in ['Shipping mode'] + SIZE]
    cells = {**{f'{y} (RPD)': rpd[y].groupby(groups).mean() for y in rpd}, **{c: T[c].groupby(groups).mean() for c in measures}}
    size = cells['HV'].index.to_frame(index=False)[SIZE + ['Shipping mode']]
    best = cells['HV'][names].to_numpy().argmax(axis=1)
    order_based = left['Shipping mode'] == MODE[0]
    sheets = {
        'Sec 5.4 - Instance averages': instances(names, measures + ['CPU']),
        'Sec 5.5 - Averages by size': wide(size, [(a, [('', {c: t[a] for c, t in cells.items()})]) for a in names]),
        'Figures 5 and 7 - Box plots': box_plots(left.loc[order_based, SIZE + ['Instance']],
                                                 [(m, y, {a: T[y].loc[left['Shipping mode'] == m, a].to_numpy() for a in names})
                                                  for y in ('HV', 'RDI') for m in MODE]),
        'Sec 5.5 - Best by size': wide(size, [(a, [('', {c: np.where(best == i, t[a], np.nan) for c, t in cells.items()})])
                                              for i, a in enumerate(names) if (best == i).any()])}
    files.append(write_book(out, 'Overall Computational Results', sheets))
    files.append(write_book(out, MORE + 'Control Versions',
                            {'Sec 5.6 - Instance averages': instances(control, ['HV', 'D1R', 'NNS', 'CPU'])}))
    return '\n'.join(files)


def operators(out, runs):
    columns = [f'{s}{i}' for s in ('u', 'ok') for i in range(1, 7)]
    r = runs[runs['Method'] != NSGA]

    def sheet(d, index, order):
        left, T = side_by_side(d, order, columns)
        names = [f'{ALL[q]} {c}' for q in ('Q20', 'Q80', 'R20', 'R80') for c in COMBINATIONS]
        return wide(left[index], [(a, [(t, {f'O{i}': T[f'{s}{i}'][a] for i in range(1, 7)})
                                       for t, s in (('Uses', 'u'), ('Successful uses', 'ok'))]) for a in names])
    keys = ['Shipping mode'] + SIZE + ['Instance']
    sheets = {'Sec 4.3 - Instance averages': sheet(r.groupby(keys + ['Algorithm'])[columns].mean().reset_index(),
                                                   SIZE + ['Instance', 'Shipping mode'], keys)}
    for m in MODE:
        sheets[f'Sec 4.3 - {m}'] = sheet(r[r['Shipping mode'] == m], SIZE + ['Instance', 'Run'], SIZE + ['Instance', 'Run'])
    return write_book(out, MORE + 'Local Search Operators', sheets)


def times(out, runs):
    names = list(ALL.values())

    def table(by):
        t = runs.pivot_table(index=by, columns='Method', values='CPU', aggfunc='mean')[names]
        ratios = [(names[i], NSGA) for i in range(1, 5)] + [(ALL['Q20'], ALL['R20']), (ALL['Q80'], ALL['R80'])]
        return pd.concat([t.add_prefix('Seconds ')] + [(t[a] / t[b]).rename(f'{a} / {b}') for a, b in ratios], axis=1).reset_index()
    g = runs.groupby('Method')['CPU']
    methods = pd.DataFrame({'Runs': g.size(), 'Seconds, mean': g.mean(), 'Seconds, median': g.median(),
                            'Seconds, 95th percentile': g.quantile(0.95), 'Seconds, largest': g.max(),
                            'Hours, total': g.sum() / 3600, 'Ratio to NSGA-II': g.mean() / g.mean()[NSGA]}).loc[names].reset_index()
    size = pd.concat([table([f]).rename(columns={f: 'Level'}).assign(Factor=f) for f in SIZE])
    size.insert(0, 'Factor', size.pop('Factor'))
    return write_book(out, MORE + 'Computation Times', {
        'Table 6 - Time ratios': plain(table(['Shipping mode'])), 'Sec 5.6 - Methods': plain(methods),
        'App D.2 - Strategies': plain(table(PARTS[:2])), 'App D.2 - Problem size': plain(size)})


def deliveries(out, folder):
    """Plans of CCVA and FFFDVA in the final fronts of Q-NSGA-II (80%): mean of a front, then mean of the 24 fronts of a strategy on an instance."""
    runs, points = load(folder, 'Q80')
    columns = ['Trips', 'Vehicle fill', 'Distance cost', 'Waiting cost', 'MLT', 'TC']
    keys = ['Shipping mode'] + SIZE + ['Instance']
    t = runs[keys + ['Delivery']].join(points.groupby('row')[columns].mean()).groupby(keys + ['Delivery'])[columns].mean().unstack()
    rows = []
    for m in MODE:
        for c in columns:
            a, b = t.loc[m][c, 'CCVA'], t.loc[m][c, 'FFFDVA']
            rows.append({'Shipping mode': m, 'Indicator': c if c in ('MLT', 'TC') else c.lower(), 'CCVA': a.mean(), 'FFFDVA': b.mean(),
                         'Change': (b / a - 1).mean(),
                         'Share of instances, FFFDVA higher': (b > a).mean(), 'p': stats.wilcoxon(a, b).pvalue})
    left = t.index.to_frame(index=False)[SIZE + ['Instance', 'Shipping mode']]
    return write_book(out, MORE + 'Delivery Strategies', {
        'Sec 5.4 - Comparison': plain(pd.DataFrame(rows)), 'Sec 5.4 - Instance averages': wide(left,
                                                                                               [(d, [('', {c: t[c, d] for c in columns})])
                                                                                                for d in ('CCVA', 'FFFDVA')])})


# ---------------------------------------------------------------- Section 5.7 and Appendix D.3
def operating_modes(out, runs, points, fronts, size):
    """The plans with the smallest MLT, with the smallest TC and nearest to both (balanced) on the obtained front of every instance and shipping mode."""
    r = runs[runs['Method'].isin(METHODS.values())]
    p = points.join(r[['Shipping mode', 'Instance', 'Algorithm', 'Method', 'Combination', 'Run']], on='row', how='inner')
    rows = []
    for key, g in p.groupby(['Shipping mode', 'Instance']):
        f = fronts[key]
        q = (f - f.min(axis=0)) / np.maximum(np.ptp(f, axis=0), 1e-9)
        for name, i in zip(POINTS, (0, np.hypot(*q.T).argmin(), -1)):
            same = g[(g['MLT'] == f[i, 0]) & (g['TC'] == f[i, 1])]
            rows.append({'Point': name, 'RPD of MLT': f[i, 0] / f[0, 0] - 1, 'RPD of TC': f[i, 1] / f[-1, 1] - 1,
                         **same.sort_values(['Mean lead time', 'row'], kind='stable').iloc[0]})
    t = pd.DataFrame(rows).join(size, on='Instance')
    t['Production cost'], t['Delivery cost'] = t[COSTS[:3]].sum(axis=1), t[COSTS[3:5]].sum(axis=1)
    t['Share of production cost'], t['Share of waiting cost'] = t['Production cost'] / t['TC'], t['Waiting cost'] / t['TC']
    t['Sub-lots per order'] = t['Sub-lots'] / t['J']
    speed = t[t['Point'] == POINTS[0]].set_index(['Shipping mode', 'Instance'])
    same = pd.MultiIndex.from_frame(t[['Shipping mode', 'Instance']])
    for c in ('Mean lead time', 'Production cost', 'Delivery cost'):
        t[f'Change of {c[0].lower()}{c[1:]}'] = t[c].to_numpy() / speed[c].reindex(same).to_numpy() - 1
    change = ['Mean lead time', 'Change of mean lead time', 'Production cost', 'Change of production cost', 'Delivery cost',
              'Change of delivery cost']
    columns = ['MLT', 'TC', 'RPD of MLT', 'RPD of TC'] + change + ['Waiting cost', 'Share of production cost', 'Share of waiting cost',
                                                                   'Vehicle fill', 'Trips', 'Sub-lots per order', 'Production end']

    def three(left, d, index, names):
        """The three plans side by side; d has one row per plan and value of the index."""
        d = {k: x.set_index(index).reindex(pd.MultiIndex.from_frame(left[index])) for k, x in d.groupby('Point')}
        return [(k, [('', {c: d[k][c] for c in names})]) for k in POINTS]
    keys = ['Shipping mode'] + SIZE + ['Instance']
    left = t[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    by_instance = wide(left[SIZE + ['Instance', 'Shipping mode']], three(left, t, keys, columns + ['Sub-lots', 'Algorithm', 'Run']))
    means = pd.concat([part(t, f, v).groupby(['Shipping mode', 'Point'])[columns].mean().reset_index()
                       .assign(Instances=name, factor=i, V=v if f == 'V' else 'all') for i, (name, f, v) in enumerate(GROUPS)])
    means['factor'] = (means['factor'] + 2) // 3                                  # 0 all instances, 1 M, 2 J, 3 V
    left = means[['Shipping mode', 'factor', 'Instances']].drop_duplicates().sort_values(['factor', 'Shipping mode'], kind='stable').reset_index(drop=True)
    table = wide(left[['Instances', 'Shipping mode']], three(left, means, ['Shipping mode', 'Instances'], columns))
    fleet = means[means['factor'].isin([0, 3])]
    left = fleet[['Shipping mode', 'V', 'factor']].drop_duplicates()
    left = left.sort_values(['factor', 'Shipping mode'], ascending=[False, True], kind='stable').reset_index(drop=True)
    indicators = wide(left[['V', 'Shipping mode']],
                      three(left, fleet, ['Shipping mode', 'V'], change + ['Share of production cost', 'Sub-lots per order', 'Vehicle fill']))

    excess = {f'{100 * e:.0f}%': e for e in (0, 0.01, 0.02, 0.05, 0.1)}
    price = pd.DataFrame([{'Shipping mode': m, 'Instance': k, **{c: f[f[:, 0] <= (1 + e) * f[0, 0] + 1e-9][-1, 1] / f[-1, 1] - 1 for c, e in excess.items()}}
                          for (m, k), f in fronts.items()]).join(size, on='Instance')
    price = pd.concat([part(price, f, v).groupby('Shipping mode')[list(excess)].mean().reset_index().assign(Instances=name) for name, f, v in GROUPS])
    price = price.sort_values(['Shipping mode', 'Instances']).reset_index(drop=True)
    price_of_speed = wide(price[['Instances', 'Shipping mode']],
                          [('RPD of TC by the allowed excess of MLT', [('', {c: price[c] for c in excess})])])

    f = pd.concat({m: pd.concat({k: pd.DataFrame(fronts[m, k], columns=['MLT', 'TC'], index=range(1, len(fronts[m, k]) + 1))
                                 for k in size.index}) for m in MODE}, axis=1).rename_axis(['Instance', 'Point']).sort_index()
    left = f.index.to_frame(index=False).join(size, on='Instance')[SIZE + ['Instance', 'Point']]
    obtained = wide(left, [(m, [('', {y: f[m, y] for y in ('MLT', 'TC')})]) for m in MODE])
    return write_book(out, MORE + 'Operating Modes', {
        'Figure 10 - Obtained fronts': obtained, 'Sec 5.7 - Price of speed': price_of_speed, 'Table D1 - Operating modes': table,
        'Tables D2 and D3 - Indicators': indicators, 'App D.3 - By instance': by_instance})
