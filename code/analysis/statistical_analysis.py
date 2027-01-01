"""Tables of 'Statistical Analysis.xlsx' (Sections 5.4-5.7 and Appendix D.2 of the article).

Unit of every test: mean of the 3 runs of an algorithm on an instance. Tests: Friedman; two-sided Wilcoxon signed-rank test, 'p (Holm)' with the Holm
correction within a shipping mode. Ranks, RDI, ANOVA and the comparisons of the strategies use NSGA-II and Q-NSGA-II; the control versions are
only in the tables of Section 5.6 (and in every reference front)."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from data import COMBINATIONS, CONTROL, COSTS, METHODS, MODES, PARTS, SIZE, c_metric, corners, front_of, hypervolume, score

NSGA, Q20, Q80 = METHODS.values()
R20, R80 = CONTROL.values()
MODE = list(MODES.values())
PAIRS = [(NSGA, Q20), (NSGA, Q80), (Q20, Q80)]
GAIN = [(NSGA, R20), (R20, Q20), (NSGA, R80), (R80, Q80)]          # local search, learned selection
GROUPS = [('all instances', None, None)] + [(f'{f} = {v}', f, v) for f, levels in (('M', (2, 4, 8)), ('J', (20, 40, 60)), ('V', (2, 4, 8)))
                                            for v in levels]
ORDER = ['Sec 5.3 - Reference fronts', 'Table 3 - Friedman ranks', 'Sec 5.4 - Ranks (order-based)', 'Sec 5.4 - Ranks (sub-lot-based)',
         'Sec 5.4 - Best algorithm', 'Sec 5.4 - RDI',
         'Table 4 - Components', 'Figure 6 - Main effects', 'Sec 5.4 - Routing and crossover', 'Figure 8 - Size effects',
         'Table 5 - ANOVA (HV)', 'Sec 5.5 - ANOVA checks (HV)',
         'Sec 5.5 - ANOVA (D1R)', 'Sec 5.5 - ANOVA checks (D1R)', 'Figure 9 - Interactions', 'Sec 5.5 - HV by M and V',
         'Sec 5.5 - Components by size',
         'Sec 5.5 - Production by method', 'Sec 5.5 - Production by fleet', 'Sec 5.5 - Production by limit',
         'Sec 5.5 - Smallest MLT and TC', 'Sec 5.5 - Smallest MLT by size',
         'Table 6 - Methods', 'Sec 5.6 - Methods', 'Sec 5.6 - Learning', 'Sec 5.6 - Change of MLT and TC', 'App D.2 - By combination',
         'App D.2 - C metric (means)', 'App D.2 - C metric',
         'Table 7 - Shipping modes', 'Sec 5.7 - By instance', 'Sec 5.7 - Best algorithms', 'Sec 4.3 - Operator success']


# ---------------------------------------------------------------- tests
def wilcoxon(x, y):
    """p value of the differences, rounded to 12 decimals so that equal differences share their rank."""
    d = np.round(np.asarray(x, float) - np.asarray(y, float), 12)
    return float(stats.wilcoxon(d).pvalue) if d.any() else 1.0


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)), 1)
    return out


def with_holm(rows):
    return pd.DataFrame(rows).assign(**{'p (Holm)': holm([r['p'] for r in rows])})


def friedman(table, high_is_good):
    """table: instances x algorithms. Test, mean ranks, best ranked algorithm and p (Holm) of the others against it."""
    chi2, p = stats.friedmanchisquare(*table.to_numpy().T)
    ranks = table.rank(axis=1, ascending=not high_is_good).mean()
    best = ranks.idxmin()
    others = table.columns.drop(best)
    return chi2, p, ranks, best, pd.Series(holm([wilcoxon(table[best], table[a]) for a in others]), others)


def anova(d, y):
    """Three-way ANOVA M x J x V with all interactions; balanced design, one value per instance."""
    mean, n = d[y].mean(), len(d)
    ss, df = {}, {}
    for k in (1, 2, 3):
        for f in combinations(SIZE, k):
            cells = d.groupby(list(f))[y].transform('mean')
            ss[f] = ((cells - mean) ** 2).sum() - sum(ss[g] for g in ss if set(g) < set(f))
            df[f] = int(np.prod([d[c].nunique() - 1 for c in f]))
    total = ((d[y] - mean) ** 2).sum()
    error, df_error = total - sum(ss.values()), n - 1 - sum(df.values())
    rows = []
    for f in ss:
        F = ss[f] / df[f] / (error / df_error)
        rows.append({'Effect': ' x '.join(f), 'SS': ss[f], 'df': df[f], 'MS': ss[f] / df[f], 'F': F, 'p': stats.f.sf(F, df[f], df_error)})
    rows += [{'Effect': 'error', 'SS': error, 'df': df_error, 'MS': error / df_error}, {'Effect': 'total', 'SS': total, 'df': n - 1}]
    out = pd.DataFrame(rows)
    out['Eta squared'] = out['SS'] / total
    return out


# ---------------------------------------------------------------- helpers
def part(d, f, v):
    return d if f is None else d[d[f] == v]


def comparison(a, b, **ids):
    """HV of option B against option A on the same instances."""
    return {**ids, 'Number of instances': len(a), 'HV of A': a.mean(), 'HV of B': b.mean(), 'HV of B - HV of A': (b - a).mean(),
            'Change of HV': b.mean() / a.mean() - 1,
            'Share of instances, B better': (b > a).mean(), 'p': wilcoxon(b, a)}


def label(f):
    """Name of a factor in the column 'Factor'."""
    return f if f in SIZE else f.lower()


# ---------------------------------------------------------------- Section 5.4
def ranks(mean):
    S, matrix, groups, best = {}, [], [], {}
    for m in MODE:
        for name, f, v in GROUPS:
            d = part(mean[mean['Shipping mode'] == m], f, v)
            hv, dist = (d.pivot(index='Instance', columns='Algorithm', values=y) for y in ('HV', 'D1R'))
            chi, p, rank, first, against = friedman(hv, True)
            chi_d, p_d, rank_d, first_d, against_d = friedman(dist, False)
            top = rank[[first, *against.index[against >= 0.05]]].sort_values(kind='stable')
            groups.append({'Shipping mode': m, 'Instances': name, 'Friedman chi-square (HV)': chi, 'Friedman p (HV)': p,
                           'Best rank (HV)': first, 'Mean rank of the best': rank[first],
                           'Not significantly different (HV)': ', '.join(top.index),
                           'Friedman chi-square (D1R)': chi_d, 'Friedman p (D1R)': p_d, 'Best rank (D1R)': first_d,
                           'Best by HV: not significantly different by D1R': first == first_d or against_d[first] >= 0.05,
                           'Best by HV: mean rank by D1R': rank_d[first]})
            if f is None:
                t = pd.DataFrame({'Mean rank (HV)': rank, 'Mean rank (D1R)': rank_d, 'p (Holm) against the best rank': against,
                                  'Mean HV': hv.mean(), 'Mean D1R': dist.mean()})
                t = t.sort_values(['Mean rank (HV)', 'Mean rank (D1R)'], kind='stable')
                S[f'Sec 5.4 - Ranks ({m.lower()})'] = t.rename_axis('Algorithm').reset_index()
                # best NSGA-II, best Q-NSGA-II
                best[m] = [next(a for a in t.index if a.startswith(NSGA + ' ') == x) for x in (True, False)]
                matrix += [{'Shipping mode': m, 'Combination': c, **{f'Mean rank, {q}': rank[f'{q} {c}'] for q in METHODS.values()}}
                           for c in COMBINATIONS]
    S['Table 3 - Friedman ranks'], S['Sec 5.4 - Best algorithm'] = pd.DataFrame(matrix), pd.DataFrame(groups)
    return S, best


def strategies(mean):
    """RDI, comparison of the strategies and mean values of the factor levels."""
    S = {}
    g = mean.groupby(['Shipping mode'] + PARTS + ['Method', 'Algorithm'])
    t = pd.DataFrame({'Mean RDI (HV)': g['RDI'].mean(), 'Median RDI (HV)': g['RDI'].median(),
                      'First quartile of RDI (HV)': g['RDI'].quantile(0.25),
                      'Third quartile of RDI (HV)': g['RDI'].quantile(0.75), 'Mean RDI (D1R)': g['RDI (D1R)'].mean(),
                      'Median RDI (D1R)': g['RDI (D1R)'].median()})
    S['Sec 5.4 - RDI'] = t.reset_index().sort_values(['Shipping mode', 'Mean RDI (HV)'])
    components, effects, pairs, by_size, by_method = [], [], [], [], []
    for m in MODE:
        d = mean[mean['Shipping mode'] == m]
        rows = []
        for f, a, b in (('Production', 'DJS', 'ECBS'), ('Delivery', 'CCVA', 'FFFDVA'), ('Routing', 'SDR', 'EDR'),
                        ('Crossover', 'CR2', 'CR1'), ('Method', Q20, NSGA), ('Method', Q80, NSGA), ('Method', Q80, Q20)):
            t = d.groupby(['Instance', f])[['HV', 'RDI', 'RDI (D1R)']].mean().unstack()
            hv, rdi, rdi_d = t['HV'], t['RDI'], t['RDI (D1R)']
            rows.append({'Shipping mode': m, 'Factor': label(f), 'A': a, 'B': b, 'Number of instances': len(t), 'HV of A': hv[a].mean(),
                         'HV of B': hv[b].mean(),
                         'Share of instances, A better': (hv[a] > hv[b]).mean(), 'p': wilcoxon(hv[a], hv[b]), 'RDI of A': rdi[a].mean(),
                         'RDI of B': rdi[b].mean(),
                         'RDI of B - RDI of A': rdi[b].mean() - rdi[a].mean(), 'RDI of A (D1R)': rdi_d[a].mean(),
                         'RDI of B (D1R)': rdi_d[b].mean()})
        components.append(with_holm(rows))
        for f in PARTS + ['Method'] + SIZE:
            effects += [{'Shipping mode': m, 'Factor': label(f), 'Level': v, 'Mean HV': x['HV'].mean(), 'Mean D1R': x['D1R'].mean(),
                         'Mean NNS': x['NNS'].mean()} for v, x in d.groupby(f)]
        inner = PARTS + ['Method']
        for f, g in [(f, g) for f in inner for g in SIZE] + list(combinations(inner, 2)) + [('M', 'V'), ('J', 'V'), ('M', 'J')]:
            pairs += [{'Shipping mode': m, 'Factor': label(f), 'Level': v, 'Factor 2': label(g), 'Level 2': w, 'Mean HV': x['HV'].mean(),
                       'Mean D1R': x['D1R'].mean()}
                      for (v, w), x in d.groupby([f, g])]
        rows = []
        for f, a, b in (('Production', 'ECBS', 'DJS'), ('Delivery', 'FFFDVA', 'CCVA')):
            for name, g, v in GROUPS[1:]:
                t = part(d, g, v).groupby(['Instance', f])['HV'].mean().unstack()
                rows.append(comparison(t[a], t[b], **{'Shipping mode': m, 'Factor': label(f), 'Instances': name, 'A': a, 'B': b}))
        by_size.append(with_holm(rows))
        rows = []
        for f, a, b in (('Crossover', 'CR2', 'CR1'), ('Routing', 'SDR', 'EDR')):
            for q in METHODS.values():
                t = d[d['Method'] == q].groupby(['Instance', f])[['HV', 'RDI']].mean().unstack()
                rows.append({'Shipping mode': m, 'Factor': label(f), 'Method': q, 'A': a, 'B': b, 'Number of instances': len(t),
                             'RDI of B - RDI of A': (t['RDI', b] - t['RDI', a]).mean(),
                             'Share of instances, A better': (t['HV', a] > t['HV', b]).mean(), 'p': wilcoxon(t['HV', a], t['HV', b])})
        by_method.append(with_holm(rows))
    S['Table 4 - Components'], S['Figure 6 - Main effects'] = pd.concat(components), pd.DataFrame(effects)
    S['Figure 9 - Interactions'] = pd.DataFrame(pairs)
    S['Sec 5.5 - Components by size'], S['Sec 5.4 - Routing and crossover'] = pd.concat(by_size), pd.concat(by_method)
    return S


# ---------------------------------------------------------------- Section 5.5
def problem_size(mean, best):
    S = {}
    for y in ('HV', 'D1R'):
        tables, checks = [], []
        for m in MODE:
            d = mean[mean['Shipping mode'] == m]
            for name, t in ((f'best NSGA-II ({best[m][0]})', d[d['Algorithm'] == best[m][0]]),
                            (f'best Q-NSGA-II ({best[m][1]})', d[d['Algorithm'] == best[m][1]]),
                            ('mean of the algorithms', d.groupby(['Instance'] + SIZE)[y].mean().reset_index())):
                a = anova(t, y)
                a['p (ranks)'] = anova(t.assign(rank=t[y].rank()), 'rank')['p']
                a.insert(0, 'Shipping mode', m)
                a.insert(1, 'Response', name)
                tables.append(a)
                cells = [c.to_numpy() for _, c in t.groupby(SIZE)[y]]
                checks.append({'Shipping mode': m, 'Response': name, 'Measure': y,
                               'p (Levene)': stats.levene(*cells, center='median').pvalue,
                               'p (Shapiro)': stats.shapiro(np.concatenate([c - c.mean() for c in cells])).pvalue})
        S['Table 5 - ANOVA (HV)' if y == 'HV' else 'Sec 5.5 - ANOVA (D1R)'] = pd.concat(tables)
        S[f'Sec 5.5 - ANOVA checks ({y})'] = pd.DataFrame(checks)
    effects, cells, methods = [], [], []
    for m in MODE:
        d = mean[mean['Shipping mode'] == m]
        for kind, a in zip(('NSGA-II', 'Q-NSGA-II'), best[m]):
            t = d[d['Algorithm'] == a]
            effects += [{'Shipping mode': m, 'Algorithm': a, 'Factor': f, 'Level': v, 'Number of instances': len(x),
                         'Mean HV': x['HV'].mean(), 'Mean D1R': x['D1R'].mean()}
                        for f in SIZE for v, x in t.groupby(f)]
            cells += [{'Shipping mode': m, 'Method': kind, 'Algorithm': a, 'M': M, 'V': V, 'Number of instances': len(x),
                       'Mean HV': x['HV'].mean()} for (M, V), x in t.groupby(['M', 'V'])]
        rows = []
        for q in METHODS.values():
            for name, f, v in GROUPS[:1] + GROUPS[-3:]:
                t = part(d[(d['Delivery'] == 'CCVA') & (d['Method'] == q)], f, v).groupby(['Instance', 'Production'])['HV'].mean().unstack()
                rows.append(comparison(t['ECBS'], t['DJS'], **{'Shipping mode': m, 'Method': q, 'Instances': name, 'A': 'ECBS',
                                                               'B': 'DJS'}))
        methods.append(with_holm(rows))
    S['Figure 8 - Size effects'], S['Sec 5.5 - HV by M and V'] = pd.DataFrame(effects), pd.DataFrame(cells)
    S['Sec 5.5 - Production by method'] = pd.concat(methods)
    return S


def smallest_values(runs, points, fronts):
    """Which strategies find the smallest MLT and TC; cheapest plans of DJS and ECBS (Q-NSGA-II (80%), CCVA) up to a limit of the MLT."""
    S, rows, by_size = {}, [], []
    names = [f'{p}-{d}' for p in ('DJS', 'ECBS') for d in ('CCVA', 'FFFDVA')]
    r = runs[runs['Method'].isin(METHODS.values())]
    r = r.assign(pair=r['Production'] + '-' + r['Delivery'])
    for m in MODE:
        d = r[r['Shipping mode'] == m]
        for y, i in (('MLT', 0), ('TC', 1)):
            low = d['Instance'].map({k: fronts[m, k][-i, i] for k in d['Instance'].unique()})
            hit = d[d[y] == low].drop_duplicates(['pair', 'Instance'])                       # equal values count for every pair
            n = hit['pair'].value_counts()
            rows += [{'Shipping mode': m, 'Objective': y, 'Production and delivery': p, 'Number of instances': n.get(p, 0)} for p in names]
            if y == 'MLT':
                n = hit.groupby(['M', 'V'])['pair'].value_counts()
                by_size += [{'Shipping mode': m, 'M': M, 'V': V, 'Number of instances': k, **{p: n.get((M, V, p), 0) for p in names}}
                            for (M, V), k in d.groupby(['M', 'V'])['Instance'].nunique().items()]
    S['Sec 5.5 - Smallest MLT and TC'], S['Sec 5.5 - Smallest MLT by size'] = pd.DataFrame(rows), pd.DataFrame(by_size)

    r = r[(r['Delivery'] == 'CCVA') & (r['Method'] == Q80)]
    p = points.join(r[['Shipping mode', 'Instance', 'V', 'Production']], on='row', how='inner')
    low = p[['Shipping mode', 'Instance']].apply(tuple, axis=1).map({k: f[0, 0] for k, f in fronts.items()})
    fleet, limits = [], []
    for limit in (1.2, 1.3, 1.5, 2.0):
        z = p[p['MLT'] <= limit * low]
        z = z.loc[z.groupby('row')['TC'].idxmin()]                                            # cheapest plan of every run
        columns = ['TC'] + COSTS + ['MLT', 'Production end']
        t = z.groupby(['Shipping mode', 'V', 'Instance', 'Production'])[columns].mean().unstack().dropna()
        for (m, v), g in t.groupby(level=['Shipping mode', 'V']):
            a, b = g['TC', 'DJS'], g['TC', 'ECBS']
            limits.append({'Shipping mode': m, 'V': v, 'MLT limit / smallest MLT': limit, 'Number of instances': len(g),
                           'TC (DJS)': a.mean(), 'TC (ECBS)': b.mean(),
                           'Change of TC': (a / b - 1).mean(), 'p': wilcoxon(a, b)})
            if limit == 1.2:
                p_values = {f'p ({y[0].lower() + y[1:] if y in COSTS else y})': wilcoxon(g[y, 'ECBS'], g[y, 'DJS'])
                            for y in ('TC', 'MLT', 'Waiting cost')}
                fleet += [{'Shipping mode': m, 'V': v, 'Production': u, 'Number of instances': len(g),
                           **{y: g[y, u].mean() for y in columns}, **p_values} for u in ('DJS', 'ECBS')]
    S['Sec 5.5 - Production by fleet'], S['Sec 5.5 - Production by limit'] = pd.DataFrame(fleet), pd.DataFrame(limits)
    return S


# ---------------------------------------------------------------- Section 5.6 and Appendix D.2
def methods(all_means, runs, P):
    S = {}
    for sheet, pairs in (('Sec 5.6 - Methods', PAIRS), ('Sec 5.6 - Learning', GAIN)):
        blocks = []
        for m in MODE:
            rows = []
            for name, f, v in GROUPS:
                t = part(all_means[all_means['Shipping mode'] == m], f,
                         v).groupby(['Instance', 'Method'])[['HV', 'D1R', 'NNS']].mean().unstack()
                for a, b in pairs:
                    d, n = t['D1R'], t['NNS']
                    rows.append({**comparison(t['HV'][a], t['HV'][b], **{'Shipping mode': m, 'Instances': name, 'A': a, 'B': b}),
                                 'D1R of A': d[a].mean(), 'D1R of B': d[b].mean(),
                                 'p (D1R)': wilcoxon(d[a], d[b]), 'NNS of A': n[a].mean(), 'NNS of B': n[b].mean()})
            blocks.append(with_holm(rows))
        S[sheet] = pd.concat(blocks, ignore_index=True)

    row = pd.Series(runs.index, pd.MultiIndex.from_frame(runs[['Shipping mode', 'Algorithm', 'Instance', 'Run']])).to_dict()
    instances, repeats = sorted(runs['Instance'].unique()), sorted(runs['Run'].unique())
    by_combination, c_values = [], []
    for m in MODE:
        rows, c_rows = [], []
        for c in COMBINATIONS:
            t = all_means[(all_means['Shipping mode'] == m) & (all_means['Combination'] == c)].pivot(index='Instance', columns='Method',
                                                                                                     values='HV')
            rows += [comparison(t[a], t[b], **{'Shipping mode': m, 'Combination': c, 'A': a, 'B': b}) for a, b in PAIRS + GAIN]
            for a, b in PAIRS:
                v = np.array([[(c_metric(x, y), c_metric(y, x)) for x, y in ((P[row[m, f'{a} {c}', k, r]], P[row[m, f'{b} {c}', k, r]])
                                                                             for r in repeats)] for k in instances]).mean(axis=1)
                c_rows.append({'Shipping mode': m, 'Combination': c, 'A': a, 'B': b, 'Number of instances': len(v),
                               'C(A, B)': v[:, 0].mean(), 'C(B, A)': v[:, 1].mean(), 'p': wilcoxon(v[:, 0], v[:, 1])})
        by_combination.append(with_holm(rows))
        c_values.append(with_holm(c_rows))
    S['App D.2 - By combination'], c = pd.concat(by_combination), pd.concat(c_values)
    S['App D.2 - C metric'] = c
    significant, higher = c['p (Holm)'] < 0.05, c['C(A, B)'] > c['C(B, A)']
    c = c.assign(**{'B significantly better': significant & ~higher, 'A significantly better': significant & higher, 'Combinations': 1})
    S['App D.2 - C metric (means)'] = c.groupby(['Shipping mode', 'A', 'B'], sort=False).agg(
        {'Combinations': 'sum', 'C(A, B)': 'mean', 'C(B, A)': 'mean', 'B significantly better': 'sum',
         'A significantly better': 'sum'}).reset_index()

    gain, learning = (S[s][(S[s]['Instances'] == 'all instances') & (S[s]['A'] == NSGA)].set_index(['Shipping mode', 'B'])
                      for s in ('Sec 5.6 - Methods', 'Sec 5.6 - Learning'))
    time, rows = runs.groupby(['Shipping mode', 'Method'])['CPU'].mean(), []
    for m in MODE:
        x = gain.loc[(m, Q20)]
        rows.append({'Shipping mode': m, 'Method': NSGA, 'HV': x['HV of A'], 'D1R': x['D1R of A'], 'NNS': x['NNS of A'],
                     'Increase of HV': np.nan, 'Share of learned selection': np.nan, 'Time ratio': 1.0})
        for control, method in ((R20, Q20), (R80, Q80)):
            for q, t in ((control, learning), (method, gain)):
                x, y = t.loc[(m, q)], 'HV of B - HV of A'
                rows.append({'Shipping mode': m, 'Method': q, 'HV': x['HV of B'], 'D1R': x['D1R of B'], 'NNS': x['NNS of B'],
                             'Increase of HV': x['Change of HV'],
                             'Share of learned selection': 1 - learning.loc[(m, control), y] / x[y] if q == method else np.nan,
                             'Time ratio': time[m, q] / time[m, NSGA]})
    S['Table 6 - Methods'] = pd.DataFrame(rows)
    return S


def changes(runs):
    """Smallest MLT and TC of a run (instance means): change from option A to option B."""
    r, rows = runs[runs['Method'].isin(METHODS.values())], []

    def add(a, b, mode, method, name, A, B):
        a, b = (t.groupby('Instance')[['MLT', 'TC']].mean() for t in (a, b))
        rows.append({'Shipping mode': mode, 'Method': method, 'Instances': name, 'A': A, 'B': B, 'Number of instances': len(a),
                     'Change of MLT': (b['MLT'] / a['MLT'] - 1).mean(),
                     'p (MLT)': wilcoxon(b['MLT'], a['MLT']), 'Change of TC': (b['TC'] / a['TC'] - 1).mean(),
                     'p (TC)': wilcoxon(b['TC'], a['TC'])})
    for m in MODE:
        by_method = dict(list(r[r['Shipping mode'] == m].groupby('Method')))
        for q in (Q20, Q80):
            add(by_method[NSGA], by_method[q], m, '', 'all instances', NSGA, q)
        for name, f, v in GROUPS:
            d = part(by_method[Q80], f, v)
            c = d[d['Delivery'] == 'CCVA']
            add(c, d[d['Delivery'] == 'FFFDVA'], m, Q80, name, 'CCVA', 'FFFDVA')
            add(c[c['Production'] == 'DJS'], c[c['Production'] == 'ECBS'], m, Q80, name, 'DJS-CCVA', 'ECBS-CCVA')
        d = by_method[Q80][lambda t: (t['Production'] == 'ECBS') & (t['M'] == 2) & (t['V'] == 8)]
        add(d[d['Delivery'] == 'CCVA'], d[d['Delivery'] == 'FFFDVA'], m, Q80, 'M = 2, V = 8', 'ECBS-CCVA', 'ECBS-FFFDVA')
    for q in METHODS.values():
        d = r[r['Method'] == q]
        add(*(d[d['Shipping mode'] == m] for m in MODE), '', q, 'all instances', *MODE)
    return {'Sec 5.6 - Change of MLT and TC': pd.DataFrame(rows)}


def operator_success(runs):
    rows, r = [], runs.assign(success=runs[[f'ok{i}' for i in range(1, 7)]].sum(axis=1))
    for m in MODE:
        for d in ('CCVA', 'FFFDVA'):
            for q in (Q20, Q80, R20, R80):
                g = r[(r['Shipping mode'] == m) & (r['Delivery'] == d) & (r['Method'] == q)]
                uses = [g[f'u{i}'].sum() for i in range(1, 7)]
                rows.append({'Shipping mode': m, 'Delivery': d, 'Method': q, 'Share of successful uses': g['success'].sum() / sum(uses),
                             **{f'Share of O{i}': u / sum(uses) for i, u in enumerate(uses, 1)}})
    return {'Sec 4.3 - Operator success': pd.DataFrame(rows)}


# ---------------------------------------------------------------- Section 5.7
def shipping_modes(runs, P, fronts, size, best):
    """Obtained fronts of the two shipping modes with a common normalisation; best algorithms with a common reference front."""
    a, b = (f'({m.lower()})' for m in MODE)
    ab, ba = (f'C({x.lower()}, {y.lower()})' for x, y in (MODE[::-1], MODE))
    rows = []
    for k in size.index:
        A, B = fronts[MODE[0], k], fronts[MODE[1], k]
        low, high = corners(front_of([A, B]))
        rows.append({'Instance': k, f'HV {a}': hypervolume((A - low) / (high - low)), f'HV {b}': hypervolume((B - low) / (high - low)),
                     ab: c_metric(B, A), ba: c_metric(A, B),
                     f'MLT {a}': A[0, 0], f'MLT {b}': B[0, 0], f'TC {a}': A[-1, 1], f'TC {b}': B[-1, 1]})
    t = pd.DataFrame(rows).join(size, on='Instance')
    for y in ('MLT', 'TC'):
        t[f'Change of {y}'] = t[f'{y} {b}'] / t[f'{y} {a}'] - 1
    rows = []
    for name, f, v in GROUPS:
        g = part(t, f, v)
        rows.append({'Instances': name, 'Number of instances': len(g), f'HV {a}': g[f'HV {a}'].mean(), f'HV {b}': g[f'HV {b}'].mean(),
                     'Share of instances, sub-lot-based better': (g[f'HV {b}'] > g[f'HV {a}']).mean(),
                     'p': wilcoxon(g[f'HV {b}'], g[f'HV {a}']),
                     'Change of MLT': g['Change of MLT'].mean(), 'p (MLT)': wilcoxon(g[f'MLT {b}'], g[f'MLT {a}']),
                     'Change of TC': g['Change of TC'].mean(),
                     'p (TC)': wilcoxon(g[f'TC {b}'], g[f'TC {a}']), ab: g[ab].mean(), ba: g[ba].mean()})
    common, _ = score(runs[runs['Method'].isin(METHODS.values())], P, ['Instance'])
    x, y = (common[(common['Shipping mode'] == m) & (common['Algorithm'] == best[m])].groupby('Instance')[['HV', 'D1R']].mean()
            for m in MODE)
    last = [{'Measure': c, f'Algorithm {a}': best[MODE[0]], f'Algorithm {b}': best[MODE[1]], MODE[0]: x[c].mean(), MODE[1]: y[c].mean(),
             'Number of instances': len(x), 'p': wilcoxon(x[c], y[c])}
            for c in ('HV', 'D1R')]
    return {'Table 7 - Shipping modes': pd.DataFrame(rows), 'Sec 5.7 - By instance': t, 'Sec 5.7 - Best algorithms': pd.DataFrame(last)}


def tables(runs, points, P, all_means, mean, reference, fronts, size):
    """{sheet: table} in the order of the file."""
    S, best = ranks(mean)
    winners = S['Sec 5.4 - Best algorithm'].drop_duplicates('Shipping mode').set_index('Shipping mode')['Best rank (HV)']
    S |= strategies(mean) | problem_size(mean, best) | smallest_values(runs, points, fronts)
    S |= methods(all_means, runs, P) | changes(runs) | operator_success(runs) | shipping_modes(runs, P, fronts, size, winners)
    S['Sec 5.3 - Reference fronts'] = reference
    return {s: S[s] for s in ORDER}
