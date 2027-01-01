"""Tables of 'Taguchi Design.xlsx' (Section 5.2 and Appendix D.1): L9 design for the population size N, the generations G and the mutation probability p_mut.

HV and D1R of a run: reference front made from all runs of the design on the same instance and shipping mode. Response of a setting: signal-to-noise ratio of
D1R (small is good); for HV the same ratio (large is good), or the mean if a run has HV = 0. The fourth column of the design is the error of the ANOVA."""
import numpy as np
import pandas as pd
from scipy import stats

from data import METHODS, MODES, SIZE, front_of, join, load_front, score
from excel_writer import plain, wide, write_book
from other_tables import MORE

NAMES = [f't{i}_{m}' for i in range(1, 10) for m in ('NSGA2', 'Q20')]
L9 = np.array([(1, 1, 1, 1), (1, 2, 2, 2), (1, 3, 3, 3), (2, 1, 2, 3), (2, 2, 3, 1), (2, 3, 1, 2), (3, 1, 3, 2), (3, 2, 1, 3),
               (3, 3, 2, 1)])
FACTORS = ['N', 'G', 'p_mut']


def anova(response):
    squares = [3 * sum((response[L9[:, j] == v].mean() - response.mean()) ** 2 for v in (1, 2, 3)) for j in range(4)]
    error = squares[3] / 2
    rows = [{'Factor': f, 'SS': s, 'df': 2, 'MS': s / 2, 'F': s / 2 / error, 'p': stats.f.sf(s / 2 / error, 2, 2)}
            for f, s in zip(FACTORS, squares)]
    return pd.DataFrame(rows + [{'Factor': 'error (column 4)', 'SS': squares[3], 'df': 2, 'MS': error}])


def write(out, folder):
    parts = []
    for name in NAMES:
        runs, points = load_front(folder, name, 'calibration')
        values = runs['settings'].str.extract(r'N=(\S+) G=(\S+) p_mut=(\S+)').astype(float)
        runs[FACTORS] = values.astype({0: int, 1: int})
        parts.append((runs.assign(Row=int(name[1])), points))
    runs, _, P = join(parts)
    if len(runs) < 2916:
        return f'{folder}: {len(runs)} of the 2,916 runs of the Taguchi design are finished; the Excel file needs all of them'
    runs, _ = score(runs, P, ['Instance', 'Shipping mode'])
    g = runs.groupby('Row')
    settings = g[FACTORS].first()
    hv = g['HV'].mean() if (runs['HV'] <= 0).any() else -10 * np.log10((1 / runs['HV'] ** 2).groupby(runs['Row']).mean())
    noise = -10 * np.log10((runs['D1R'] ** 2).groupby(runs['Row']).mean())
    tests, levels = {}, {}
    for y, response in (('HV', hv.to_numpy()), ('D1R', noise.to_numpy())):
        tests[y] = anova(response)
        levels[y] = pd.DataFrame([{'Factor': f, 'Level': v, 'Value': settings[f][L9[:, j] == v].iloc[0],
                                   'Mean': response[L9[:, j] == v].mean()} for j, f in enumerate(FACTORS) for v in (1, 2, 3)])
    choice = []
    for f in FACTORS:
        best = {y: t[t['Factor'] == f].set_index('Value')['Mean'].idxmax() for y, t in levels.items()}
        p = tests['HV'].set_index('Factor')['p'][f]
        lowest = levels['HV'].loc[levels['HV']['Factor'] == f, 'Value'].iloc[0]
        choice.append({'Factor': f, 'p (HV)': p, 'Significant': p < 0.05, 'Best level (HV)': best['HV'], 'Best level (D1R)': best['D1R'],
                       'Same level by D1R': best['HV'] == best['D1R'],
                       # N and G: the lowest level if the factor is not significant
                       'Chosen': best['HV'] if p < 0.05 or f == 'p_mut' else lowest})
    design = settings.reset_index().assign(Runs=g.size().to_numpy(), **{'Mean HV': g['HV'].mean().to_numpy(),
                                                                        'Response (HV)': hv.to_numpy(),
                                                                        'Mean D1R': g['D1R'].mean().to_numpy(),
                                                                        'S/N (D1R)': noise.to_numpy()})

    def side_by_side(index):
        t = runs.groupby(['Shipping mode'] + index + ['Row', 'Method'])[['HV', 'D1R']].mean().unstack(['Row', 'Method'])
        left = t.index.to_frame(index=False)[SIZE + ['Instance', 'Shipping mode'] + index[4:]]
        return wide(left, [(f'N = {s.N:.0f}, G = {s.G:.0f}, p_mut = {s.p_mut:g}',
                            [(METHODS[m], {y: t[y, i, METHODS[m]] for y in ('HV', 'D1R')}) for m in ('NSGA2', 'Q20')])
                            for i, s in settings.iterrows()])
    fronts = {m: {} for m in MODES.values()}
    for (k, m), rows in runs.groupby(['Instance', 'Shipping mode']).groups.items():
        f = front_of([P[i] for i in rows])
        fronts[m][k] = pd.DataFrame(f, columns=['MLT', 'TC'], index=range(1, len(f) + 1))
    f = pd.concat({m: pd.concat(x) for m, x in fronts.items()}, axis=1).rename_axis(['Instance', 'Point']).sort_index()
    return write_book(out, MORE + 'Taguchi Design', {
        'Figure 4 - Level means (HV)': plain(levels['HV']), 'Figure 4 - Level means (D1R)': plain(levels['D1R']),
        'Sec 5.2 - Chosen values': plain(pd.DataFrame(choice)),
        'App D.1 - L9 design': plain(design), 'App D.1 - ANOVA (HV)': plain(tests['HV']), 'App D.1 - ANOVA (D1R)': plain(tests['D1R']),
        'App D.1 - Instance averages': side_by_side(SIZE + ['Instance']), 'App D.1 - All runs': side_by_side(SIZE + ['Instance', 'Run']),
        'App D.1 - Reference fronts': wide(f.index.to_frame(index=False),
                                           [(m, [('', {y: f[m, y] for y in ('MLT', 'TC')})]) for m in MODES.values()])})
