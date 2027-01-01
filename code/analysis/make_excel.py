"""Makes the Excel files from the CSV files of the program: python analysis/make_excel.py [result folder ...]

Without a folder: results, results_taguchi and results_example, if they exist. The Excel files are written to <result folder>/excel and have the
names, sheets and columns of the files of this repository. The program itself writes only the CSV files; no run is repeated here."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import other_tables as other
import statistical_analysis
import taguchi
from data import CONTROL, METHODS, MODES, SIZE, front_of, join, load_front, score
from excel_writer import plain, write_book

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = 5 * 16 * 135 * 2                         # main experiment: methods, combinations, instances, shipping modes; 3 runs each


def rdi(d, y, high_is_good):
    """Relative deviation index: 0 for the best and 100 for the worst algorithm on an instance."""
    g = d.groupby(['Shipping mode', 'Instance'])[y]
    low, high = g.transform('min'), g.transform('max')
    return 100 * (high - d[y] if high_is_good else d[y] - low) / (high - low)


def statistics(out, *data):
    return write_book(out, other.MORE + 'Statistical Analysis', {s: plain(t) for s, t in statistical_analysis.tables(*data).items()})


def main_experiment(folder, out, names, pool):
    runs, points, P = join(list(pool.map(load_front, [folder] * len(names), names)))
    jobs = [pool.submit(other.solutions, out, folder, n, m) for n in sorted(names, key=lambda n: -runs['method'].eq(n).sum())
            for m in runs.loc[runs['method'] == n, 'Shipping mode'].unique()]
    repeats = runs.groupby(['Algorithm', 'Shipping mode', 'Instance']).size()
    if len(repeats) != CELLS or (repeats != 3).any():
        print(f'{folder}: {len(runs):,} runs, the main experiment has {3 * CELLS:,}. HV, D1R, RDI and the statistics need all runs;\n'
              'only the files with the single runs (MLT, TC, NNS, CPU) and their solutions are written.', flush=True)
        return jobs + [pool.submit(other.all_runs, out, runs, ['MLT', 'TC', 'NNS', 'CPU'])]
    runs, reference = score(runs, P, ['Shipping mode', 'Instance'])
    low = runs.groupby(['Shipping mode', 'Instance'])[['MLT', 'TC']].min().add_prefix('Smallest ')
    keys = ['Shipping mode', 'Instance'] + SIZE + ['Production', 'Delivery', 'Routing', 'Crossover', 'Method', 'Combination', 'Algorithm']
    means = runs.groupby(keys)[['MLT', 'TC', 'HV', 'D1R', 'NNS', 'CPU']].mean().reset_index().join(low, on=['Shipping mode', 'Instance'])
    compared = means[means['Method'].isin(METHODS.values())]
    compared = compared.assign(RDI=rdi(compared, 'HV', True), **{'RDI (D1R)': rdi(compared, 'D1R', False)})
    size = runs.drop_duplicates('Instance').set_index('Instance')[SIZE].sort_index()
    groups = runs[runs['Method'].isin(METHODS.values())].groupby(['Shipping mode', 'Instance']).groups
    # obtained fronts: without the control versions
    fronts = {k: front_of([P[i] for i in rows]) for k, rows in groups.items()}
    return jobs + [pool.submit(f, out, *a) for f, *a in (
        (other.overall, means.join(compared['RDI'])), (other.all_runs, runs, ['MLT', 'TC', 'HV', 'D1R', 'NNS', 'CPU']),
        (other.operators, runs), (other.times, runs),
        (other.deliveries, folder), (other.operating_modes, runs, points, fronts, size),
        (statistics, runs, points, P, means, compared, reference, fronts, size))]


def make(folder, pool):
    out, there = os.path.join(folder, 'excel'), lambda n: os.path.isfile(os.path.join(folder, 'csv', n + '_runs.csv'))
    jobs, names = [], [n for n in METHODS | CONTROL if there(n)]
    if names:
        jobs += main_experiment(folder, out, names, pool)
    if all(there(n) for n in taguchi.NAMES):
        jobs.append(pool.submit(taguchi.write, out, folder))
    if not jobs:
        print(f'{folder}: no result files of the main experiment or of the complete Taguchi design')
    for j in jobs:
        print(j.result(), flush=True)


if __name__ == '__main__':
    start = time.time()
    folders = sys.argv[1:] or [f for f in ('results', 'results_taguchi', 'results_example') if os.path.isdir(os.path.join(CODE, f, 'csv'))]
    if not folders:
        raise SystemExit('No result folder found. Start run_example.bat or run_main_experiment.bat first (Linux: make example, make main).')
    try:
        with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
            for f in folders:
                make(f if sys.argv[1:] else os.path.join(CODE, f), pool)
    except PermissionError as e:
        raise SystemExit(f'Cannot write {e.filename}. Close the file in Excel and start make_excel again.')
    print(f'Excel files finished in {time.time() - start:.0f} seconds.')
