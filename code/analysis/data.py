"""Reads the result files of the program and calculates the quality indicators of Section 5.3: HV, D1R and the C metric."""
import io
import os
import re

import numpy as np
import pandas as pd

METHODS = {'NSGA2': 'NSGA-II', 'Q20': 'Q-NSGA-II (20%)', 'Q80': 'Q-NSGA-II (80%)'}
CONTROL = {'R20': 'Control (20%)', 'R80': 'Control (80%)'}
MODES = {'order': 'Order-based', 'sublot': 'Sub-lot-based'}
PARTS = ['Production', 'Delivery', 'Routing', 'Crossover']
COMBINATIONS = ['-'.join((p, d, r, c)) for p in ('DJS', 'ECBS') for d in ('CCVA', 'FFFDVA') for r in ('SDR', 'EDR') for c in ('CR1', 'CR2')]
SIZE = ['M', 'J', 'V']                           # machines per stage, orders, vehicles
COSTS = ['Processing cost', 'Setup cost', 'Transfer cost', 'Fixed trip cost', 'Distance cost', 'Waiting cost']
HEADINGS = {'instance': 'Instance', 'run': 'Run', 'mode': 'Shipping mode', 'combination': 'Combination', 'cpu_seconds': 'CPU',
            'cost_processing': COSTS[0], 'cost_setup': COSTS[1], 'cost_transfer': COSTS[2], 'cost_fixed': COSTS[3],
            'cost_distance': COSTS[4], 'cost_waiting': COSTS[5],
            'trips': 'Trips', 'sublots': 'Sub-lots', 'mean_lead_time': 'Mean lead time', 'vehicle_fill': 'Vehicle fill',
            'production_end': 'Production end'}
HV_CORNER = 1.1                                  # reference point (1.1, 1.1) of the normalised objectives


# ---------------------------------------------------------------- files
def read_rows(path, name):
    """Complete rows of a CSV file of the program. If a run was interrupted, its last row can be cut off and the next row follows in the same line."""
    with open(path, 'rb') as f:
        text = f.read()
    text = re.sub(rb'(?<!\n)(?=' + re.escape(name).encode() + rb'_(?:order|sublot)_(?:main|calibration)\d)', b'\n', text)
    return pd.read_csv(io.BytesIO(text), float_precision='round_trip').dropna().rename(columns=HEADINGS)


def load(folder, name, kind='main'):
    """Finished runs on the test instances (main) or the calibration instances and their saved solutions; column 'row' of the solutions = row of the run."""
    path = os.path.join(folder, 'csv', name)
    runs = read_rows(path + '_runs.csv', name).drop_duplicates('run_id', keep='last')
    runs = runs[runs['set'] == kind].reset_index(drop=True)
    points = read_rows(path + '_points.csv', name)
    n = points['run_id'].map(runs.set_index('run_id')['n_points'])
    # an interrupted run is written again: its last rows count
    points = points[points.groupby('run_id').cumcount(ascending=False) < n]
    if len(points) != runs['n_points'].sum():
        raise SystemExit(f'{path}_points.csv does not have all solutions of the runs in {name}_runs.csv; delete the two files and repeat these runs')
    points.insert(0, 'row', points['run_id'].map(pd.Series(runs.index, runs['run_id'])))
    runs['Shipping mode'] = runs['Shipping mode'].map(MODES)
    runs['Method'] = runs['method'].map(METHODS | CONTROL)
    runs[PARTS] = runs['Combination'].str.split('-', expand=True).to_numpy()
    runs['Algorithm'] = runs['Method'] + ' ' + runs['Combination']
    whole = ['row', 'Trips', 'Sub-lots']
    return runs, points.drop(columns='run_id').astype({c: int for c in whole}).reset_index(drop=True)


def non_dominated(points):
    """Distinct non-dominated solutions of every run, MLT increasing. MLT and TC are rounded to 6 decimals first, because equal plans can differ in the last
    digits. Of solutions with equal MLT and TC the one with the smallest mean lead time is kept."""
    p = points.assign(MLT=points['MLT'].round(6), TC=points['TC'].round(6)).sort_values(['row', 'MLT', 'TC', 'Mean lead time'],
                                                                                        kind='stable')
    before = p.groupby('row')['TC'].cummin().shift().where(p.duplicated('row'), np.inf)
    return p[p['TC'] < before]


def load_front(folder, name, kind='main'):
    runs, points = load(folder, name, kind)
    points = non_dominated(points)
    best = points.groupby('row').agg(MLT=('MLT', 'min'), TC=('TC', 'min'), NNS=('TC', 'size'))
    return runs.join(best), points


def join(parts):
    """One table of the runs, one of the non-dominated solutions and the list of the (MLT, TC) arrays of the runs."""
    n = 0
    for runs, points in parts:
        points['row'] += n
        n += len(runs)
    runs, points = (pd.concat(x, ignore_index=True) for x in zip(*parts))
    return runs, points, np.split(points[['MLT', 'TC']].to_numpy(), np.flatnonzero(points['row'].diff().fillna(0)))


# ---------------------------------------------------------------- quality indicators
def front_of(arrays):
    """Non-dominated points of several arrays, MLT increasing."""
    a = np.concatenate(arrays)
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    before = np.concatenate(([np.inf], np.minimum.accumulate(a[:, 1])[:-1]))
    return a[a[:, 1] < before]


def corners(front):
    """Smallest and largest MLT and TC of a reference front; the largest value stays above the smallest if the front has a single point."""
    low = np.array([front[0, 0], front[-1, 1]])
    return low, np.maximum([front[-1, 0], front[0, 1]], low * 1.001 + 1e-6)


def hypervolume(q):
    """Area between a normalised front and the reference point."""
    q = q[(q < HV_CORNER).all(axis=1)]
    return ((HV_CORNER - q[:, 0]) * -np.diff(q[:, 1], prepend=HV_CORNER)).sum()


def d1r(q, reference):
    """Mean distance of the points of the reference front to the front q: smallest value of the larger excess in the two objectives."""
    return np.maximum((q[:, None, :] - reference[None, :, :]).max(axis=2), 0).min(axis=0).mean()


def c_metric(a, b):
    """C(A, B): share of the points of B that a point of A dominates or equals."""
    return (a[:, None, :] <= b[None, :, :]).all(axis=2).any(axis=0).mean()


def score(runs, P, by):
    """HV and D1R of every run. The reference front of a group (for example instance and shipping mode) is made from all its runs."""
    hv, dist, table = pd.Series(0.0, runs.index), pd.Series(0.0, runs.index), []
    for key, rows in runs.groupby(by).groups.items():
        front = front_of([P[i] for i in rows])
        low, high = corners(front)
        reference = (front - low) / (high - low)
        table.append([*(key if isinstance(key, tuple) else [key]), len(front), *low, *high])
        for i in rows:
            q = (P[i] - low) / (high - low)
            hv[i], dist[i] = hypervolume(q), d1r(q, reference)
    return runs.assign(HV=hv, D1R=dist), pd.DataFrame(table, columns=by + ['Points', 'Smallest MLT', 'Smallest TC', 'Largest MLT',
                                                                           'Largest TC'])
