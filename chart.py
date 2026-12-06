"""Place hits on a musical grid inside their own bar.

Each beat picks the simplest subdivision that fits its hits (quarter, 8th, 16th,
8th triplet, 16th triplet, 32nd, 32nd triplet). Positions are measured against the
locked beat times, so a pushed or dragged beat still snaps to the right subdivision."""
from fractions import Fraction

import numpy as np

GRIDS = (1, 2, 4, 3, 6, 8, 12)
PENALTY = {1: 0.0, 2: 0.0015, 4: 0.003, 3: 0.006, 6: 0.008, 8: 0.009, 12: 0.012}  # seconds per hit


def with_pickup(barmap):
    """Bars plus a virtual bar 0 covering audio before bar 1, gridded backwards from bar 1."""
    bars = barmap['bars']
    b1 = bars[0]
    p1 = (b1['end'] - b1['start']) / b1['beats']
    lp = int(np.ceil(b1['start'] / p1 - 1e-9))
    if lp <= 0:
        return list(bars)
    start = b1['start'] - lp * p1
    v = {'n': 0, 'start': start, 'end': b1['start'], 'beats': lp,
         'beat_times': [start + k * p1 for k in range(lp)], 'bpm': 60 / p1, 'anchor': 'pickup'}
    return [v] + list(bars)


def bar_time(bar, q):
    return bar['start'] + float(q) * (bar['end'] - bar['start']) / bar['beats']


def quantize(hits, barmap):
    B = with_pickup(barmap)
    starts = np.array([b['start'] for b in B])
    groups = {}
    for h in hits:
        i = max(0, int(np.searchsorted(starts, h['t'], side='right')) - 1)
        b = B[i]
        if h['t'] >= b['end'] + 0.5 * (b['end'] - b['start']) / b['beats']:
            continue  # past the end of the map
        bt = b['beat_times']
        k = max(0, int(np.searchsorted(bt, h['t'], side='right')) - 1)
        nxt = bt[k + 1] if k + 1 < len(bt) else b['end']
        length = nxt - bt[k]
        groups.setdefault((i, k), []).append((h, (h['t'] - bt[k]) / length, length))
    best_notes, grid_use = {}, {}
    for (i, k), items in groups.items():
        cost = {D: sum(abs(f - round(f * D) / D) * L for _, f, L in items) + PENALTY[D] * len(items) for D in GRIDS}
        D = min(cost, key=cost.get)
        grid_use[D] = grid_use.get(D, 0) + 1
        for h, f, _ in items:
            bi, q = i, Fraction(k) + Fraction(round(f * D), D)
            while bi < len(B) and q >= B[bi]['beats']:
                q -= B[bi]['beats']; bi += 1
            if bi >= len(B):
                continue
            b = B[bi]
            key = (b['n'], q, h['lane'])
            note = {'bar': b['n'], 'q': q, 'lane': h['lane'], 'vel': h['vel'], 't_raw': h['t'], 't_chart': bar_time(b, q)}
            if key not in best_notes or best_notes[key]['vel'] < note['vel']:
                best_notes[key] = note
    notes = sorted(best_notes.values(), key=lambda n: (n['t_chart'], n['lane']))
    err = np.array([abs(n['t_chart'] - n['t_raw']) * 1000 for n in notes]) if notes else np.zeros(1)
    stats = {'notes': len(notes), 'merged_duplicates': len(hits) - len(notes),
             'grid_error_ms': {'median': round(float(np.median(err)), 1), 'p95': round(float(np.percentile(err, 95)), 1),
                               'max': round(float(err.max()), 1)},
             'beats_by_grid': {str(k): v for k, v in sorted(grid_use.items())}}
    return notes, stats


def to_json(notes):
    return [{**n, 'q': f'{n["q"].numerator}/{n["q"].denominator}'} for n in notes]
