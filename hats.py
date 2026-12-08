"""Restore hi-hat hits masked by a simultaneous kick or snare.

DrumSep's hi-hat stem still contains those hits, but the kick/snare bleed that lands on the
same instant hides the hi-hat's attack from the general onset detector. Where the chart
already shows a steady hat pattern (quarters, 8ths or 16ths in the surrounding bars), every
empty position of that pattern is checked directly on the hi-hat stem's high band (> 6 kHz,
where kick and snare bleed is weak). A hat is added only if there is a fresh attack there
that is loud compared with the surrounding hats. Sections without hats get nothing."""
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

import audio
import chart

HAT_LANES = ('HH', 'HHO')
CLASSES = {  # position class -> test on q (in beats)
    'beat': lambda q: q.denominator == 1,
    'off8': lambda q: q.denominator == 2,
    'off16': lambda q: q.denominator == 4,
}


def highband_envelope(path: Path, cutoff=6000.0):
    x, sr = audio.load_mono(path)
    y = sosfilt(butter(4, cutoff, 'highpass', fs=sr, output='sos'), x)
    ms = max(1, sr // 1000)
    n = len(y) // ms
    return np.abs(y[:n * ms]).reshape(n, ms).max(axis=1), sr / ms   # envelope, bins per second


def fill(notes, barmap, hh_stem: Path, window=2, coverage=0.5, min_db=-15.0, min_rise=1.6):
    bars = {b['n']: b for b in barmap['bars']}
    hats = [n for n in notes if n['lane'] in HAT_LANES and n['bar'] >= 1]
    by_bar = {}
    for n in hats:
        by_bar.setdefault(n['bar'], set()).add(n['q'])
    lanes_at = {}
    for n in notes:
        lanes_at.setdefault((n['bar'], n['q']), set()).add(n['lane'])
    tom_start = {}   # a fill starts at the bar's first tom hit; hats keep time before it
    for n in notes:
        if n['lane'] in ('HT', 'LT', 'FT'):
            tom_start[n['bar']] = min(tom_start.get(n['bar'], n['q']), n['q'])
    env, bps = highband_envelope(hh_stem)

    def level(t):
        i = int(t * bps)
        return float(env[max(0, i - int(0.015 * bps)):i + int(0.03 * bps)].max(initial=0.0))

    def positions(bar, cls):
        step = {'beat': Fraction(1), 'off8': Fraction(1, 2), 'off16': Fraction(1, 4)}[cls]
        out, q = [], Fraction(0)
        while q < bar['beats']:
            if CLASSES[cls](q):
                out.append(q)
            q += step
        return out

    hat_times = np.array(sorted(n['t_raw'] for n in hats)) if hats else np.zeros(0)
    added, candidates = [], 0
    for n_bar, bar in bars.items():
        if bar.get('anchor') == 'extrapolated':
            continue
        near = [bars[k] for k in range(n_bar - window, n_bar + window + 1) if k in bars]
        cov = {}
        for cls in CLASSES:
            total = sum(len(positions(b, cls)) for b in near)
            have = sum(sum(1 for q in positions(b, cls) if q in by_bar.get(b['n'], ())) for b in near)
            cov[cls] = have / total if total else 0.0
        use = set()
        if cov['off16'] >= coverage:
            use = {'beat', 'off8', 'off16'}
        elif cov['off8'] >= coverage:
            use = {'beat', 'off8'}
        elif cov['beat'] >= coverage:
            use = {'beat'}
        if not use:
            continue
        ref_notes = [n for n in hats if n_bar - window <= n['bar'] <= n_bar + window]
        if len(ref_notes) < 4:
            continue
        ref = float(np.median([level(n['t_raw']) for n in ref_notes]))
        groove_vel = int(np.median([n['vel'] for n in ref_notes]))
        # the bar itself keeps time on the hats (not a break or a fill)
        top = 'off16' if 'off16' in use else 'off8' if 'off8' in use else 'beat'
        own = [q for q in positions(bar, top) if q < tom_start.get(n_bar, bar['beats'])]
        steady_bar = bool(own) and sum(q in by_bar.get(n_bar, ()) for q in own) / len(own) >= coverage
        for cls in use:
            for q in positions(bar, cls):
                if q in by_bar.get(n_bar, ()):
                    continue
                g = chart.bar_time(bar, q)
                if len(hat_times) and np.min(np.abs(hat_times - g)) < 0.04:
                    continue
                candidates += 1
                i = int(g * bps)
                a, b = max(0, i - int(0.015 * bps)), i + int(0.045 * bps)
                seg = env[a:b]
                if not len(seg):
                    continue
                peak = float(seg.max())
                pre = float(env[max(0, i - int(0.06 * bps)):max(1, i - int(0.02 * bps))].max(initial=0.0))
                here = lanes_at.get((n_bar, q), set())
                heard = peak >= ref * 10 ** (min_db / 20) and peak >= min_rise * pre
                groove = (steady_bar and q < tom_start.get(n_bar, bar['beats']) and bool(here & {'BD', 'SD'})
                          and not (here & {'CY', 'LC', 'RD'}))
                if heard:
                    p = a + int(np.argmax(seg))
                    thr = pre + 0.3 * (peak - pre)
                    s = a + int(np.argmax(env[a:p + 1] >= thr))
                    vel = int(np.clip(round(100 * (peak / ref) ** 0.6), 30, 127))
                    added.append({'bar': n_bar, 'q': q, 'lane': 'HH', 'vel': vel, 't_raw': s / bps,
                                  't_chart': g, 'filled': 'heard'})
                elif groove:
                    added.append({'bar': n_bar, 'q': q, 'lane': 'HH', 'vel': groove_vel, 't_raw': g,
                                  't_chart': g, 'filled': 'groove'})
    out = sorted(notes + added, key=lambda n: (n['t_chart'], n['lane']))
    return out, {'filled': len(added), 'checked': candidates,
                 'heard': sum(n['filled'] == 'heard' for n in added),
                 'groove': sum(n['filled'] == 'groove' for n in added)}
