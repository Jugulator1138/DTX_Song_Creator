"""Measure map: one tempo per bar, anchored on measured downbeats.

Beats and downbeats come from the Beat This tracker on the full mix (it decides the
tempo octave and where beat 1 is). Each beat is then locked to the strongest drum
attack nearby, so bar lines sit on real hits instead of model frames (20 ms).
"""
import json
from pathlib import Path

import numpy as np


def track(master: Path, cache: Path) -> dict:
    """Run Beat This once and cache {beats, downbeats} (seconds)."""
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf8'))
    import soundfile as sf
    from beat_this.inference import Audio2Beats
    x, sr = sf.read(master, dtype='float32', always_2d=True)
    beats, downs = Audio2Beats(checkpoint_path='final0', device='cpu')(x.mean(axis=1), sr)
    out = {'tracker': 'beat_this final0', 'beats': [float(b) for b in beats],
           'downbeats': [float(d) for d in downs]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding='utf8')
    return out


def dedupe_beats(beats, downbeats):
    """Drop tracker beats closer than half the median period to the previous kept beat,
    keeping whichever lies nearer the expected grid position."""
    beats = list(map(float, beats))
    if len(beats) < 3:
        return beats
    period = float(np.median(np.diff(beats)))
    out = [beats[0]]
    for b in beats[1:]:
        if b - out[-1] < 0.5 * period:
            expect = out[-2] + period if len(out) > 1 else out[-1] + period
            if abs(b - expect) < abs(out[-1] - expect):
                out[-1] = b
            continue
        out.append(b)
    return out


def refine(beats, onset_t, onset_s, window=0.06):
    """Lock beats to drum attacks. Returns refined beats and the per-beat source."""
    beats = np.asarray(beats, float)
    onset_t = np.asarray(onset_t, float)
    onset_s = np.asarray(onset_s, float)
    if len(onset_t) == 0:
        return beats.copy(), ['model'] * len(beats), 0.0
    near = np.array([onset_t[np.argmin(np.abs(onset_t - b))] - b for b in beats])
    matched = np.abs(near) < 0.06
    shift = float(np.median(near[matched])) if matched.sum() >= 4 else 0.0
    out, src = [], []
    strong = np.percentile(onset_s, 40) if len(onset_s) else 0
    for b in beats:
        c = b + shift
        m = (np.abs(onset_t - c) <= window) & (onset_s >= strong)
        if m.any():
            idx = np.flatnonzero(m)
            j = idx[np.argmax(onset_s[idx] * (1.0 - 0.6 * np.abs(onset_t[idx] - c) / window))]
            out.append(float(onset_t[j])); src.append('hit')
        else:
            out.append(float(c)); src.append('model')
    out = np.array(out)
    for i in range(1, len(out)):  # keep strictly increasing
        if out[i] <= out[i - 1] + 0.05:
            out[i] = beats[i] + shift; src[i] = 'model'
    return out, src, shift


def build(beats, downbeats, onset_t, onset_s, song_seconds, lead_in_seconds=2.0) -> dict:
    """Bars with start/end/beats/bpm, plus beat times inside each bar.

    Bar 1 starts on the first downbeat. Bars are extended past the last downbeat at the
    final tempo until the song ends (flagged 'extrapolated')."""
    beats = np.asarray(dedupe_beats(beats, downbeats), float)
    rb, src, shift = refine(beats, onset_t, onset_s)
    di = sorted({int(np.argmin(np.abs(beats - d))) for d in downbeats})
    if len(di) < 2:
        raise ValueError('Fewer than two downbeats found; cannot build a measure map.')
    counts = np.diff(di)
    meter = int(np.bincount(counts).argmax())
    # A spurious extra downbeat splits a bar into short pieces: merge each run of
    # consecutive short bars into one bar (stops once a full bar is reached). A run that
    # still comes up short is kept as a genuine short bar (e.g. 2/4) and flagged.
    merged, i = [di[0]], 0
    while i < len(counts):
        if counts[i] < meter:
            total, j = 0, i
            while j < len(counts) and counts[j] < meter and total + counts[j] <= meter:
                total += counts[j]; j += 1
            merged.append(di[j]); i = j; continue
        merged.append(di[i + 1]); i += 1
    di = merged
    bars = []
    for a, b in zip(di[:-1], di[1:]):
        hits = sum(s == 'hit' for s in src[a:b + 1])
        bars.append({'start': float(rb[a]), 'end': float(rb[b]), 'beats': int(b - a),
                     'beat_times': [float(t) for t in rb[a:b]],
                     'anchor': 'hit' if src[a] == 'hit' else 'model',
                     'locked_beats': int(hits)})
    # tail: remaining tracked beats, then constant-tempo extension to the end of the audio
    period = float(np.median(np.diff(rb[di[-2]:di[-1] + 1])))
    t = float(rb[di[-1]])
    tail = list(rb[di[-1]:])
    while t < song_seconds - 1e-6:
        bt = [t + k * period for k in range(meter)]
        for k in range(meter):
            if k < len(tail):
                bt[k] = float(tail[k])
        end = bt[-1] + period
        tail = tail[meter:]
        bars.append({'start': bt[0], 'end': end, 'beats': meter, 'beat_times': bt,
                     'anchor': 'extrapolated', 'locked_beats': 0})
        t = end
    for i, bar in enumerate(bars, 1):
        bar['n'] = i
        bar['bpm'] = bar['beats'] * 60.0 / (bar['end'] - bar['start'])
    b1 = bars[0]
    beat1 = (b1['end'] - b1['start']) / b1['beats']
    pickup = b1['start']  # seconds of audio before bar 1
    lead_beats = int(np.ceil((pickup + lead_in_seconds) / beat1 - 1e-9))
    return {'version': 2, 'meter': meter, 'tracker_shift_s': shift,
            'first_downbeat': b1['start'], 'song_seconds': song_seconds,
            'lead_in': {'beats': lead_beats, 'bpm': b1['bpm'],
                        'seconds': lead_beats * beat1, 'bgm_offset_s': lead_beats * beat1 - pickup},
            'bars': bars}


def bar_of(bars, t):
    """Index of the bar containing time t (-1 = before bar 1)."""
    starts = [b['start'] for b in bars]
    return int(np.searchsorted(starts, t, side='right')) - 1


def downbeat_hit_rate(bars, onset_t, tol=0.03):
    """Share of bars (with drums nearby) whose bar line lands within tol of an attack."""
    onset_t = np.asarray(onset_t)
    ok = total = 0
    for b in bars:
        if b['anchor'] == 'extrapolated':
            continue
        if not ((onset_t >= b['start'] - 0.5) & (onset_t <= b['end'])).any():
            continue
        total += 1
        ok += bool(np.min(np.abs(onset_t - b['start'])) <= tol)
    return ok, total
