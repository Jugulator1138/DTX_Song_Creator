"""Drum hits from DrumSep stems: one lane per stem, with tom / hi-hat splitting and bleed removal."""
from pathlib import Path

import numpy as np

import audio

STEMS = {  # stem -> (default lane, minimum gap between hits in seconds)
    'kick': ('BD', 0.05), 'snare': ('SD', 0.04), 'hh': ('HH', 0.04),
    'toms': ('HT', 0.05), 'ride': ('RD', 0.06), 'crash': ('CY', 0.12),
}


def _peak(x, sr, t, ms=30):
    a = int(t * sr)
    seg = x[a:a + int(sr * ms / 1000)]
    return float(np.abs(seg).max()) if len(seg) else 0.0


def _energy(x, sr, a, b):
    seg = x[max(0, int(a * sr)):max(0, int(b * sr))]
    return float((seg ** 2).mean()) if len(seg) else 0.0


def tom_pitch(x, sr, t, nxt):
    """Dominant frequency (Hz) of a tom hit, 50-400 Hz, from up to 150 ms of decay."""
    end = min(t + 0.15, nxt - 0.005) if nxt else t + 0.15
    seg = x[int((t + 0.005) * sr):int(end * sr)]
    if len(seg) < int(0.03 * sr):
        return None
    n = 1 << 14
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    f = np.fft.rfftfreq(n, 1 / sr)
    band = (f >= 50) & (f <= 400)
    return float(f[band][np.argmax(spec[band])])


def split_by_pitch(freqs, max_groups=3, min_sep_octave=0.25):
    """Group tom pitches. Returns labels (0 = highest) and the number of groups."""
    v = np.log2(np.asarray(freqs, float))
    best = (np.zeros(len(v), int), 1)
    for k in range(2, max_groups + 1):
        if len(v) < 2 * k:
            break
        cent = np.quantile(v, np.linspace(0.1, 0.9, k))
        for _ in range(50):
            lab = np.argmin(np.abs(v[:, None] - cent[None, :]), axis=1)
            new = np.array([v[lab == j].mean() if (lab == j).any() else cent[j] for j in range(k)])
            if np.allclose(new, cent):
                break
            cent = new
        counts = np.bincount(lab, minlength=k)
        if np.min(np.diff(np.sort(cent))) >= min_sep_octave and counts.min() >= max(2, 0.05 * len(v)):
            order = np.argsort(-cent)  # highest pitch first
            rank = np.empty(k, int); rank[order] = np.arange(k)
            best = (rank[lab], k)
    return best


def openness(x, sr, t, nxt):
    """Ring-out of a hi-hat hit: energy 60-220 ms after the attack relative to the first 40 ms."""
    if nxt is not None and nxt - t < 0.11:
        return 0.0
    end = min(t + 0.22, nxt - 0.01) if nxt else t + 0.22
    head = _energy(x, sr, t, t + 0.04)
    return _energy(x, sr, t + 0.06, end) / head if head > 0 else 0.0


def detect(stems_dir: Path, open_threshold=0.25):
    """All hits from the six DrumSep stems -> list of dicts sorted by time, plus stats."""
    raw, signals = [], {}
    for stem, (lane, gap) in STEMS.items():
        p = stems_dir / f'{stem}.ogg'
        if not p.exists():
            continue
        x, sr = audio.load_mono(p)
        signals[stem] = (x, sr)
        t, s = audio.onsets(x, sr, min_gap=gap)
        for ti, si in zip(t, s):
            level = _peak(x, sr, ti)
            before = float(np.abs(x[max(0, int((ti - 0.05) * sr)):max(0, int((ti - 0.004) * sr))]).max(initial=0.0))
            if level < 1.4 * before:   # not a new attack (decay tail, offset click, ringing)
                continue
            raw.append({'t': float(ti), 'stem': stem, 'lane': lane, 'strength': float(si), 'level': level})
    stats = {'detected': {}, 'dropped_quiet': {}, 'dropped_bleed': {}}
    ref = {}
    for stem in signals:
        lv = [h['level'] for h in raw if h['stem'] == stem]
        stats['detected'][stem] = len(lv)
        ref[stem] = float(np.percentile(lv, 90)) if lv else 1.0
    raw.sort(key=lambda h: h['t'])
    times = np.array([h['t'] for h in raw])
    kept = []
    for i, h in enumerate(raw):
        rel = 20 * np.log10(max(h['level'], 1e-9) / ref[h['stem']])
        h['rel_db'] = round(float(rel), 1)
        if rel < -26:
            stats['dropped_quiet'][h['stem']] = stats['dropped_quiet'].get(h['stem'], 0) + 1
            continue
        if rel < -12:
            lo, hi = np.searchsorted(times, h['t'] - 0.025), np.searchsorted(times, h['t'] + 0.025)
            if any(raw[j]['stem'] != h['stem'] and raw[j]['level'] >= 2 * h['level'] for j in range(lo, hi)):
                stats['dropped_bleed'][h['stem']] = stats['dropped_bleed'].get(h['stem'], 0) + 1
                continue
        h['vel'] = int(np.clip(round(127 * (h['level'] / ref[h['stem']]) ** 0.6 * 0.85), 20, 127))
        kept.append(h)
    # toms -> high / low / floor
    toms = [h for h in kept if h['stem'] == 'toms']
    if toms:
        x, sr = signals['toms']
        nxt = [toms[i + 1]['t'] if i + 1 < len(toms) else None for i in range(len(toms))]
        f = [tom_pitch(x, sr, h['t'], n) for h, n in zip(toms, nxt)]
        ok = [i for i, v in enumerate(f) if v]
        names = {1: ['HT'], 2: ['HT', 'FT'], 3: ['HT', 'LT', 'FT']}
        if ok:
            lab, k = split_by_pitch([f[i] for i in ok])
            for i, g in zip(ok, lab):
                toms[i]['lane'] = names[k][g]; toms[i]['pitch_hz'] = round(f[i], 1)
        stats['tom_groups'] = int(k) if ok else 0
    # hi-hat -> closed / open
    hh = [h for h in kept if h['stem'] == 'hh']
    if hh:
        x, sr = signals['hh']
        ratios = []
        for i, h in enumerate(hh):
            r = openness(x, sr, h['t'], hh[i + 1]['t'] if i + 1 < len(hh) else None)
            h['openness'] = round(r, 3); ratios.append(r)
            if r > open_threshold:
                h['lane'] = 'HHO'
        stats['hh_openness_pct'] = [round(float(v), 3) for v in np.percentile(ratios, [50, 90, 98])]
    stats['lanes'] = {}
    for h in kept:
        stats['lanes'][h['lane']] = stats['lanes'].get(h['lane'], 0) + 1
    return kept, stats


def onset_set(hits):
    """Times + strengths of strong hits (for locking beats)."""
    return (np.array([h['t'] for h in hits]), np.array([h['strength'] for h in hits]))
