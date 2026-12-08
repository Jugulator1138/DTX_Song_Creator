"""Steady beat grid: one tempo octave for the whole song, consistent bar counting.

Beat This gives per-frame beat/downbeat probabilities (50 fps). Its own peak picking can
switch to counting half-beats in fast sections (106 -> 212 BPM) or skip beats in breaks.
Here the song's main beat length is chosen from the tracker's beats (by duration
covered), then a dynamic-programming beat tracker (Ellis 2007) follows the probability
curve while every beat interval stays within -25%/+33% of the local main beat. Bar starts
come from a Viterbi pass that counts beats 1..meter and only allows an odd-length bar
where the downbeat evidence clearly asks for one."""
import numpy as np

FPS = 50


def activations(master, cache):
    """Per-frame beat and downbeat probabilities, cached as .npz."""
    if cache.exists():
        z = np.load(cache)
        return z['beat'], z['downbeat']
    import soundfile as sf
    import torch
    from beat_this.inference import Audio2Frames
    x, sr = sf.read(master, dtype='float32', always_2d=True)
    b, d = Audio2Frames(checkpoint_path='final0', device='cpu')(x.mean(axis=1), sr)
    beat, down = torch.sigmoid(b).numpy(), torch.sigmoid(d).numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, beat=beat, downbeat=down)
    return beat, down


def main_period(beats):
    """Beat length (s) covering the most song time; half/double-time readings vote for it."""
    d = np.diff(np.asarray(beats, float))
    d = d[(d > 0.2) & (d < 2.0)]
    if len(d) == 0:
        return 0.5
    grid = np.linspace(np.log2(0.2), np.log2(2.0), 400)
    votes = np.zeros_like(grid)
    for v in d:  # each interval votes for itself and, at reduced weight, its octaves
        for k, w in ((0, 1.0), (1, 0.35), (-1, 0.35)):
            votes += w * v * np.exp(-0.5 * ((grid - np.log2(v) - k) / 0.04) ** 2)
    return float(2 ** grid[np.argmax(votes)])


def local_period(beats, P, n_frames):
    """Per-frame expected beat length: tracker intervals folded onto P's octave, smoothed."""
    beats = np.asarray(beats, float)
    t = np.arange(n_frames) / FPS
    if len(beats) < 3:
        return np.full(n_frames, P)
    d = np.diff(beats)
    r = np.log2(d / P)
    k = np.round(r)
    fold = np.abs(r - k) < 0.2           # only clear half/double readings are folded
    d = np.where(fold, d / 2 ** k, d)
    from scipy.ndimage import median_filter
    # ~8 bars: a passage of dotted-8th or triplet accents (ratio 3/4, 2/3) is a rhythm, not a
    # new tempo; only a sustained change moves the expected beat length
    d = median_filter(d, size=min(len(d) | 1, 33), mode='nearest')
    mid = (beats[:-1] + beats[1:]) / 2
    return np.interp(t, mid, d)


def drum_curve(onset_t, onset_s, n):
    """Drum attacks as a 0..1 curve at FPS (each hit a narrow bump, height by strength)."""
    c = np.zeros(n)
    if onset_t is None or len(onset_t) == 0:
        return c
    s = np.clip(np.asarray(onset_s, float) / (np.percentile(onset_s, 95) + 1e-9), 0, 1)
    f = np.arange(n)
    for t, v in zip(onset_t, s):
        i = int(round(t * FPS))
        lo, hi = max(0, i - 3), min(n, i + 4)
        c[lo:hi] = np.maximum(c[lo:hi], v * np.exp(-0.5 * ((f[lo:hi] - t * FPS) / 1.0) ** 2))
    return c


def track_beats(beat_act, Pt, tightness=20.0, drums=None, drum_weight=0.6):
    """Ellis DP: best beat sequence through the activation with intervals near Pt.
    Drum attacks are added to the tracker's curve so that, when the tracker is equally sure
    of every half-beat (double-time feel), the beat lands on the side the drums play."""
    n = len(beat_act)
    a = beat_act / (beat_act.max() + 1e-9)
    if drums is not None:
        a = a + drum_weight * drums[:n]
    a = a - 0.25 * a.mean()                # small cost for placing a beat on nothing
    score = a.copy()
    back = np.full(n, -1)
    for t in range(n):
        p = Pt[t] * FPS
        lo, hi = max(1, int(p * 0.85)), int(np.ceil(p * 1.18))
        if t - lo < 0:
            continue
        prev = np.arange(max(0, t - hi), t - lo + 1)
        cand = score[prev] - tightness * np.log((t - prev) / p) ** 2
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] = a[t] + cand[j]
            back[t] = prev[j]
    # end on the best-scoring frame in the last beat period
    tail = max(0, n - int(Pt[-1] * FPS * 1.18))
    t = tail + int(np.argmax(score[tail:]))
    path = [t]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    path = path[::-1]
    # extend backwards while the tracker still hears beats before the DP's first one
    first = path[0]
    p0 = Pt[first] * FPS
    while True:
        lo, hi = max(0, int(first - p0 * 1.15)), int(first - p0 * 0.87)
        if hi <= lo:
            break
        j = lo + int(np.argmax(beat_act[lo:hi + 1]))
        if beat_act[j] < 0.3:
            break
        first = j
        path.insert(0, first)
    return np.array(path) / FPS


def count_bars(beats, down_act, meter, odd_penalty=6.0):
    """Viterbi over 'position in bar'. Returns indices of beats that start a bar."""
    n = len(beats)
    idx = np.clip(np.round(np.asarray(beats) * FPS).astype(int), 0, len(down_act) - 1)
    dn = np.array([down_act[max(0, i - 2):i + 3].max() for i in idx])
    dn = np.clip(dn, 1e-3, 1 - 1e-3)
    emit = np.stack([np.log(dn)] + [np.log(1 - dn)] * (meter - 1), axis=1)   # [n, meter]
    S = np.full((n, meter), -np.inf)
    B = np.zeros((n, meter), int)
    S[0] = emit[0]
    for i in range(1, n):
        for p in range(meter):
            # normal step from p-1; or a bar ending early (any q -> 0); or an extra beat (p -> p)
            options = [(S[i - 1][(p - 1) % meter], (p - 1) % meter)]
            if p == 0:
                options += [(S[i - 1][q] - odd_penalty, q) for q in range(meter) if q != meter - 1]
            options.append((S[i - 1][p] - odd_penalty, p))
            v, q = max(options)
            S[i, p], B[i, p] = v + emit[i, p], q
    p = int(np.argmax(S[-1]))
    pos = [p]
    for i in range(n - 1, 0, -1):
        p = B[i, p]
        pos.append(p)
    pos = pos[::-1]
    return [i for i, p in enumerate(pos) if p == 0 and (i == 0 or pos[i - 1] != 0)]


def steady_grid(tracked_beats, tracked_downbeats, beat_act, down_act, onset_t=None, onset_s=None):
    P = main_period(tracked_beats)
    Pt = local_period(tracked_beats, P, len(beat_act))
    beats = track_beats(beat_act, Pt, drums=drum_curve(onset_t, onset_s, len(beat_act)))
    # meter: most common tracker bar length, counted in the new beats
    di = sorted({int(np.argmin(np.abs(beats - d))) for d in tracked_downbeats})
    counts = np.diff(di)
    counts = counts[(counts >= 2) & (counts <= 7)]
    meter = int(np.bincount(counts).argmax()) if len(counts) else 4
    starts = count_bars(beats, down_act, meter)
    return {'beats': [float(b) for b in beats], 'downbeats': [float(beats[i]) for i in starts],
            'main_bpm': 60 / P, 'meter': meter}
