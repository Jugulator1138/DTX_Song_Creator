"""Audio helpers. Every file the app keeps is Ogg Vorbis; master.ogg is the time reference."""
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

HOP = 0.005  # analysis frame, seconds


def to_ogg(src: Path, dst: Path, quality: int = 8, extra: list | None = None) -> Path:
    """Encode any audio file to Ogg Vorbis (same rate/channels), atomically."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(src), '-map_metadata', '-1',
           *(extra or []), '-c:a', 'libvorbis', '-q:a', str(quality), '-f', 'ogg', str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)
    return dst


def tags(src: Path) -> dict:
    """Artist/title tags via ffprobe (empty dict when absent)."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags=artist,title',
                        '-of', 'default=nw=1', str(src)], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        k, _, v = line.partition('=')
        k = k.split(':')[-1].lower()
        if v.strip():
            out[k] = v.strip()
    return out


def load_mono(path: Path):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    return x.mean(axis=1), sr


def duration(path: Path) -> float:
    i = sf.info(path)
    return i.frames / i.samplerate


def rms_frames(x: np.ndarray, sr: int, hop: float = HOP) -> np.ndarray:
    h = max(1, round(sr * hop))
    n = len(x) // h
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(axis=1))


def flux(x: np.ndarray, sr: int, n_fft: int = 1024):
    """Spectral flux (sum of positive log-magnitude increases), one value per HOP."""
    h = max(1, round(sr * HOP))
    pad = np.concatenate([np.zeros(n_fft // 2, np.float32), x, np.zeros(n_fft, np.float32)])
    n = len(x) // h
    win = np.hanning(n_fft).astype(np.float32)
    out = np.zeros(n, np.float32)
    prev = None
    step = 4096
    for s in range(0, n, step):
        idx = np.arange(s, min(n, s + step))[:, None] * h + np.arange(n_fft)[None, :]
        mag = np.log1p(100 * np.abs(np.fft.rfft(pad[idx] * win, axis=1)))
        d = np.diff(mag, axis=0, prepend=mag[:1] if prev is None else prev[None, :])
        out[s:s + len(mag)] = np.maximum(0, d).sum(axis=1)
        prev = mag[-1]
    return out


def onsets(x: np.ndarray, sr: int, min_gap: float = 0.04, sensitivity: float = 1.0, min_rise_db: float = 6.0,
           floor_db: float = -35.0):
    """Attack-start times (s) and strengths.

    Candidates are peaks of spectral flux against a moving median. Each is then timed on a
    ~1 ms amplitude envelope: find the envelope peak near the candidate and the quietest
    point (valley) in the 40 ms before that peak; the attack starts where the level first
    climbs a fifth of the way from valley to peak. A candidate is kept only if it is
      - louder than floor_db below the stem's loud hits (drops noise and faint bleed),
      - at least min_rise_db above its valley, and
      - either 3 dB louder than anything in the 80 ms before its attack, or a clear
        re-attack (12 dB above its valley). This rejects ripples in a ringing decay."""
    f = flux(x, sr)
    if len(f) == 0 or f.max() <= 0:
        return np.zeros(0), np.zeros(0)
    from scipy.ndimage import median_filter
    h = max(1, round(sr * HOP))                                   # flux hop in samples (exact)
    scale = np.percentile(f, 99) + 1e-9
    norm = f / scale
    thr = median_filter(f, size=int(0.4 / HOP), mode='nearest') / scale + 0.06 / sensitivity
    pk, _ = find_peaks(norm, height=thr, distance=max(1, round(min_gap / HOP)))
    ms = max(1, sr // 1000)                                       # envelope bin in samples (~1 ms)
    n = len(x) // ms
    amp = np.abs(x[:n * ms]).reshape(n, ms).max(axis=1)          # ~1 ms peak envelope
    if n == 0:
        return np.zeros(0), np.zeros(0)
    floor = np.percentile(amp, 99.5) * 10 ** (floor_db / 20)
    span = lambda sec: max(1, round(sec * sr / ms))               # seconds -> envelope bins
    # backward peak-hold over 25 ms: rides over the waveform ripple of low drums (40-100 Hz)
    from scipy.ndimage import maximum_filter1d
    w = span(0.025)
    hold = maximum_filter1d(amp, size=w, origin=(w - 1) // 2, mode='nearest')
    times, strength, last = [], [], -1.0
    for k in pk:
        if norm[k] < thr[k]:
            continue
        c = (k * h) // ms                                         # candidate, in envelope bins
        a = max(0, c - span(0.04))
        p = a + int(np.argmax(amp[a:c + span(0.03)]))
        lo = max(0, p - span(0.04))
        v = lo + int(np.argmin(hold[lo:p + 1]))
        peak, valley = amp[p], hold[v]
        if peak < floor or 20 * np.log10(peak / max(valley, 1e-9)) < min_rise_db:
            continue
        level = valley + 0.2 * (peak - valley)
        s = v + int(np.argmax(amp[v:p + 1] >= level))
        before = amp[max(0, s - span(0.08)):max(0, s - span(0.008))]
        prev = before.max() if len(before) else 0.0
        if peak < 1.41 * prev and peak < 4.0 * valley:
            continue
        t = s * ms / sr                                           # exact: bins are ms samples long
        if t - last < min_gap:
            continue
        times.append(t); strength.append(float(norm[k])); last = t
    return np.array(times), np.array(strength)
