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


def onsets(x: np.ndarray, sr: int, min_gap: float = 0.04, sensitivity: float = 1.0):
    """Attack times (s) and strengths. Peak-picks spectral flux against a moving median,
    then refines each time to the steepest energy rise at 1 ms resolution."""
    f = flux(x, sr)
    if len(f) == 0 or f.max() <= 0:
        return np.zeros(0), np.zeros(0)
    from scipy.ndimage import median_filter
    base = median_filter(f, size=int(0.4 / HOP), mode='nearest')
    norm = f / (np.percentile(f, 99) + 1e-9)
    thr = base / (np.percentile(f, 99) + 1e-9) + 0.06 / sensitivity
    pk, _ = find_peaks(norm, height=thr, distance=max(1, round(min_gap / HOP)))
    pk = [k for k in pk if norm[k] >= thr[k]]
    times, strength = [], []
    ms = max(1, sr // 1000)
    for k in pk:
        c = k * HOP
        a, b = max(0, int((c - 0.02) * sr)), min(len(x), int((c + 0.015) * sr))
        seg = x[a:b]
        if len(seg) < 4 * ms:
            continue
        m = len(seg) // ms
        e = np.log1p(1e4 * (seg[:m * ms].reshape(m, ms) ** 2).mean(axis=1))
        j = int(np.argmax(np.diff(e))) if m > 1 else 0
        times.append(a / sr + j / 1000.0)
        strength.append(float(norm[k]))
    return np.array(times), np.array(strength)
