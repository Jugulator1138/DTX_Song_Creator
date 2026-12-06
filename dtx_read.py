"""Read a .dtx file back and compute the time of every chip (independent check of the writer)."""
import re
from pathlib import Path

B36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
OBJ = re.compile(r'^#([0-9A-Z][0-9]{2})([0-9A-Z]{2})[:\s]\s*(\S+)')


def _mnum(s):
    return B36.index(s[0]) * 100 + int(s[1:])


def chips(path: Path):
    """Returns (list of (seconds, measure, channel, chip), bgm_start_seconds)."""
    bpm0, defs, objs = 120.0, {}, {}
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.split(';')[0].strip()
        m = re.match(r'^#BPM\s*:?\s*([\d.]+)$', line, re.I)
        if m:
            bpm0 = float(m.group(1)); continue
        m = re.match(r'^#BPM([0-9A-Z]{2})\s*:?\s*([\d.]+)$', line, re.I)
        if m:
            defs[m.group(1).upper()] = float(m.group(2)); continue
        m = OBJ.match(line)
        if m:
            objs.setdefault(_mnum(m.group(1)), []).append((m.group(2), m.group(3)))
    out, t, bpm, length = [], 0.0, bpm0, 1.0
    for meas in range(0, max(objs) + 1 if objs else 0):
        items = objs.get(meas, [])
        for ch, val in items:
            if ch == '02':
                length = float(val)
        changes = []  # (position, bpm)
        events = []
        for ch, val in items:
            if ch == '02':
                continue
            cells = [val[i:i + 2] for i in range(0, len(val), 2)]
            for k, c in enumerate(cells):
                if c == '00':
                    continue
                pos = k / len(cells)
                if ch == '08':
                    changes.append((pos, defs[c]))
                elif ch == '03':
                    changes.append((pos, float(int(c, 16))))
                else:
                    events.append((pos, ch, c))
        changes.sort()

        def time_at(pos, start_bpm=bpm):
            tt, last, cur = 0.0, 0.0, start_bpm
            for p, b in changes:
                if p > pos:
                    break
                tt += (p - last) * 4 * length * 60 / cur; last, cur = p, b
            return tt + (pos - last) * 4 * length * 60 / cur
        for pos, ch, c in events:
            out.append((t + time_at(pos), meas, ch, c))
        t += time_at(1.0)
        if changes:
            bpm = changes[-1][1]
    out.sort()
    bgm = next((s for s, _, ch, _ in out if ch == '01'), 0.0)
    return out, bgm
