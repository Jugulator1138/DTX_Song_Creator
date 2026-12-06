"""Write a DTXManiaNX song folder from a chart.

Measures: 000 = silent lead-in (whole beats at bar 1's tempo); 001 = pickup from the
start of the backing track to bar 1 (only if the song does not start on a downbeat);
then one measure per bar. Every measure carries its own #BPMzz on channel 08 and, when
its length differs from the previous measure, a channel 02 bar length."""
import math
import shutil
from fractions import Fraction
from pathlib import Path

import audio
from lanes import LANES, TIERS, tier

B36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def b36(n: int) -> str:
    if not 1 <= n <= 36 * 36 - 1:
        raise ValueError(f'chip id out of range: {n}')
    return B36[n // 36] + B36[n % 36]


def measure_id(m: int) -> str:
    if m < 1000:
        return f'{m:03d}'
    return B36[m // 100] + f'{m % 100:02d}'


def plan_measures(barmap, silence_seconds=1.5):
    bars = barmap['bars']
    b1 = bars[0]
    p1 = (b1['end'] - b1['start']) / b1['beats']
    pickup = b1['start']
    silent_beats = max(1, math.ceil(silence_seconds / p1 - 1e-9))
    M = [{'kind': 'silence', 'dur': silent_beats * p1, 'length': silent_beats / 4}]
    if pickup > 0.001:
        M.append({'kind': 'pickup', 'n': 0, 'dur': pickup, 'length': pickup / p1 / 4})
    for b in bars:
        M.append({'kind': 'bar', 'n': b['n'], 'dur': b['end'] - b['start'], 'length': b['beats'] / 4, 'bar': b})
    # round bar lengths and BPMs for the file, carrying rounding error forward so it never accumulates
    target, actual = 0.0, 0.0
    for m in M:
        m['length_txt'] = f'{m["length"]:.6f}'.rstrip('0').rstrip('.')
        quarters = 4 * float(m['length_txt'])
        target += m['dur']
        bpm = round(quarters * 60 / (target - actual), 3)
        m['bpm'] = bpm
        m['start'] = actual            # seconds from measure 000
        actual += quarters * 60 / bpm
    return M


def _num(v: float) -> str:
    return f'{v:.3f}'.rstrip('0').rstrip('.')


def _objects(slots: dict) -> str:
    """{Fraction position (0..1): chip} -> object string at the smallest exact resolution."""
    res = 1
    for f in slots:
        res = res * f.denominator // math.gcd(res, f.denominator)
    cells = ['00'] * res
    for f, chip in slots.items():
        cells[int(f * res)] = chip
    return ''.join(cells)


def render(notes, barmap, title, artist, level, comment='', bgm='bgm.ogg', preview='pre.ogg'):
    M = plan_measures(barmap)
    mi = {('pickup' if m['kind'] == 'pickup' else m.get('n', 'silence')): i for i, m in enumerate(M)}
    bgm_measure = 1
    used = [lane for lane in LANES if any(n['lane'] == lane for n in notes)]
    wav, chip, lines_wav, nid = {}, {}, [], 1
    for lane in used:
        spec = LANES[lane]
        fname = Path(spec['sample']).with_suffix('.ogg').name
        for ti, (_, factor) in enumerate(TIERS):
            cid = b36(nid); nid += 1
            chip[(lane, ti)] = cid
            lines_wav += [f'#WAV{cid}: {fname}\t;{spec["name"]} {ti + 1}', f'#VOLUME{cid}: {round(spec["vol"] * factor)}']
            if spec['pan']:
                lines_wav.append(f'#PAN{cid}: {spec["pan"]}')
        wav[lane] = fname
    bgm_id = b36(nid)
    lines_wav += [f'#WAV{bgm_id}: {bgm}\t;Backing track (no drums)', f'#VOLUME{bgm_id}: 100', f'#BGMWAV: {bgm_id}']
    bpm_ids, lines_bpm, objs = {}, [], []
    prev_len = '1'
    for i, m in enumerate(M):
        mid = measure_id(i)
        if m['bpm'] not in bpm_ids:
            bpm_ids[m['bpm']] = b36(len(bpm_ids) + 1)
            lines_bpm.append(f'#BPM{bpm_ids[m["bpm"]]}: {_num(m["bpm"])}')
        if m['length_txt'] != prev_len:
            objs.append(f'#{mid}02: {m["length_txt"]}')
            prev_len = m['length_txt']
        objs.append(f'#{mid}08: {bpm_ids[m["bpm"]]}')
        if i == bgm_measure:
            objs.append(f'#{mid}01: {bgm_id}')
    per = {}
    for n in notes:
        if n['bar'] == 0:
            i = mi['pickup']
            f = Fraction(round(max(0.0, n['t_chart']) / M[i]['dur'] * 384), 384)
        else:
            i = mi[n['bar']]
            f = n['q'] / M[i]['bar']['beats']
        if f >= 1:
            continue
        per.setdefault((i, LANES[n['lane']]['ch']), {})[f] = chip[(n['lane'], tier(n['vel']))]
    for (i, ch), slots in sorted(per.items()):
        objs.append(f'#{measure_id(i)}{ch}: {_objects(slots)}')
    # invisible kick one measure past the last bar so the stage lasts until the backing ends
    if used:
        end_m = len(M)
        objs.append(f'#{measure_id(end_m)}33: {chip[(used[0], 0)]}')
    head = ['; Created by SongToDTX', f'#TITLE: {title}', f'#ARTIST: {artist}']
    if comment:
        head.append(f'#COMMENT: {comment}')
    head += [f'#PREVIEW: {preview}', f'#BPM: {_num(M[0]["bpm"])}', f'#DLEVEL: {level}', '']
    text = '\n'.join(head + lines_wav + [''] + lines_bpm + [''] + objs) + '\n'
    return text, M, wav


def level_estimate(notes):
    if len(notes) < 2:
        return 10
    span = notes[-1]['t_chart'] - notes[0]['t_chart']
    nps = len(notes) / max(span, 1)
    return int(max(10, min(95, round(20 + 9 * nps))))


def write_set_def(folder: Path, title: str, dtx='mstr.dtx'):
    text = f'#TITLE {title}\r\n#L1LABEL MASTER\r\n#L1FILE {dtx}\r\n'
    (folder / 'set.def').write_bytes(b'\xff\xfe' + text.encode('utf-16-le'))


def make_preview(master: Path, barmap, out: Path, seconds=20.0):
    dur = barmap['song_seconds']
    target = dur * 0.4
    start = min((b['start'] for b in barmap['bars']), key=lambda s: abs(s - target))
    start = max(0.0, min(start, dur - seconds))
    audio.to_ogg(master, out, quality=5, extra=['-ss', f'{start:.3f}', '-t', f'{seconds:.3f}',
                                                '-af', f'afade=t=in:d=0.5,afade=t=out:st={seconds - 2:.3f}:d=2'])


def package(notes, barmap, folder: Path, title, artist, backing: Path, master: Path, samples_dir: Path, comment=''):
    tmp = folder.with_name(folder.name + '.building')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    level = level_estimate(notes)
    text, M, wav = render(notes, barmap, title, artist, level, comment)
    (tmp / 'mstr.dtx').write_text(text, encoding='utf-8')
    shutil.copyfile(backing, tmp / 'bgm.ogg')
    make_preview(master, barmap, tmp / 'pre.ogg')
    for lane, fname in wav.items():
        src = samples_dir / LANES[lane]['sample']
        if src.suffix.lower() == '.ogg':
            shutil.copyfile(src, tmp / fname)
        else:
            audio.to_ogg(src, tmp / fname)
    write_set_def(tmp, title)
    if folder.exists():
        shutil.rmtree(folder)
    tmp.replace(folder)
    return {'folder': str(folder), 'measures': len(M), 'level': level,
            'bpm_definitions': len({m['bpm'] for m in M}), 'files': sorted(p.name for p in folder.iterdir())}
