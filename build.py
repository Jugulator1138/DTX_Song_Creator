"""SongToDTX: any song -> playable DTXManiaNX song folder + multi-lane drum MIDI.

    python build.py "F:/Music/Artist/song.wav" [--artist A] [--title T]

Stages are cached in jobs/<song>/ (master.ogg, stems/, analysis/), so a rerun only
redoes what is missing. MVSEP separation and beat tracking are the slow/paid stages;
everything after them takes seconds.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

import audio
import bars
import chart
import dtx_out
import dtx_read
import hits
import midi_out
from lanes import LANES

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'DTXMania Song Buider'
DTXFILES = OLD / 'DTXManiaNX 1.4.0 Basic FSP' / 'DTXFiles' / 'SongToDTX'
SAMPLES = OLD / 'instructions' / 'Metal Template' / 'Metal Template'
STEM_NAMES = ('drums', 'backing', 'kick', 'snare', 'toms', 'hh', 'ride', 'crash')


def sha(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def names(src: Path, artist=None, title=None):
    t = audio.tags(src)
    artist = artist or t.get('artist') or src.parent.name
    title = title or t.get('title') or re.sub(r'^\d+\s*[-.]\s*', '', src.stem)
    return artist.strip(), title.strip()


def safe(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', '_', s).strip(' .')


def stage_master(src: Path, job: Path, log):
    master, info = job / 'master.ogg', job / 'source.json'
    digest = sha(src)
    if master.exists() and info.exists() and json.loads(info.read_text())['sha256'] == digest:
        return master
    log('Converting the song to master.ogg (the timing reference for everything else)...')
    audio.to_ogg(src, master)
    info.write_text(json.dumps({'source': str(src), 'sha256': digest}, indent=2))
    return master


def stage_stems(master: Path, job: Path, stems_arg, log):
    stems = Path(stems_arg) if stems_arg else job / 'stems'
    if all((stems / f'{n}.ogg').exists() for n in STEM_NAMES):
        return stems
    if stems_arg:
        raise SystemExit(f'--stems folder is missing some of: {", ".join(n + ".ogg" for n in STEM_NAMES)}')
    import mvsep_jobs
    log('Separating with MVSEP (pass 1: drums/backing, pass 2: kit pieces). This takes a few minutes...')
    mvsep_jobs.separate(master, stems, log=log)
    return stems


def alignment(master: Path, stems: Path):
    ref = audio.duration(master)
    return {n: round((audio.duration(stems / f'{n}.ogg') - ref) * 1000, 2) for n in STEM_NAMES}


def run(src: Path, artist=None, title=None, stems_arg=None, out_root=DTXFILES, log=print):
    artist, title = names(src, artist, title)
    job = ROOT / 'jobs' / safe(src.stem)
    an = job / 'analysis'
    an.mkdir(parents=True, exist_ok=True)
    master = stage_master(src, job, log)
    stems = stage_stems(master, job, stems_arg, log)
    song_s = audio.duration(master)

    log('Detecting hits on each drum stem...')
    hs, hit_stats = hits.detect(stems)
    (an / 'hits.json').write_text(json.dumps({'stats': hit_stats, 'hits': hs}, indent=1))

    log('Tracking beats and downbeats (cached after the first run)...')
    tracked = bars.track(master, an / 'beats.json')
    x, sr = audio.load_mono(stems / 'drums.ogg')
    on_t, on_s = audio.onsets(x, sr, min_gap=0.03)
    reviewed = an / 'bars.reviewed.json'
    if reviewed.exists():
        barmap = json.loads(reviewed.read_text())
        log('Using your reviewed measure map: analysis/bars.reviewed.json')
    else:
        barmap = bars.build(tracked['beats'], tracked['downbeats'], on_t, on_s, song_s)
        (an / 'bars.json').write_text(json.dumps(barmap, indent=1))

    notes, chart_stats = chart.quantize(hs, barmap)
    (an / 'chart.json').write_text(json.dumps({'stats': chart_stats, 'notes': chart.to_json(notes)}, indent=1))
    mid = midi_out.write(notes, barmap, job / 'drums.mid')

    folder = Path(out_root) / safe(f'{artist} - {title}')
    log(f'Writing the DTX song folder: {folder}')
    pkg = dtx_out.package(notes, barmap, folder, title, artist, stems / 'backing.ogg', master, SAMPLES,
                          comment='SongToDTX auto-chart: per-measure tempo map, MVSEP DrumSep lanes')

    # independent check: read the written chart back and time every chip
    chips, bgm = dtx_read.chips(folder / 'mstr.dtx')
    lane_ch = {v['ch'] for v in LANES.values()}
    played = sorted(s - bgm for s, _, ch, _ in chips if ch in lane_ch)
    ordered = sorted(notes, key=lambda n: n['t_chart'])
    want = [n['t_chart'] for n in ordered]
    raw = [n['t_raw'] for n in ordered]
    file_vs_chart = [abs(a - b) * 1000 for a, b in zip(played, want)]
    file_vs_audio = [abs(a - b) * 1000 for a, b in zip(played, raw)]
    real = [b for b in barmap['bars'] if b['anchor'] != 'extrapolated']
    bpms = [b['bpm'] for b in real]
    ok, total = bars.downbeat_hit_rate(barmap['bars'], on_t)
    report = {
        'song': {'source': str(src), 'artist': artist, 'title': title, 'seconds': round(song_s, 3)},
        'stem_length_vs_master_ms': alignment(master, stems),
        'tempo_map': {
            'bars': len(barmap['bars']), 'meter': barmap.get('meter'),
            'first_downbeat_s': round(barmap['first_downbeat'], 3),
            'bpm_min': round(min(bpms), 2), 'bpm_median': round(float(np.median(bpms)), 2), 'bpm_max': round(max(bpms), 2),
            'downbeats_on_a_hit': f'{ok}/{total} ({100 * ok / max(total, 1):.0f}%)',
            'bars_anchored_by_model': sum(b['anchor'] == 'model' for b in real),
            'extrapolated_bars': sum(b['anchor'] == 'extrapolated' for b in barmap['bars']),
            'odd_length_bars': [{'bar': b['n'], 'at_s': round(b['start'], 2), 'beats': b['beats']}
                                for b in real if b['beats'] != barmap.get('meter')],
            'reviewed_map_used': reviewed.exists()},
        'hits': hit_stats,
        'chart': chart_stats,
        'dtx_check': {'chips': len(played), 'notes': len(notes),
                      'file_vs_chart_max_ms': round(max(file_vs_chart, default=0), 2),
                      'file_vs_audio_ms': {'median': round(float(np.median(file_vs_audio)), 1),
                                           'p95': round(float(np.percentile(file_vs_audio, 95)), 1)}},
        'outputs': {'dtx_folder': pkg['folder'], 'midi': str(mid), 'measures': pkg['measures'],
                    'bpm_definitions': pkg['bpm_definitions'], 'level': pkg['level'], 'files': pkg['files']},
    }
    (job / 'report.json').write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('song', type=Path)
    p.add_argument('--artist'); p.add_argument('--title')
    p.add_argument('--stems', help='use an existing folder of stem .ogg files instead of MVSEP')
    p.add_argument('--out-root', type=Path, default=DTXFILES)
    a = p.parse_args(argv)
    if not a.song.is_file():
        p.error(f'song not found: {a.song}')
    r = run(a.song, a.artist, a.title, a.stems, a.out_root)
    t, c, d = r['tempo_map'], r['chart'], r['dtx_check']
    print(f"\nDone: {r['song']['artist']} - {r['song']['title']}")
    print(f"  Tempo map: {t['bars']} bars, {t['bpm_min']}-{t['bpm_max']} BPM (median {t['bpm_median']}), "
          f"bar 1 at {t['first_downbeat_s']} s, downbeats on a drum hit {t['downbeats_on_a_hit']}")
    print(f"  Notes: {c['notes']}  lanes {r['hits']['lanes']}")
    print(f"  Timing vs audio: median {d['file_vs_audio_ms']['median']} ms, 95% within {d['file_vs_audio_ms']['p95']} ms")
    print(f"  DTX folder: {r['outputs']['dtx_folder']}\n  MIDI: {r['outputs']['midi']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
