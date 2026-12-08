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
import subprocess
import sys
from pathlib import Path

import numpy as np

import audio
import bars
import chart
import dtx_out
import dtx_read
import grid
import hats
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


AUDIO = {'.wav', '.flac', '.mp3', '.ogg', '.m4a', '.aif', '.aiff', '.opus'}
BACKING_WORDS = re.compile(r'(no|without|minus|sans)\s*drums?|drum\s*less|backing|instrumental|accompaniment')
DRUM_WORDS = re.compile(r'drums?\b')


def find_parts(src: Path):
    """What a song input contains:
      ('song', path)                                   one full mix
      ('parts', {'drums': path, 'backing': path})      drum track + drumless mix
      ('parts', {'drums': path, 'backing': [paths]})   multitrack stems (bass, guitar, vocals...):
                                                       everything that isn't drums is the backing
    Folders are searched at any depth; Reaper peak files and archives are ignored."""
    src = Path(src)
    if src.is_file():
        return 'song', src
    files = sorted(p for p in src.rglob('*') if p.is_file() and p.suffix.lower() in AUDIO)
    words = {p: re.sub(r'[_\-.()\[\],&]+', ' ', p.stem.lower()) for p in files}
    backing = [p for p in files if BACKING_WORDS.search(words[p])]
    drums = [p for p in files if p not in backing and DRUM_WORDS.search(words[p])]
    rest = [p for p in files if p not in drums]
    if len(drums) == 1 and len(backing) == 1:
        return 'parts', {'drums': drums[0], 'backing': backing[0]}
    if len(drums) == 1 and not backing and len(rest) == 1:
        return 'parts', {'drums': drums[0], 'backing': rest[0]}          # e.g. drums.wav + other.wav
    if len(drums) == 1 and not backing and len(rest) >= 2:
        return 'parts', {'drums': drums[0], 'backing': rest}             # multitrack stems
    if len(files) == 1:
        return 'song', files[0]
    raise SystemExit(f'{src}: expected one song file, a drum track plus a drumless mix, or a set of '
                     'stems with one drum track. Found: ' + (', '.join(p.name for p in files) or 'no audio files'))


def names(src: Path, artist=None, title=None):
    src = Path(src)
    t = audio.tags(src) if src.is_file() else {}
    base = re.sub(r'^\d+\s*[-.]\s*', '', src.stem if src.is_file() else src.name)
    guess_artist, _, guess_title = base.partition(' - ') if ' - ' in base else ('', '', base)
    artist = artist or t.get('artist') or guess_artist or src.parent.name
    title = title or t.get('title') or guess_title
    return artist.strip(), title.strip()


def safe(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', '_', s).strip(' .')


def stage_master(src: Path, job: Path, log):
    """master.ogg (timing reference). For a drums + drumless folder, master = their sum and the
    two parts are converted to inputs/drums.ogg and inputs/backing.ogg."""
    kind, found = find_parts(src)
    master, info = job / 'master.ogg', job / 'source.json'
    if kind == 'song':
        sources = {'song': found}
    else:
        b = found['backing']
        stems_in = b if isinstance(b, list) else [b]
        sources = {'drums': found['drums'], **{f'backing{i + 1}' if isinstance(b, list) else 'backing': p
                                                for i, p in enumerate(stems_in)}}
    digest = {k: sha(p) for k, p in sources.items()}
    provided = None
    if kind == 'parts':
        provided = {k: job / 'inputs' / f'{k}.ogg' for k in ('drums', 'backing')}
        lengths = {p.name: audio.duration(p) for p in sources.values()}
        if max(lengths.values()) - min(lengths.values()) > 0.05:
            raise SystemExit(f'The tracks differ in length ({lengths}); they must start together and be aligned.')
    saved = json.loads(info.read_text()).get('sha256') if info.exists() else None
    if isinstance(saved, str):                      # older single-file record
        saved = {'song': saved}
    if master.exists() and saved == digest and all(p.exists() for p in (provided or {}).values()):
        return master, provided
    if kind == 'song':
        log('Converting the song to master.ogg (the timing reference for everything else)...')
        audio.to_ogg(found, master)
    else:
        if len(stems_in) > 1:
            log(f'Found a drum track and {len(stems_in)} other stems: mixing the other stems into the backing track...')
        else:
            log('Found a drum track and a drumless mix: converting both to .ogg...')
        audio.to_ogg(found['drums'], provided['drums'])
        mix(stems_in, provided['backing'])
        log('Mixing everything into master.ogg (the timing reference)...')
        mix([found['drums'], *stems_in], master)
    info.write_text(json.dumps({'source': {k: str(p) for k, p in sources.items()}, 'sha256': digest}, indent=2))
    return master, provided


def mix(paths, out: Path):
    """Sum aligned tracks sample-for-sample (no level normalisation) into one .ogg."""
    paths = list(paths)
    if len(paths) == 1:
        return audio.to_ogg(paths[0], out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y']
    for p in paths:
        cmd += ['-i', str(p)]
    cmd += ['-filter_complex', f'amix=inputs={len(paths)}:normalize=0:duration=longest', '-map_metadata', '-1',
            '-c:a', 'libvorbis', '-q:a', '8', '-f', 'ogg', str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(out)
    return out


def stage_stems(master: Path, job: Path, stems_arg, log, provided=None):
    stems = Path(stems_arg) if stems_arg else job / 'stems'
    if all((stems / f'{n}.ogg').exists() for n in STEM_NAMES):
        return stems
    if stems_arg:
        raise SystemExit(f'--stems folder is missing some of: {", ".join(n + ".ogg" for n in STEM_NAMES)}')
    import mvsep_jobs
    if provided:
        log('Separating the drum track into kit pieces with MVSEP (one job). This takes a few minutes...')
    else:
        log('Separating with MVSEP (pass 1: drums/backing, pass 2: kit pieces). This takes a few minutes...')
    mvsep_jobs.separate(master, stems, log=log, provided=provided)
    return stems


def alignment(master: Path, stems: Path):
    ref = audio.duration(master)
    return {n: round((audio.duration(stems / f'{n}.ogg') - ref) * 1000, 2) for n in STEM_NAMES}


def run(src: Path, artist=None, title=None, stems_arg=None, out_root=DTXFILES, log=print):
    artist, title = names(src, artist, title)
    job = ROOT / 'jobs' / safe(src.stem if src.is_file() else src.name)
    an = job / 'analysis'
    an.mkdir(parents=True, exist_ok=True)
    master, provided = stage_master(src, job, log)
    stems = stage_stems(master, job, stems_arg, log, provided)
    song_s = audio.duration(master)

    log('Detecting hits on each drum stem...')
    hs, hit_stats = hits.detect(stems)
    (an / 'hits.json').write_text(json.dumps({'stats': hit_stats, 'hits': hs}, indent=1))

    log('Tracking beats and downbeats (cached after the first run)...')
    tracked = bars.track(master, an / 'beats.json')
    beat_act, down_act = grid.activations(master, an / 'activations.npz')
    # Hits found on the individual kit stems: in dense passages these are far more complete
    # than onsets re-detected on the combined drum stem (which merges close kick/snare/cymbal hits).
    on_t = np.array([h['t'] for h in hs])
    on_s = np.array([h['strength'] for h in hs])
    order = np.argsort(on_t)
    on_t, on_s = on_t[order], on_s[order]
    steady = grid.steady_grid(tracked['beats'], tracked['downbeats'], beat_act, down_act, on_t, on_s)
    (an / 'grid.json').write_text(json.dumps(steady, indent=1))
    reviewed = an / 'bars.reviewed.json'
    if reviewed.exists():
        barmap = json.loads(reviewed.read_text())
        log('Using your reviewed measure map: analysis/bars.reviewed.json')
    else:
        barmap = bars.build(steady['beats'], steady['downbeats'], on_t, on_s, song_s)
        (an / 'bars.json').write_text(json.dumps(barmap, indent=1))

    notes, chart_stats = chart.quantize(hs, barmap)
    notes, chart_stats['hat_fill'] = hats.fill(notes, barmap, stems / 'hh.ogg')
    chart_stats['notes'] = len(notes)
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
    if not a.song.exists():
        p.error(f'not found: {a.song}')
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
