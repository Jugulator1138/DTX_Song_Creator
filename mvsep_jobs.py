"""Separate an .ogg song for SongToDTX using two sequential MVSEP jobs; keeps only .ogg stems."""
import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import secrets
import string
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
import soundfile as sf

BASE = 'https://mvsep.com/api/separation/'
HISTORY = 'https://mvsep.com/api/app/separation_history'
MODELS = ({'sep_type': '44', 'add_opt1': '6', 'add_opt2': '0', 'add_opt3': '0'},
          {'sep_type': '37', 'add_opt1': '7', 'add_opt2': '1'})
STEMS = (('drums', 'backing'), ('kick', 'snare', 'toms', 'hh', 'ride', 'crash'))
ALIASES = {'other': 'backing', 'no drums': 'backing', 'without drums': 'backing',
           'hi hat': 'hh', 'hihat': 'hh', 'tom': 'toms'}
VERSION = 2
OUTPUT_FORMAT = '2'          # FLAC 16-bit; converted locally to Ogg Vorbis
POLL_SECONDS = 15
HISTORY_WAIT = 20
HISTORY_RECHECKS = 2
MAX_UPLOADS_PER_RUN = 2


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, state):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(state, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def saved_windows_key():
    """MVSEP_API_KEY from the Windows user environment (registry), for processes started
    before the variable was set; they don't inherit it."""
    if sys.platform != 'win32':
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as k:
            value, _ = winreg.QueryValueEx(k, 'MVSEP_API_KEY')
        return value if isinstance(value, str) else None
    except OSError:
        return None


def resolve_key(api_key=None):
    value = api_key or os.getenv('MVSEP_API_KEY') or saved_windows_key()
    if not value and sys.stdin is not None and sys.stdin.isatty() \
            and sys.stdout is not None and sys.stdout.isatty():
        print('No MVSEP key is saved. Paste it below and press Enter (nothing shows while you paste).',
              file=sys.stderr, flush=True)
        value = getpass.getpass('MVSEP API key: ')
    if not value or not value.strip():
        raise ValueError('No MVSEP API key: pass api_key, set MVSEP_API_KEY, or run interactively.')
    return value.strip()


def slug(text, limit=40):
    return re.sub('[^a-z0-9]+', '-', text.lower()).strip('-')[:limit].strip('-') or 'song'


def new_nonce():
    return ''.join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))


def check_http(r):
    if r.status_code != 200:
        raise ValueError(f'MVSEP HTTP {r.status_code}')


UPLOAD_DEADLINE = 900  # seconds for the whole create request (upload + reply)


def with_deadline(fn, seconds):
    """Run fn in a worker thread; raise TimeoutError if it hasn't finished in time.
    requests' timeout is per socket operation, so a slow-trickling upload can otherwise
    block forever. An abandoned upload is resolved through account history."""
    import threading
    box = {}

    def work():
        try:
            box['value'] = fn()
        except BaseException as exc:  # handed to the caller below
            box['error'] = exc
    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f'no reply within {seconds} s')
    if 'error' in box:
        raise box['error']
    return box['value']


def create(upload, filename, model, token):
    def post():
        with upload.open('rb') as f, requests.post(
                BASE+'create', files={'audiofile': (filename, f, 'audio/ogg')},
                data=dict(model, api_token=token, is_demo='0', output_format=OUTPUT_FORMAT),
                timeout=(15, 300), allow_redirects=False) as r:
            check_http(r)
            return r.json()
    body = with_deadline(post, UPLOAD_DEADLINE)
    data = body.get('data') if isinstance(body, dict) and body.get('success') is True else None
    job = data.get('hash') if isinstance(data, dict) else None
    if not isinstance(job, str) or not job.strip():
        raise ValueError('reply had no job hash')
    return job.strip()


def history(token):
    """Recent account jobs. Errors are re-raised without text that could contain the key."""
    try:
        with requests.get(HISTORY, params={'api_token': token, 'start': 0, 'limit': 20},
                          timeout=(15, 60), allow_redirects=False) as r:
            check_http(r)
            body = r.json()
    except (requests.RequestException, ValueError) as exc:
        raise ValueError(f'MVSEP history request failed ({type(exc).__name__}); stopped instead of '
                         'risking a duplicate upload. Rerun later to retry.') from None
    if not isinstance(body, dict) or body.get('success') is not True or not isinstance(body.get('data'), list):
        raise ValueError('MVSEP history reply not understood; stopped instead of risking a duplicate upload.')
    return body['data']


def history_matches(entries, nonce, sep_type):
    found = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('algorithm'), dict):
            continue
        job = entry.get('hash')
        if (isinstance(job, str) and nonce.lower() in job.lower()
                and str(entry['algorithm'].get('render_id')) == str(sep_type)):
            found.add(job.strip())
    return sorted(found)


def find_submitted(pending, label, token, sleep, log):
    """Hash of the job created by an unacknowledged upload, or None if none was created."""
    for attempt in range(1 + HISTORY_RECHECKS):
        if attempt:
            log(f'{label}: upload not in MVSEP history yet; checking again in {HISTORY_WAIT} s.')
            sleep(HISTORY_WAIT)
        found = history_matches(history(token), pending['nonce'], pending['sep_type'])
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(f'{label}: {len(found)} MVSEP history entries match upload tag '
                             f'{pending["nonce"]}; refusing to guess and not uploading again.')
    return None


def ensure_job(index, upload, filename_base, state, statefile, token, sleep, log):
    """Return the job hash for a pass, submitting or recovering automatically."""
    label = f'Pass {index+1}'
    uploads = 0
    while True:
        job = state['jobs'][index]
        if isinstance(job, str):
            return job
        if job is None:
            if uploads >= MAX_UPLOADS_PER_RUN:
                raise ValueError(f'{label}: MVSEP did not accept {uploads} uploads; rerun later to retry.')
            uploads += 1
            key = token()  # resolve before marking SUBMITTING: no key -> nothing pending, nothing sent
            pending = {'state': 'SUBMITTING', 'nonce': new_nonce(), 'sep_type': MODELS[index]['sep_type']}
            state['jobs'][index] = pending
            save(statefile, state)
            filename = f'{filename_base}-{pending["nonce"]}.ogg'
            log(f'{label}: uploading {upload.name} as {filename}')
            try:
                job = create(upload, filename, MODELS[index], key)
            except (requests.RequestException, OSError, ValueError) as exc:
                log(f'{label}: upload not acknowledged ({type(exc).__name__}); checking MVSEP history.')
            else:
                state['jobs'][index] = job
                save(statefile, state)
                continue
        elif isinstance(job, dict) and job.get('state') == 'SUBMITTING' and isinstance(job.get('nonce'), str):
            log(f'{label}: previous upload unacknowledged; checking MVSEP history.')
        else:
            raise ValueError(f'{label}: unreadable job entry in mvsep.json.')
        pending = state['jobs'][index]
        found = find_submitted(pending, label, token(), sleep, log)
        if found:
            log(f'{label}: found the upload in MVSEP history; resuming that job.')
        else:
            log(f'{label}: MVSEP history shows the upload was not created; uploading again.')
        state['jobs'][index] = found
        save(statefile, state)


POLL_DEADLINE = 4 * 3600  # seconds; a job still unfinished after this is reported, not resubmitted
FINAL_FAILURES = ('failed', 'not_found')


def poll(job, label, sleep, log, deadline=POLL_DEADLINE):
    """Wait for a job. Only 'failed'/'not_found' (or success=false) end it; any other status
    MVSEP reports, documented or not (e.g. 'converting'), is treated as still working."""
    waited, last = 0, None
    while True:
        with requests.get(BASE+'get', params={'hash': job}, timeout=(15, 60), allow_redirects=False) as r:
            check_http(r)
            body = r.json()
        status = body.get('status')
        if body.get('success') is True and status == 'done':
            return body['data']['files']
        if body.get('success') is True and status not in FINAL_FAILURES:
            if waited >= deadline:
                raise ValueError(f'{label}: MVSEP job still {status!r} after {deadline // 3600} h. It was not '
                                 'resubmitted; rerun later to keep waiting on the same job.')
            if status != last:
                log(f'{label}: {status}')
                last = status
            sleep(POLL_SECONDS)
            waited += POLL_SECONDS
            continue
        raise ValueError(f'{label}: MVSEP job did not complete (status: {status!r}). Not resubmitting '
                         'automatically (it costs credits); start over in a new directory if needed.')


def map_files(files, expected):
    found = {}
    aliases = {**dict(zip(expected, expected)), **ALIASES}
    for entry in files:
        name = Path(entry['download'])
        words = re.sub('[^a-z0-9]+', ' ', name.stem.lower()).strip()
        matches = [a for a in aliases if words == a or words.endswith(' '+a)]
        if not matches or name.suffix.lower() != '.flac':
            continue
        stem = aliases[max(matches, key=len)]
        if stem not in expected:
            continue
        if stem in found:
            raise ValueError(f'Ambiguous result for {stem}')
        url = entry['url']
        loc = urlsplit(url)
        if loc.scheme != 'https' or not (loc.hostname == 'mvsep.com' or (loc.hostname or '').endswith('.mvsep.com')):
            raise ValueError('Unexpected download host')
        found[stem] = url
    if set(found) != set(expected):
        raise ValueError('Job finished without required stems: '+', '.join(sorted(set(expected)-found.keys())))
    return found


def audio_frames(path, kind):
    """Frame count of a fully decodable file of the given soundfile format, else ValueError."""
    try:
        with sf.SoundFile(str(path)) as audio:
            frames = audio.frames
            if audio.format != kind or frames <= 0:
                raise ValueError
            audio.seek(frames-1)
            if len(audio.read(1)) != 1:
                raise ValueError
            return frames
    except (RuntimeError, ValueError, TypeError):
        raise ValueError(f'{path.name}: not a complete {kind} file') from None


def fetch_ogg(url, out, stem):
    """Download FLAC, verify, encode to <stem>.ogg.part, verify; returns the .ogg.part path."""
    flac_part, flac, ogg_part = (out/f'{stem}.flac.part', out/f'{stem}.flac', out/f'{stem}.ogg.part')
    ok = False
    try:
        with requests.get(url, stream=True, allow_redirects=False, timeout=(15, 90)) as r:
            check_http(r)
            with flac_part.open('wb') as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
        frames = audio_frames(flac_part, 'FLAC')
        flac_part.replace(flac)
        result = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(flac),
                                 '-map_metadata', '-1', '-c:a', 'libvorbis', '-q:a', '8',
                                 '-f', 'ogg', str(ogg_part)], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f'ffmpeg could not encode {stem}.ogg: {result.stderr.strip()[-300:]}')
        encoded = audio_frames(ogg_part, 'OGG')
        if abs(encoded - frames) > 2:
            raise ValueError(f'{stem}.ogg has {encoded} frames, FLAC had {frames}')
        ok = True
        return ogg_part
    finally:
        for path in (flac_part, flac) if ok else (flac_part, flac, ogg_part):
            path.unlink(missing_ok=True)


def run(song, out, token, log, sleep, provided=None):
    statefile = out / 'mvsep.json'
    identity = digest(song)
    if statefile.exists():
        state = json.loads(statefile.read_text(encoding='utf8'))
        if state.get('version') != VERSION or state.get('song_sha256') != identity:
            raise ValueError('Source or state version differs; use a separate output directory.')
    else:
        if any(p.name != '.mvsep.lock' for p in out.iterdir()):
            raise ValueError('New job requires an empty output directory.')
        state = {'version': VERSION, 'song_sha256': identity, 'jobs': [None, None], 'files': {}}
        if provided:
            # stems the user already has (e.g. drums + drumless mix): copy in, record, skip their pass
            for stem, src in sorted(provided.items()):
                if stem not in STEMS[0]:
                    raise ValueError(f'Only {"/".join(STEMS[0])} can be supplied, not {stem!r}.')
                shutil.copyfile(src, out / f'{stem}.ogg')
                state['files'][stem] = digest(out / f'{stem}.ogg')
            state['provided'] = sorted(provided)
        save(statefile, state)
    base = slug(song.stem)
    for i, stems in enumerate(STEMS):
        missing = []
        for stem in stems:
            path = out / (stem+'.ogg')
            if not path.exists():
                missing.append(stem)
            elif state['files'].get(stem) != digest(path):
                raise ValueError(f'{path.name} was changed or is untracked; move it aside to restore.')
        if not missing:
            continue
        upload, name = (song, base) if i == 0 else (out/'drums.ogg', slug(base, 33)+'-drums')
        job = ensure_job(i, upload, name, state, statefile, token, sleep, log)
        urls = map_files(poll(job, f'Pass {i+1}', sleep, log), stems)
        for stem in missing:
            part = fetch_ogg(urls[stem], out, stem)
            state['files'][stem] = digest(part)
            save(statefile, state)
            part.replace(out/(stem+'.ogg'))
            log(f'Pass {i+1}: {stem}.ogg ready')
    return {stem: out/(stem+'.ogg') for stems in STEMS for stem in stems}


def separate(song_ogg: Path, stems_dir: Path, api_key: str | None = None, log=print,
             provided: dict | None = None) -> dict[str, Path]:
    """Run or resume both MVSEP passes; returns {stem_name: path_to_ogg}.
    provided={'drums': path, 'backing': path} supplies pass 1's results (only DrumSep runs)."""
    song_ogg, stems_dir = Path(song_ogg), Path(stems_dir)
    if not song_ogg.is_file():
        raise FileNotFoundError(f'Input not found: {song_ogg}')
    stems_dir.mkdir(parents=True, exist_ok=True)
    lock = stems_dir / '.mvsep.lock'
    try:
        with lock.open('x') as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise ValueError(f'{lock} exists: another run is using this directory (remove the lock only '
                         'if no such process is running).') from None
    cached = []

    def token():
        if not cached:
            cached.append(resolve_key(api_key))
        return cached[0]

    try:
        result = run(song_ogg, stems_dir, token, log, time.sleep, provided)
    finally:
        lock.unlink(missing_ok=True)
    log(f'Stems ready: {stems_dir}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('song', type=Path, help='.ogg master of the song')
    parser.add_argument('--out', type=Path, required=True, help='dedicated directory for this song')
    parser.add_argument('--submit', action='store_true', help='authorize uploads and resume the workflow')
    args = parser.parse_args(argv)
    if not args.song.is_file():
        parser.error('input file does not exist')
    if not args.submit:
        print('Offline plan: song.ogg -> drums + backing; drums.ogg -> kick/snare/toms/hh/ride/crash '
              '(all kept as .ogg). Use --submit to run.')
        return 0
    try:
        separate(args.song, args.out)
    except KeyboardInterrupt:
        print('Interrupted. Rerun the same command to resume.', file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, RuntimeError,
            subprocess.SubprocessError, requests.RequestException) as exc:
        print('MVSEP:', exc, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
