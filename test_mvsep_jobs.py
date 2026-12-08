import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests
import soundfile as sf

import mvsep_jobs as jobs

HERE = Path(__file__).resolve().parent
KEY = 'offline-marker-key'
HISTORY = 'https://mvsep.com/api/app/separation_history'
STEMS = ('drums', 'backing', 'kick', 'snare', 'toms', 'hh', 'ride', 'crash')
FRAMES = {stem: 4000 + 37 * i for i, stem in enumerate(STEMS)}
REMOTE = {'Drums': 'drums', 'Other': 'backing', 'Kick': 'kick', 'Snare': 'snare',
          'Toms': 'toms', 'Hi-Hat': 'hh', 'Ride': 'ride', 'Crash': 'crash'}
FILENAME = re.compile(r'^(?P<slug>[a-z0-9-]+)-(?P<nonce>[a-z0-9]{8})\.ogg$')


@lru_cache(maxsize=None)
def flac(frames):
    """Tiny real FLAC (16-bit stereo) with a known frame count."""
    wave = (0.25 * np.sin(np.arange(frames) * 0.03)).astype('float32')
    buffer = io.BytesIO()
    sf.write(buffer, np.stack([wave, wave], 1), 44100, format='FLAC', subtype='PCM_16')
    return buffer.getvalue()


class PlanTest(unittest.TestCase):
    def test_default_is_offline_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            song = Path(tmp) / 'song.ogg'
            song.write_bytes(b'local test input')
            out = Path(tmp) / 'output'
            cmd = [sys.executable, '-B', str(HERE / 'mvsep_jobs.py'), str(song), '--out', str(out)]
            result = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--submit', result.stdout)
            self.assertFalse(out.exists())


class WorkflowTest(unittest.TestCase):
    """Simulated MVSEP: every create that reaches the server appears in history."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'stems'
        self.song = self.root / 'My Song (Live).ogg'
        self.song.write_bytes(b'source')
        self.args = [str(self.song), '--out', str(self.out), '--submit']
        self.expected_key = KEY
        self.posts, self.server, self.jobs = [], [], {}
        self.polls, self.downloads, self.sleeps = [], [], []
        self.create_modes = []        # per-post: ok | lost | rejected | interrupt | badbody
        self.status = {}              # pass index -> forced poll status
        self.history_calls = 0
        self.history_error = None
        self.duplicate_history = False
        self.decoy_history = False
        self.upper_hash = False
        self.interrupt = None
        self.bad_download = {}
        self.names = [['Drums', 'Other'], ['Kick', 'Snare', 'Toms', 'Hi-Hat', 'Ride', 'Crash']]
        for target, effect in [('requests.post', self.post), ('requests.get', self.get),
                               ('time.sleep', self.sleeps.append)]:
            mock = patch(target, side_effect=effect)
            mock.start()
            self.addCleanup(mock.stop)
        env = patch.dict('os.environ', {'MVSEP_API_KEY': KEY})
        env.start()
        self.addCleanup(env.stop)

    # ---- fake server -------------------------------------------------
    def response(self, data=None, content=None):
        r = MagicMock(status_code=200)
        r.__enter__.return_value = r
        r.json.return_value = data
        r.iter_content.return_value = [content]
        return r

    def manifest(self):
        return json.loads((self.out / 'mvsep.json').read_text(encoding='utf8'))

    def post(self, url, *, data, files, **kwargs):
        self.assertEqual(url, 'https://mvsep.com/api/separation/create')
        self.assertEqual(data['api_token'], self.expected_key)
        self.assertEqual(str(data['output_format']), '2')
        self.assertEqual(str(data['is_demo']), '0')
        self.assertFalse(kwargs['allow_redirects'])
        name, handle = files['audiofile'][:2]
        match = FILENAME.match(name)
        self.assertIsNotNone(match, name)
        sep_type = str(data['sep_type'])
        index = 0 if sep_type == '44' else 1
        pending = self.manifest()['jobs'][index]
        self.posts.append({'sep_type': sep_type, 'name': name, 'nonce': match['nonce'],
                           'slug': match['slug'], 'body': handle.read(), 'pending': pending})
        mode = self.create_modes.pop(0) if self.create_modes else 'ok'
        job = None
        if mode != 'rejected':
            job = f'20261206{len(self.posts):06d}-{name.upper() if self.upper_hash else name}'
            self.jobs[job] = index
            self.server.insert(0, {'id': len(self.posts), 'server': 'de', 'hash': job,
                                   'created_at': '2026-12-06 10:00:00', 'job_exists': True,
                                   'credits': 1, 'time_left': 72,
                                   'algorithm': {'render_id': int(sep_type), 'name': 'x'}})
        if mode == 'ok':
            return self.response({'success': True, 'data': {'hash': job}})
        if mode == 'badbody':
            return self.response({'success': True, 'data': {}})
        if mode == 'lost':
            raise requests.Timeout('read timed out')
        if mode == 'rejected':
            raise requests.ConnectionError('connection reset')
        raise KeyboardInterrupt

    def history(self):
        entries = []
        for entry in self.server:
            entries.append(entry)
            if self.duplicate_history:
                entries.append({**entry, 'hash': entry['hash'] + '-again', 'id': entry['id'] + 100})
            if self.decoy_history:
                other = 37 if entry['algorithm']['render_id'] == 44 else 44
                entries.append({**entry, 'hash': entry['hash'] + '-decoy',
                                'algorithm': {'render_id': other, 'name': 'y'}})
        return entries

    def get(self, url, params=None, **kwargs):
        if url == HISTORY:
            self.history_calls += 1
            self.assertEqual({k: str(v) for k, v in params.items()},
                             {'api_token': self.expected_key, 'start': '0', 'limit': '20'})
            if self.history_error:
                raise self.history_error
            return self.response({'success': True, 'data': self.history()})
        if url == 'https://mvsep.com/api/separation/get':
            job = params['hash']
            self.polls.append(job)
            index = self.jobs[job]
            if index in self.status:
                return self.response({'success': False, 'status': self.status[index], 'data': {}})
            if self.polls.count(job) == 1:
                return self.response({'success': True, 'status': 'waiting', 'data': {}})
            files = [{'download': f'song_{n}.flac', 'url': f'https://de.mvsep.com/files/{n}'}
                     for n in self.names[index]]
            return self.response({'success': True, 'status': 'done', 'data': {'files': files}})
        name = url.rsplit('/', 1)[1]
        self.downloads.append(name)
        if self.interrupt == name:
            raise KeyboardInterrupt
        return self.response(content=self.bad_download.get(name) or flac(FRAMES[REMOTE[name]]))

    # ---- helpers -----------------------------------------------------
    def assert_complete(self):
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         sorted([s + '.ogg' for s in STEMS] + ['mvsep.json']))
        manifest = self.manifest()
        for stem in STEMS:
            path = self.out / (stem + '.ogg')
            info = sf.info(str(path))
            self.assertEqual(info.format, 'OGG')
            self.assertLessEqual(abs(info.frames - FRAMES[stem]), 2, stem)
            self.assertEqual(manifest['files'][stem], jobs.digest(path))
        self.assertNotIn(KEY, (self.out / 'mvsep.json').read_text())
        self.assertFalse(list(self.root.rglob('*.wav')))

    # ---- tests -------------------------------------------------------
    def test_supplied_drums_and_backing_skip_pass_one(self):
        supplied = {}
        for stem in ('drums', 'backing'):
            p = self.root / f'given_{stem}.ogg'
            sf.write(str(p), np.zeros(FRAMES[stem], dtype='float32'), 44100, format='OGG', subtype='VORBIS')
            supplied[stem] = p
        result = jobs.separate(self.song, self.out, provided=supplied, log=lambda m: None)
        self.assertEqual([p['sep_type'] for p in self.posts], ['37'])           # DrumSep only
        self.assertEqual(self.posts[0]['body'], supplied['drums'].read_bytes())
        self.assertEqual((self.out / 'backing.ogg').read_bytes(), supplied['backing'].read_bytes())
        self.assertEqual(sorted(result), sorted(STEMS))
        self.assertEqual(self.manifest()['provided'], ['backing', 'drums'])
        jobs.separate(self.song, self.out, provided=supplied, log=lambda m: None)  # rerun: nothing new
        self.assertEqual(len(self.posts), 1)

    def test_two_pass_keeps_only_ogg_and_uploads_drums_ogg(self):
        commands = []
        real_run = subprocess.run

        def record(cmd, *a, **k):
            commands.append(cmd)
            return real_run(cmd, *a, **k)

        with patch('mvsep_jobs.subprocess.run', side_effect=record):
            self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual([p['sep_type'] for p in self.posts], ['44', '37'])
        self.assertEqual(self.posts[0]['body'], b'source')
        self.assertEqual(self.posts[1]['body'], (self.out / 'drums.ogg').read_bytes())
        self.assert_complete()
        self.assertEqual(len(commands), 8)
        for cmd in commands:
            for flag in ('-nostdin', '-map_metadata', '-1', 'libvorbis', '-q:a', '8'):
                self.assertIn(flag, cmd)

    def test_upload_filename_has_nonce_persisted_before_post(self):
        self.assertEqual(jobs.main(self.args), 0)
        first, second = self.posts
        self.assertEqual(first['slug'], 'my-song-live')
        self.assertEqual(second['slug'], 'my-song-live-drums')
        self.assertNotEqual(first['nonce'], second['nonce'])
        for post in self.posts:
            self.assertEqual(post['pending'], {'state': 'SUBMITTING', 'nonce': post['nonce'],
                                               'sep_type': post['sep_type']})
        self.assertEqual(self.history_calls, 0)

    def test_lost_acknowledgement_adopts_history_match_without_reupload(self):
        self.create_modes = ['lost']
        self.upper_hash = True       # match must be case-insensitive
        self.decoy_history = True    # same nonce, other algorithm: must be ignored
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual([p['sep_type'] for p in self.posts], ['44', '37'])
        self.assertEqual(self.history_calls, 1)
        self.assertEqual(self.manifest()['jobs'][0], self.server[-1]['hash'])
        self.assert_complete()

    def test_bad_create_body_adopts_history_match(self):
        self.create_modes = ['badbody']
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual(len(self.posts), 2)
        self.assert_complete()

    def test_interrupted_submission_resumes_via_history_without_duplicate_upload(self):
        self.create_modes = ['interrupt']
        self.assertEqual(jobs.main(self.args), 130)
        self.assertEqual(self.manifest()['jobs'][0]['state'], 'SUBMITTING')
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual([p['sep_type'] for p in self.posts], ['44', '37'])
        self.assert_complete()

    def test_not_created_rechecks_then_resubmits_with_new_nonce(self):
        self.create_modes = ['rejected']
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual([p['sep_type'] for p in self.posts], ['44', '44', '37'])
        self.assertNotEqual(self.posts[0]['nonce'], self.posts[1]['nonce'])
        self.assertEqual(self.posts[1]['pending']['nonce'], self.posts[1]['nonce'])
        self.assertEqual(self.history_calls, 3)
        self.assertEqual(self.sleeps.count(20), 2)
        self.assert_complete()

    def test_ambiguous_history_stops_without_duplicate_upload(self):
        self.create_modes = ['lost']
        self.duplicate_history = True
        self.assertEqual(jobs.main(self.args), 1)
        self.assertEqual(jobs.main(self.args), 1)
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.manifest()['jobs'][0]['state'], 'SUBMITTING')

    def test_history_failure_stops_and_never_prints_key(self):
        self.create_modes = ['lost']
        self.history_error = requests.ConnectionError(f'{HISTORY}?api_token={KEY} unreachable')
        err = io.StringIO()
        with patch('sys.stderr', err), patch('sys.stdout', io.StringIO()) as out:
            self.assertEqual(jobs.main(self.args), 1)
        self.assertEqual(len(self.posts), 1)
        self.assertIn('history', err.getvalue().lower())
        self.assertNotIn(KEY, err.getvalue() + out.getvalue())
        self.assertNotIn('website', err.getvalue().lower())

    def test_interrupted_download_resumes_without_duplicate_posts_or_downloads(self):
        self.interrupt = 'Snare'
        self.assertEqual(jobs.main(self.args), 130)
        self.interrupt = None
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.downloads.count('Kick'), 1)
        self.assert_complete()
        previous = self.polls.copy()
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual(self.polls, previous)

    def test_missing_file_restored_without_resubmission(self):
        self.assertEqual(jobs.main(self.args), 0)
        (self.out / 'ride.ogg').unlink()
        self.downloads.clear()
        self.assertEqual(jobs.main(self.args), 0)
        self.assertEqual(self.downloads, ['Ride'])
        self.assertEqual(len(self.posts), 2)
        self.assert_complete()

    def test_mismatched_source_or_modified_output_refused(self):
        self.assertEqual(jobs.main(self.args), 0)
        self.song.write_bytes(b'other source')
        self.assertEqual(jobs.main(self.args), 1)
        self.song.write_bytes(b'source')
        (self.out / 'drums.ogg').write_bytes(b'edited')
        self.assertEqual(jobs.main(self.args), 1)
        self.assertEqual((self.out / 'drums.ogg').read_bytes(), b'edited')
        self.assertEqual(len(self.posts), 2)

    def test_failed_or_expired_job_is_not_retried(self):
        for status in ('failed', 'not_found'):
            with self.subTest(status=status):
                self.status = {1: status}
                self.assertEqual(jobs.main(self.args), 1)
                self.assertEqual(len(self.posts), 2)
                self.assertFalse((self.out / 'kick.ogg').exists())

    def test_missing_required_stem_never_published(self):
        self.names[1][-1] = 'Cymbals'
        self.assertEqual(jobs.main(self.args), 1)
        self.assertFalse(any((self.out / (s + '.ogg')).exists()
                             for s in ('kick', 'snare', 'toms', 'hh', 'ride', 'crash')))

    def test_lock_refuses_second_writer(self):
        self.out.mkdir()
        lock = self.out / '.mvsep.lock'
        lock.write_text('another process')
        self.assertEqual(jobs.main(self.args), 1)
        self.assertTrue(lock.exists())
        self.assertFalse(self.posts)

    def test_bad_flac_never_committed(self):
        self.bad_download = {'Drums': b'<html>error page</html>'}
        self.assertEqual(jobs.main(self.args), 1)
        self.assertEqual(len(self.posts), 1)
        self.assertFalse((self.out / 'drums.ogg').exists())
        self.assertFalse([p for p in self.out.iterdir() if p.suffix in ('.part', '.flac')])

    def test_ogg_frame_mismatch_fails(self):
        def short_ogg(cmd, *a, **k):
            sf.write(cmd[-1], np.zeros((100, 2), 'float32'), 44100, format='OGG', subtype='VORBIS')
            return subprocess.CompletedProcess(cmd, 0, '', '')

        with patch('mvsep_jobs.subprocess.run', side_effect=short_ogg):
            self.assertEqual(jobs.main(self.args), 1)
        self.assertEqual([p.name for p in self.out.iterdir()], ['mvsep.json'])

    def test_separate_api_returns_paths_and_prefers_explicit_key(self):
        self.expected_key = 'explicit-key'
        logs = []
        result = jobs.separate(self.song, self.out, api_key='explicit-key', log=logs.append)
        self.assertEqual(result, {s: self.out / (s + '.ogg') for s in STEMS})
        self.assert_complete()
        self.assertFalse((self.out / '.mvsep.lock').exists())
        self.assertTrue(logs)
        self.assertFalse(any('explicit-key' in str(line) for line in logs))


if __name__ == '__main__':
    unittest.main()


class WindowsSavedKey(unittest.TestCase):
    def test_hung_upload_is_abandoned_after_deadline(self):
        import threading, time
        release = threading.Event()
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            jobs.with_deadline(lambda: release.wait(30), 0.2)
        release.set()
        self.assertLess(time.monotonic() - start, 5)
        self.assertTrue(issubclass(TimeoutError, OSError))  # caught by the upload-recovery handler
        self.assertEqual(jobs.with_deadline(lambda: 7, 1), 7)
        with self.assertRaises(KeyError):
            jobs.with_deadline(lambda: {}['x'], 1)

    def test_undocumented_status_keeps_polling_but_failure_stops(self):
        replies = iter([{'success': True, 'status': 'converting'}, {'success': True, 'status': 'converting'},
                        {'success': True, 'status': 'done', 'data': {'files': ['x']}}])
        def fake_get(*a, **k):
            r = MagicMock(status_code=200); r.json.return_value = next(replies)
            r.__enter__ = lambda s: s; r.__exit__ = lambda *x: False
            return r
        logs = []
        with patch.object(jobs.requests, 'get', side_effect=fake_get):
            self.assertEqual(jobs.poll('h', 'Pass 1', lambda s: None, logs.append), ['x'])
        self.assertEqual(logs, ['Pass 1: converting'])
        for bad in ({'success': True, 'status': 'failed'}, {'success': False, 'status': 'not_found'}):
            def fake_bad(*a, b=bad, **k):
                r = MagicMock(status_code=200); r.json.return_value = b
                r.__enter__ = lambda s: s; r.__exit__ = lambda *x: False
                return r
            with patch.object(jobs.requests, 'get', side_effect=fake_bad), self.assertRaises(ValueError):
                jobs.poll('h', 'Pass 1', lambda s: None, logs.append)

    def test_poll_gives_up_after_deadline_without_resubmitting(self):
        def fake_get(*a, **k):
            r = MagicMock(status_code=200); r.json.return_value = {'success': True, 'status': 'waiting'}
            r.__enter__ = lambda s: s; r.__exit__ = lambda *x: False
            return r
        with patch.object(jobs.requests, 'get', side_effect=fake_get), self.assertRaises(ValueError) as e:
            jobs.poll('h', 'Pass 1', lambda s: None, lambda m: None, deadline=60)
        self.assertIn('not resubmitted', str(e.exception))

    def test_no_key_and_no_visible_console_fails_fast(self):
        with patch.dict('os.environ', {}, clear=False):
            import os
            os.environ.pop('MVSEP_API_KEY', None)
            stdin, stdout = MagicMock(), MagicMock()
            stdin.isatty.return_value, stdout.isatty.return_value = True, False  # output piped/hidden
            with patch.object(jobs, 'saved_windows_key', return_value=None), \
                 patch.object(jobs.sys, 'stdin', stdin), patch.object(jobs.sys, 'stdout', stdout), \
                 patch.object(jobs.getpass, 'getpass', side_effect=AssertionError('hidden prompt')):
                with self.assertRaises(ValueError):
                    jobs.resolve_key()

    def test_key_read_from_user_environment_when_process_env_lacks_it(self):
        with patch.dict('os.environ', {}, clear=False):
            import os
            os.environ.pop('MVSEP_API_KEY', None)
            with patch.object(jobs, 'saved_windows_key', return_value=' saved-key '), \
                 patch.object(jobs.getpass, 'getpass', side_effect=AssertionError('prompted')):
                self.assertEqual(jobs.resolve_key(), 'saved-key')
