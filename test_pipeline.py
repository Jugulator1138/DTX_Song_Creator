"""Offline tests for the measure map, grid placement, MIDI and DTX writers, and hit detection.

The DTX and MIDI checks read the written files back and recompute every note's time,
so they test the files the game and REAPER will actually see."""
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

import bars
import chart
import dtx_out
import dtx_read
import hits
import midi_out
from lanes import LANES


def true_map(n_bars=12, start=1.3, bpm0=88.0, bpm1=92.0, short_bar=6):
    """Downbeats/beats for a song that speeds up, with one 2-beat bar."""
    beats, downs, t = [], [], start
    for i in range(n_bars):
        bpm = bpm0 + (bpm1 - bpm0) * i / (n_bars - 1)
        n = 2 if i == short_bar else 4
        downs.append(t)
        for k in range(n):
            beats.append(t); t += 60 / bpm
    return np.array(beats), np.array(downs), t


class MeasureMap(unittest.TestCase):
    def test_bars_follow_downbeats_and_tempo(self):
        beats, downs, end = true_map()
        rng = np.random.default_rng(1)
        tracked = beats + rng.normal(0, 0.012, len(beats))          # tracker jitter
        tracked_downs = np.append(tracked[np.isin(beats, downs)], tracked[9])  # one spurious split
        m = bars.build(tracked, tracked_downs, beats, np.ones(len(beats)), end + 0.5)
        real = [b for b in m['bars'] if b['anchor'] != 'extrapolated']
        self.assertEqual([b['beats'] for b in real], [4] * 6 + [2] + [4] * 4)
        for b, d in zip(real, downs):
            self.assertAlmostEqual(b['start'], d, delta=1e-9)       # locked onto the hit
        self.assertAlmostEqual(real[0]['bpm'], 88.0, delta=0.01)
        self.assertGreater(real[-1]['bpm'], 91.0)
        self.assertGreaterEqual(m['bars'][-1]['end'], end + 0.5)    # covers the whole song
        self.assertAlmostEqual(m['first_downbeat'], 1.3)

    def test_duplicate_tracker_beat_removed(self):
        self.assertEqual(bars.dedupe_beats([0, .5, 1.0, 1.1, 1.5, 2.0], []), [0, .5, 1.0, 1.5, 2.0])


def simple_map(bpms=(90, 90, 100, 100), start=1.0, song=None):
    bl, t = [], start
    for i, bpm in enumerate(bpms, 1):
        p = 60 / bpm
        bl.append({'n': i, 'start': t, 'end': t + 4 * p, 'beats': 4, 'bpm': bpm,
                   'beat_times': [t + k * p for k in range(4)], 'anchor': 'hit'})
        t += 4 * p
    return {'bars': bl, 'first_downbeat': start, 'song_seconds': song or t}


class Grid(unittest.TestCase):
    def test_sixteenths_triplets_pickup_and_wrap(self):
        m = simple_map()
        b1, b3 = m['bars'][0], m['bars'][2]
        p1, p3 = 60 / 90, 60 / 100
        want = [  # (seconds, expected bar, expected q, lane)
            (b1['start'] + 0.25 * p1 + 0.009, 1, Fraction(1, 4), 'HH'),     # 16th, late
            (b1['start'] + (1 + 1 / 3) * p1 - 0.008, 1, Fraction(4, 3), 'SD'),  # triplet, early
            (b1['start'] + (1 + 2 / 3) * p1 + 0.004, 1, Fraction(5, 3), 'SD'),
            (b3['start'] - 0.006, 3, Fraction(0), 'BD'),                       # early downbeat -> next bar
            (b3['start'] + 2.5 * p3, 3, Fraction(5, 2), 'BD'),
            (1.0 - p1 / 2, 0, None, 'SD'),                                     # pickup 8th before bar 1
        ]
        hs = [{'t': t, 'lane': l, 'vel': 100} for t, _, _, l in want]
        notes, stats = chart.quantize(hs, m)
        got = {(n['bar'], n['lane'], n['t_raw']): n for n in notes}
        for t, bar, q, lane in want:
            n = got[(bar, lane, t)]
            if q is not None:
                self.assertEqual(n['q'], q, (t, n))
            self.assertLess(abs(n['t_chart'] - t), 0.0101)
        self.assertLess(stats['grid_error_ms']['max'], 10.1)


class Writers(unittest.TestCase):
    def setUp(self):
        self.m = simple_map(bpms=(88.2, 89.7, 87.4, 91.1), start=1.347)
        hs = []
        for b in self.m['bars']:
            p = (b['end'] - b['start']) / 4
            for k in range(8):
                hs.append({'t': b['start'] + k * p / 2, 'lane': 'HH', 'vel': 60 + 8 * k})
            hs += [{'t': b['start'], 'lane': 'BD', 'vel': 120}, {'t': b['start'] + p, 'lane': 'SD', 'vel': 110},
                   {'t': b['start'] + 3 * p + p / 3, 'lane': 'FT', 'vel': 90}]
        hs.append({'t': 1.347 - (60 / 88.2) / 2, 'lane': 'SD', 'vel': 70})   # pickup
        self.notes, _ = chart.quantize(hs, self.m)

    def test_dtx_times_match_chart(self):
        with tempfile.TemporaryDirectory() as d:
            text, M, _ = dtx_out.render(self.notes, self.m, 'T', 'A', 50)
            p = Path(d) / 'mstr.dtx'; p.write_text(text, encoding='utf-8')
            chips, bgm = dtx_read.chips(p)
            self.assertAlmostEqual(bgm, M[0]['dur'], delta=1e-3)          # silence measure before backing
            lane_ch = {v['ch'] for v in LANES.values()}
            played = [s - bgm for s, _, ch, _ in chips if ch in lane_ch]
            self.assertEqual(len(played), len(self.notes))
            for got, n in zip(sorted(played), sorted(x['t_chart'] for x in self.notes)):
                self.assertAlmostEqual(got, n, delta=0.0015)
            self.assertIn('#00002: ', text)                                # lead-in bar length
            self.assertEqual(sum(1 for l in text.splitlines() if l[4:6] == '08' and l.startswith('#0')), len(M))

    def test_midi_times_match_chart(self):
        with tempfile.TemporaryDirectory() as d:
            p = midi_out.write(self.notes, self.m, Path(d) / 'drums.mid')
            got = sorted(t for t, _ in midi_out.note_times(p))
            for g, n in zip(got, sorted(x['t_chart'] for x in self.notes)):
                self.assertAlmostEqual(g, n, delta=0.001)
            import mido
            names = [t.name for t in mido.MidiFile(p).tracks]
            self.assertEqual(names[0], 'Tempo map')
            self.assertTrue(any('(FT)' in n for n in names))

    def test_set_def_is_utf16_bom(self):
        with tempfile.TemporaryDirectory() as d:
            dtx_out.write_set_def(Path(d), 'Title')
            raw = (Path(d) / 'set.def').read_bytes()
            self.assertTrue(raw.startswith(b'\xff\xfe'))
            self.assertIn('#L1FILE mstr.dtx', raw[2:].decode('utf-16-le'))


def decay(sr, f, secs, tau, noise=False, rng=np.random.default_rng(0)):
    t = np.arange(int(sr * secs)) / sr
    src = rng.normal(0, 1, len(t)) if noise else np.sin(2 * np.pi * f * t)
    return (src * np.exp(-t / tau)).astype(np.float32)


class Hits(unittest.TestCase):
    def test_lanes_from_stems(self):
        sr = 44100
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            n = sr * 8
            toms, hh, kick, snare = (np.zeros(n, np.float32) for _ in range(4))
            for i, f in enumerate([220, 220, 150, 150, 95, 95]):
                a = int(sr * (0.5 + i * 0.6)); toms[a:a + int(sr * .4)] += .6 * decay(sr, f, .4, .12)
            for i in range(8):
                a = int(sr * (0.5 + i * 0.4)); tau = .25 if i % 4 == 3 else .015
                hh[a:a + int(sr * .35)] += .3 * decay(sr, 0, .35, tau, noise=True)
            for i in range(6):
                a = int(sr * (1 + i * 1.0)); kick[a:a + int(sr * .3)] += .9 * decay(sr, 60, .3, .08)
                snare[a:a + int(sr * .3)] += .01 * decay(sr, 60, .3, .08)          # bleed
            a = int(sr * 6.5); snare[a:a + int(sr * .2)] += .5 * decay(sr, 0, .2, .05, noise=True)  # one real snare
            for name, x in [('toms', toms), ('hh', hh), ('kick', kick), ('snare', snare)]:
                sf.write(d / f'{name}.ogg', x, sr, format='OGG', subtype='VORBIS')
            got, stats = hits.detect(d)
        lanes = [h['lane'] for h in sorted(got, key=lambda h: h['t']) if h['stem'] == 'toms']
        self.assertEqual(lanes, ['HT', 'HT', 'LT', 'LT', 'FT', 'FT'])
        hhl = [h['lane'] for h in sorted(got, key=lambda h: h['t']) if h['stem'] == 'hh']
        self.assertEqual(hhl, ['HH', 'HH', 'HH', 'HHO'] * 2)
        self.assertEqual(sum(h['lane'] == 'BD' for h in got), 6)
        snares = [h for h in got if h['lane'] == 'SD']
        self.assertEqual(len(snares), 1, snares)
        self.assertAlmostEqual(snares[0]['t'], 6.5, delta=0.01)


SAMPLES = Path(__file__).resolve().parent.parent / 'DTXMania Song Buider' / 'instructions' / 'Metal Template' / 'Metal Template'


@unittest.skipUnless(SAMPLES.is_dir(), 'Metal Template samples not installed')
class RealKitSamples(unittest.TestCase):
    """Stems rendered from real drum samples at known times. Every lane is matched one-to-one:
    misses, extras and timing error are checked separately."""

    def test_per_lane_hits_from_real_samples(self):
        rng = np.random.default_rng(7)
        bpm, sr, start = 100.0, 44100, 1.237           # non-zero, off-grid start
        beat = 60 / bpm
        plan = {'kick': [], 'snare': [], 'hh': [], 'crash': []}
        for bar in range(16):
            t0 = start + bar * 4 * beat
            plan['kick'] += [t0, t0 + 2 * beat, t0 + 2.5 * beat]
            if bar % 4 == 3:
                plan['kick'].append(t0 + 2.75 * beat)    # 16th double kick
            plan['snare'] += [t0 + beat, t0 + 3 * beat]
            if bar % 2:
                plan['snare'].append(t0 + 3.75 * beat)   # ghost note
            plan['hh'] += [t0 + k * beat / 2 for k in range(8)]
            if bar % 4 == 0:
                plan['crash'].append(t0)                 # crash with kick, ringing over the hats
        files = {'kick': ('036_kick_.ogg', 1.0), 'snare': ('040_snare_s_.ogg', 1.0),
                 'hh': ('HiHat_Custom_Closed.wav', 1.0), 'crash': ('057_rc_crash_.ogg', 1.0)}
        n = int((start + 16 * 4 * beat + 3) * sr)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for stem, times in plan.items():
                smp, ssr = sf.read(SAMPLES / files[stem][0], dtype='float32', always_2d=True)
                smp = smp.mean(axis=1)
                if ssr != sr:
                    smp = np.interp(np.arange(0, len(smp), ssr / sr), np.arange(len(smp)), smp).astype(np.float32)
                lead = int(np.argmax(np.abs(smp) > 0.05 * np.abs(smp).max()))   # sample's own silence
                out = np.zeros(n, np.float32)
                for t in times:
                    gain = 0.25 if stem == 'snare' and abs(((t - start) / beat) % 4 - 3.75) < 1e-6 else rng.uniform(.7, 1)
                    a = int(round(t * sr)) - lead
                    out[a:a + len(smp)] += gain * smp[:n - a]
                out += rng.normal(0, 1e-4, n).astype(np.float32)   # noise floor
                with sf.SoundFile(d / f'{stem}.ogg', 'w', sr, 1, format='OGG', subtype='VORBIS') as f:
                    for i in range(0, n, 32768):                   # chunked: one-shot Vorbis writes can crash
                        f.write(out[i:i + 32768])
            got, _ = hits.detect(d)
        lane_of = {'kick': ('BD',), 'snare': ('SD',), 'hh': ('HH', 'HHO'), 'crash': ('CY',)}
        for stem, times in plan.items():
            det = sorted(h['t'] for h in got if h['stem'] == stem)
            used, errs, missed = set(), [], 0
            for t in times:
                j = min((i for i in range(len(det)) if i not in used), key=lambda i: abs(det[i] - t), default=None)
                if j is None or abs(det[j] - t) > 0.015:
                    missed += 1
                else:
                    used.add(j); errs.append(abs(det[j] - t) * 1000)
            extra = len(det) - len(used)
            with self.subTest(stem=stem):
                self.assertEqual(missed, 0, f'{stem}: missed {missed} of {len(times)}')
                self.assertEqual(extra, 0, f'{stem}: {extra} extra hits')
                self.assertLess(max(errs), 5.0, f'{stem}: worst timing error {max(errs):.1f} ms')
        self.assertTrue(all(h['lane'] in lane_of[h['stem']] for h in got))


class Hats(unittest.TestCase):
    """Steady hi-hat patterns: hits masked by a simultaneous kick/snare are restored when the
    hh stem shows a real high-frequency attack there; nothing is invented elsewhere."""

    def test_fills_masked_hats_only_where_hh_stem_has_an_attack(self):
        import hats
        sr, bpm, start = 44100, 120.0, 1.0
        P = 60 / bpm
        m = simple_map(bpms=(bpm,) * 16, start=start)
        rng = np.random.default_rng(3)
        x = np.zeros(int((start + 16 * 4 * P + 2) * sr), np.float32)
        hat = decay(sr, 0, 0.08, 0.02, noise=True, rng=rng)
        from scipy.signal import butter, sosfilt
        hat = sosfilt(butter(4, 7000, 'highpass', fs=sr, output='sos'), hat).astype(np.float32)
        thump = decay(sr, 180, 0.15, 0.05)                    # snare bleed: low, no highs
        notes = []
        for b in m['bars']:
            for k in range(8):
                t = b['start'] + k * P / 2
                q = Fraction(k, 2)
                in_hat_section = b['n'] <= 10
                if in_hat_section:
                    a = int(t * sr); x[a:a + len(hat)] += 0.4 * hat
                masked = k in (0, 2, 4, 6)                    # hats with a kick/snare: undetected
                if in_hat_section and not masked:
                    notes.append({'bar': b['n'], 'q': q, 'lane': 'HH', 'vel': 90, 't_raw': t, 't_chart': t})
                if k in (2, 6):                               # snare on 2 and 4 everywhere
                    notes.append({'bar': b['n'], 'q': q, 'lane': 'SD', 'vel': 110, 't_raw': t, 't_chart': t})
                    if not in_hat_section:
                        a = int(t * sr); x[a:a + len(thump)] += 0.5 * thump
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'hh.ogg'
            with sf.SoundFile(p, 'w', sr, 1, format='OGG', subtype='VORBIS') as f:
                for i in range(0, len(x), 32768):
                    f.write(x[i:i + 32768])
            out, stats = hats.fill(notes, m, p)
        hh = {(n['bar'], n['q']) for n in out if n['lane'] in ('HH', 'HHO')}
        for bar in range(1, 11):                              # every 8th restored in the hat section
            for k in range(8):
                self.assertIn((bar, Fraction(k, 2)), hh, f'bar {bar} 8th {k}')
        self.assertFalse([k for k in hh if k[0] > 10], 'no hats invented where the stem has none')
        self.assertEqual(stats['filled'], 10 * 4)
        filled = [n for n in out if n.get('filled')]
        self.assertTrue(all(abs(n['t_raw'] - n['t_chart']) < 0.01 for n in filled))

    def test_steady_groove_puts_hats_with_kick_and_snare_but_not_in_fills_or_on_crashes(self):
        """Separation often hands the hat on a snare/kick hit to the snare stem; in a steady
        8th-note groove the chart keeps the hat there anyway. Fill bars and crash hits don't."""
        import hats
        sr, P, start = 44100, 0.5, 1.0
        m = simple_map(bpms=(120.0,) * 12, start=start)
        notes = []
        for b in m['bars']:
            fill_bar = b['n'] == 6
            late_fill = b['n'] == 10                          # groove, then toms on beat 4
            for k in range(8):
                t, q = b['start'] + k * P / 2, Fraction(k, 2)
                lanes = []
                if k in (0, 3, 4):
                    lanes.append('BD')
                if k in (2, 6):
                    lanes.append('SD')
                if k == 0 and b['n'] in (1, 9):
                    lanes.append('CY')                       # crash on 1: no hat there
                if fill_bar:
                    lanes = ['FT', 'SD'] if k % 2 else ['HT']
                elif late_fill and k >= 6:
                    lanes = ['SD', 'FT']
                elif k not in (0, 2, 3, 4, 6):
                    lanes.append('HH')                        # detected hats only where nothing else hits
                for ln in lanes:
                    notes.append({'bar': b['n'], 'q': q, 'lane': ln, 'vel': 90, 't_raw': t, 't_chart': t})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'hh.ogg'                            # hh stem silent where kick/snare hit
            silent = np.zeros(int(30 * sr), np.float32) + 1e-5
            with sf.SoundFile(p, 'w', sr, 1, format='OGG', subtype='VORBIS') as f:
                for i in range(0, len(silent), 32768):
                    f.write(silent[i:i + 32768])
            out, stats = hats.fill(notes, m, p)
        hh = {(n['bar'], n['q']) for n in out if n['lane'] in ('HH', 'HHO')}
        for bar in (2, 3, 4, 5, 7, 8, 11):
            for k in range(8):
                self.assertIn((bar, Fraction(k, 2)), hh, f'bar {bar} 8th {k}')
        for k in range(6):                                    # beats 1-3 of the late-fill bar keep hats
            self.assertIn((10, Fraction(k, 2)), hh, f'bar 10 8th {k}')
        self.assertNotIn((10, Fraction(3)), hh, 'no hat inside the fill')
        for bar in (1, 9):
            self.assertNotIn((bar, Fraction(0)), hh, 'crash on 1 replaces the hat')
        self.assertFalse([k for k in hh if k[0] == 6], 'no hats added in a tom fill')


class Inputs(unittest.TestCase):
    def make(self, root, names):
        for n in names:
            p = root / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'x')

    def test_folder_with_drums_and_drumless_mix(self):
        import build
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'Refused - New Noise'
            self.make(root, ['Refused  New Noise/drums.wav', 'Refused  New Noise/no_drums.wav',
                             'Refused  New Noise/peaks/drums.wav.reapeaks', 'Refused  New Noise.zip'])
            kind, parts = build.find_parts(root)
            self.assertEqual(kind, 'parts')
            self.assertEqual(parts['drums'].name, 'drums.wav')
            self.assertEqual(parts['backing'].name, 'no_drums.wav')
            self.assertEqual(build.names(root), ('Refused', 'New Noise'))

    def test_multitrack_stems_folder_mixes_all_non_drum_stems_as_backing(self):
        import build
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'The Sword - Maiden Mother Crone'
            names = [f'07. Maiden, Mother & Crone_{s}.wav' for s in ('bass', 'drums', 'guitar', 'other', 'piano', 'vocals')]
            self.make(root, names + ['peaks/07. Maiden, Mother & Crone_drums.wav.reapeaks'])
            kind, parts = build.find_parts(root)
            self.assertEqual(kind, 'parts')
            self.assertEqual(parts['drums'].name, '07. Maiden, Mother & Crone_drums.wav')
            self.assertEqual(sorted(p.name.split('_')[-1] for p in parts['backing']),
                             ['bass.wav', 'guitar.wav', 'other.wav', 'piano.wav', 'vocals.wav'])
            self.assertEqual(build.names(root), ('The Sword', 'Maiden Mother Crone'))

    def test_other_naming_and_single_song_folder(self):
        import build
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / 'a'
            self.make(a, ['Song (Drums).flac', 'Song - Drumless.mp3'])
            kind, parts = build.find_parts(a)
            self.assertEqual((kind, parts['drums'].name, parts['backing'].name),
                             ('parts', 'Song (Drums).flac', 'Song - Drumless.mp3'))
            b = Path(d) / 'b'
            self.make(b, ['01 - Full Mix.wav'])
            self.assertEqual(build.find_parts(b)[0], 'song')
            c = Path(d) / 'c'
            self.make(c, ['one.wav', 'two.wav'])
            with self.assertRaises(SystemExit):
                build.find_parts(c)


if __name__ == '__main__':
    unittest.main()
