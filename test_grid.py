"""Steady-grid tests on synthetic Beat This activations."""
import unittest

import numpy as np

import grid

FPS = grid.FPS


def bump(n, times, height=1.0, width=1.5):
    a = np.zeros(n)
    f = np.arange(n)
    for t in times:
        a += height * np.exp(-0.5 * ((f - t * FPS) / width) ** 2)
    return np.clip(a, 0, 1)


class SteadyGrid(unittest.TestCase):
    def song(self, bpm=106.0, secs=120.0, start=0.6, fast=(40, 70), half_downbeats=(80, 100), bar_beats=None):
        P = 60 / bpm
        beats, downs, t, i = [], [], start, 0
        while t < secs:
            n = bar_beats.get(i, 4) if bar_beats else 4
            downs.append(t)
            for _ in range(n):
                beats.append(t); t += P
            i += 1
        n = int(secs * FPS) + 10
        beat_act = bump(n, beats, 0.9)
        # fast section: tracker also fires on every off-beat, slightly stronger
        off = [b + P / 2 for b in beats if fast[0] <= b < fast[1]]
        beat_act = np.maximum(beat_act, bump(n, off, 0.95))
        down_act = bump(n, downs, 0.8) * 0.9 + 0.05
        # a section where downbeat evidence also appears every 2 beats (beat 3 looks like 1)
        mid = [b for i, b in enumerate(beats) if half_downbeats[0] <= b < half_downbeats[1] and b not in downs
               and (beats.index(b) - beats.index(min(downs, key=lambda d: abs(d - b) if d <= b else 1e9))) == 2]
        down_act = np.maximum(down_act, bump(n, mid, 0.55))
        # tracker's own beats: half-time readings in the fast section
        tracked = sorted(beats + off)
        return np.array(beats), np.array(downs), beat_act, down_act, tracked

    def test_keeps_main_tempo_through_double_time_section(self):
        beats, downs, ba, da, tracked = self.song()
        g = grid.steady_grid(tracked, downs, ba, da)
        self.assertAlmostEqual(g['main_bpm'], 106, delta=1.5)
        got = np.array(g['beats'])
        self.assertEqual(len(got), len(beats), 'one beat per real beat, no half-beats')
        self.assertLess(np.max(np.abs(got - beats)), 0.03)
        self.assertEqual(g['meter'], 4)
        np.testing.assert_allclose(g['downbeats'], downs, atol=0.03)

    def test_short_bar_is_kept(self):
        beats, downs, ba, da, tracked = self.song(fast=(0, 0), half_downbeats=(0, 0), bar_beats={13: 2})
        g = grid.steady_grid(list(beats), downs, ba, da)
        np.testing.assert_allclose(g['downbeats'], downs, atol=0.03)
        counts = np.diff([int(np.argmin(np.abs(np.array(g['beats']) - d))) for d in g['downbeats']])
        self.assertIn(2, counts.tolist())

    def test_drums_pick_the_beat_side_when_tracker_hears_every_half_beat(self):
        P, n = 60 / 106, int(60 * FPS)
        half = np.arange(0.3, 59, P / 2)                 # tracker: equally sure of every half-beat
        ba = bump(n, half, 1.0)
        da = np.full(n, 0.1)
        snare = np.arange(0.3 + P / 2, 59, P)            # drums: snare on the 'off' half-beats
        g = grid.steady_grid(list(np.arange(0.3, 59, P)), list(half[::8]), ba, da, snare, np.ones(len(snare)))
        got = np.array(g['beats'])
        self.assertAlmostEqual(g['main_bpm'], 106, delta=2)
        near = np.array([np.min(np.abs(snare - b)) for b in got[2:-2]])
        self.assertLess(np.median(near), 0.03, 'beats should sit on the drum hits')

    def test_dotted_eighth_passage_does_not_change_tempo(self):
        P, n = 60 / 106, int(90 * FPS)
        beats = list(np.arange(0.3, 89, P))                 # the pulse never stops
        dotted = list(np.arange(40, 46, 0.75 * P))        # build-up: accents every 3 sixteenths
        tracked = sorted([b for b in beats if not 40 <= b < 46] + dotted)   # tracker follows the accents
        ba = np.maximum(bump(n, beats, 0.5), bump(n, dotted, 1.0))
        da = np.full(n, 0.1)
        g = grid.steady_grid(tracked, beats[::4], ba, da, np.array(tracked), np.ones(len(tracked)))
        got = np.array(g['beats'])
        inside = np.diff(got[(got > 39) & (got < 47)])
        self.assertLess(np.max(np.abs(inside - P)), 0.06, f'beat lengths in the build: {np.round(inside, 3)}')

    def test_main_period_prefers_time_covered(self):
        slow = np.arange(0, 180, 0.566)
        fast = np.arange(180, 260, 0.283)
        self.assertAlmostEqual(grid.main_period(np.concatenate([slow, fast])), 0.566, delta=0.01)


if __name__ == '__main__':
    unittest.main()
