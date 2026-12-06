"""Type-1 MIDI: tempo/meter track (one tempo per bar) + one track per drum lane.

Tick 0 = start of master.ogg, so importing into REAPER at project start lines up
with the audio when the MIDI tempo map is imported."""
from pathlib import Path

import mido

from lanes import LANES


def write(notes, barmap, path: Path, tpq: int = 960) -> Path:
    bars = barmap['bars']
    b1 = bars[0]
    p1 = (b1['end'] - b1['start']) / b1['beats']
    pickup = b1['start']
    meta = []
    if pickup > 0.001:
        k = max(1, round(pickup / p1))
        meta += [(0, mido.MetaMessage('set_tempo', tempo=round(pickup / k * 1e6))),
                 (0, mido.MetaMessage('time_signature', numerator=k, denominator=4)),
                 (0, mido.MetaMessage('marker', text='Lead-in'))]
        lead_ticks, lead_beat_s = k * tpq, pickup / k
    else:
        lead_ticks, lead_beat_s = 0, p1
    tick, prev, bar_tick = lead_ticks, None, {}
    for b in bars:
        bar_tick[b['n']] = tick
        meta.append((tick, mido.MetaMessage('set_tempo', tempo=round(60e6 / b['bpm']))))
        if b['beats'] != prev:
            meta.append((tick, mido.MetaMessage('time_signature', numerator=b['beats'], denominator=4)))
            prev = b['beats']
        if b['n'] == 1:
            meta.append((tick, mido.MetaMessage('marker', text='Bar 1')))
        tick += b['beats'] * tpq

    def note_tick(n):
        if n['bar'] == 0:
            return max(0, round(n['t_chart'] / lead_beat_s * tpq))
        return bar_tick[n['bar']] + round(n['q'] * tpq)

    mid = mido.MidiFile(type=1, ticks_per_beat=tpq)
    mid.tracks.append(_track('Tempo map', meta))
    for lane, spec in LANES.items():
        ev = []
        for n in notes:
            if n['lane'] == lane:
                t = note_tick(n)
                ev.append((t, mido.Message('note_on', channel=9, note=spec['gm'], velocity=n['vel'])))
                ev.append((t + tpq // 8, mido.Message('note_off', channel=9, note=spec['gm'], velocity=0)))
        if ev:
            mid.tracks.append(_track(f'{spec["name"]} ({lane})', ev))
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)
    return path


def _track(name, events):
    tr = mido.MidiTrack([mido.MetaMessage('track_name', name=name)])
    last = 0
    for t, msg in sorted(events, key=lambda e: (e[0], e[1].type == 'note_on')):
        tr.append(msg.copy(time=t - last)); last = t
    return tr


def note_times(path: Path):
    """(seconds, gm note) for every note-on, decoded with the file's own tempo map."""
    t, out = 0.0, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == 'note_on' and msg.velocity:
            out.append((t, msg.note))
    return out
