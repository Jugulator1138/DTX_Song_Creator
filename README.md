# DTX_Song_Creator (SongToDTX)

Turn any song into a playable **DTXManiaNX** drum chart and an editable multi-lane drum **MIDI** file.

```
song (wav/flac/mp3/...)
  -> master.ogg                       one timing reference for everything
  -> MVSEP: drums + backing           (MVSep Drums)
  -> MVSEP: kick snare toms hh ride crash   (DrumSep, 6 stems)
  -> hits per lane                    toms split high/low/floor by pitch, hi-hat closed/open by decay
  -> measure map                      one tempo per bar, anchored on measured downbeats
  -> chart on a musical grid          16ths / triplets / 32nds chosen per beat
  -> drums.mid + DTX song folder      mstr.dtx, set.def, bgm.ogg, pre.ogg, samples (all Ogg)
```

## Input

A song file, or a folder holding a drum track plus a drumless mix (e.g. `drums.wav` + `no_drums.wav`, any depth). With the folder, MVSEP only runs DrumSep (one job) and the master is the two tracks summed.

## Use

Drag a song onto `SongToDTX.cmd`, or:

```
.venv\Scripts\python.exe build.py "F:\Music\Artist\song.wav" --artist "Artist" --title "Title"
```

The finished song goes to `DTXFiles\SongToDTX\<Artist> - <Title>` and the MIDI to `jobs\<song>\drums.mid`.
`jobs\<song>\report.json` lists the tempo range, how many bar lines land on a drum hit, note counts per lane, and timing error.

Every stage is cached in `jobs\<song>\`. A rerun only redoes what's missing, so MVSEP is billed once per song.
To fix a bar line by hand, copy `analysis\bars.json` to `analysis\bars.reviewed.json`, edit it, and rerun.

## Setup (Windows)

1. Python 3.12 virtual environment in `.venv`, then `pip install -r requirements.txt`
   (PyTorch CPU wheels: add `--extra-index-url https://download.pytorch.org/whl/cpu`).
2. `ffmpeg` on PATH (with libvorbis).
3. An [MVSEP API key](https://mvsep.com/user-api) in the Windows user environment variable `MVSEP_API_KEY`
   (or typed at the hidden prompt). It is never written to disk by this app.
4. DTXManiaNX and the Metal Template drum samples. Paths are set at the top of `build.py`.

## Files

| File | Job |
|---|---|
| `build.py` | runs the pipeline and writes the report |
| `mvsep_jobs.py` | two-pass MVSEP separation, Ogg output, automatic recovery of unacknowledged uploads ([MVSEP.md](MVSEP.md)) |
| `audio.py` | Ogg conversion, onset detection |
| `hits.py` | per-stem hits, bleed removal, tom and hi-hat lane splitting |
| `grid.py` | steady beat grid: one tempo octave, drums choose the beat side, bar counting |
| `bars.py` | [Beat This](https://github.com/CPJKU/beat_this) tracking, locking beats to hits, the per-bar tempo map |
| `chart.py` | grid placement inside each bar |
| `midi_out.py` | type-1 MIDI: tempo track + one track per lane |
| `dtx_out.py` / `dtx_read.py` | DTX writer and an independent reader used to verify note timing |
| `lanes.py` | lane -> DTX channel, GM note, sample, volume tiers |

How the DTX features are used (per-measure `#BPMzz`, bar length, lead-in, BGM offset, lanes, volume tiers): [DESIGN.md](DESIGN.md).

## Tests

```
.venv\Scripts\python.exe -m unittest test_pipeline test_mvsep_jobs
```

Offline only. The DTX and MIDI tests read the written files back and check every note's time.

## Not handled yet

Hi-hat pedal and left-kick lanes, splitting two crashes, ride bell.
