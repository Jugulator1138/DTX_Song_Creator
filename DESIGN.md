# SongToDTX: Design

**Input:** any song file. **Output:** a playable DTXManiaNX song folder plus an editable multi-lane MIDI file, both on the same measure-by-measure tempo map.

## Timing rules

1. **One master clock.** The source song is converted once to `master.ogg` (Vorbis q8, original sample rate). Sample 0 of that file is time 0 for every later step. All stems, analysis, charts and the in-game backing track are Ogg files derived from it and are checked for alignment against it.
2. **One tempo per measure.** The song is a sequence of bars. Each bar has a start time in seconds, a beat count (normally 4), and its own BPM = beats x 60 / bar duration. Bar starts are measured downbeats, so tempo drift never accumulates.
3. **A clear start point.** Bar 1 starts on the song's first downbeat. Anything before it (count-in, pickup notes) lives in a lead-in measure at bar 1's tempo. The backing track starts inside that lead-in measure at the exact offset that lands bar 1 on the downbeat.
4. **Notes are placed on a musical grid inside their own bar.** Each beat chooses the simplest grid that fits its hits (16ths, 8th triplets, 16th triplets, 32nds). Raw hit times are kept alongside for review, and the report states the timing error.

## Pipeline (each stage is cached; rerunning resumes)

| Stage | Output (in `jobs/<song>/`) | Notes |
|---|---|---|
| master | `master.ogg` | ffmpeg; only re-made if the source changes |
| separate | `stems/drums.ogg`, `backing.ogg`, `kick/snare/toms/hh/ride/crash.ogg` | MVSEP: MVSep Drums, then DrumSep 6-stem; FLAC from MVSEP converted to Ogg; automatic recovery via account history |
| hits | `analysis/hits.json` | onsets per stem, bleed filtering, lane split (toms -> HT/LT/FT by pitch, hi-hat -> closed/open by decay), velocity |
| beats | `analysis/beats.json`, `activations.npz`, `grid.json` | *Beat This* (CPJKU, 2024) beat/downbeat probabilities on the full mix. `grid.py` picks the song's main beat length (by time covered), then a DP beat tracker follows tracker + drum hits with each beat within -15%/+18% of the ~8-bar local beat. No half/double-time switching; dotted or triplet accent passages don't bend the tempo; in double-time feels the drums decide which half-beat is the beat. Bars are counted with a Viterbi pass (odd-length bars only on clear evidence). |
| bars | `analysis/bars.json` | downbeats -> bars; anchors refined against drum onsets; bars extrapolated to cover the whole song; `bars.reviewed.json` overrides if present |
| chart | `analysis/chart.json`, `drums.mid` | quantized notes; MIDI type 1: tempo/meter track + one track per lane |
| package | `DTXFiles/SongToDTX/<Artist> - <Title>/` | `mstr.dtx`, `set.def`, `bgm.ogg`, `pre.ogg`, drum samples (all Ogg) |
| report | `report.json` | quality gates below |

## How the DTX file is structured

Taken from the format guide (`instructions/DTXMania data format Guide.txt`) and the installed professionally made charts:

| Feature | DTX mechanism | Use |
|---|---|---|
| Tempo per measure | `#BPMzz <decimal>` + channel `08` at position 0 of every measure | each bar's measured BPM; rounding error is carried into the next bar so it never accumulates |
| Odd-length bars | channel `02` (bar length; 1 = 4/4, 0.75 = 3/4); persists until changed | set only when a bar's beat count changes |
| Song start | channel `01` BGM chip (`#BGMWAV`), placed at a fine position inside the lead-in measure | backing begins so bar 1 = first downbeat |
| Lanes | `11` HH closed, `18` HH open, `12` SD, `13` BD, `14` HT, `15` LT, `17` FT, `16` CY, `1A` LC, `19` RD, `1B` LP, `1C` LBD | stems map to these |
| Dynamics | several `#WAVzz` of the same sample with different `#VOLUMEzz` | 4 velocity tiers per lane |
| Note positions | object string per measure/channel; any resolution | per-measure LCM of the chosen grids |

Header: `#TITLE`, `#ARTIST`, `#COMMENT`, `#PREVIEW pre.ogg`, `#BPM`, `#DLEVEL`. `set.def` is UTF-16 LE with BOM.

Not used yet (deliberately): fill-in zones (`53`), no-chip sounds (`B1-BC`), invisible chips (`31-3A`), BGA/movies.

## Quality gates (`report.json`)

- **Downbeat hit rate:** share of bars with drums where a kick, snare or cymbal hit lands within 30 ms of the bar line. Target ≥ 90%.
- **Grid error:** median and 95th percentile of |raw hit − charted note| in ms. Target 95th percentile ≤ 25 ms.
- **Alignment:** every stem's length matches `master.ogg`.
- Per-lane note counts, tempo range, number of bars needing review.

## Known limits

- Two crashes are charted on one lane (`16`) and ride bell is not split from the bow; hi-hat pedal (`1B`) and left kick (`1C`) are not generated yet.
- DrumSep quality caps transcription quality; bleed filtering removes most, not all, ghost hits.
