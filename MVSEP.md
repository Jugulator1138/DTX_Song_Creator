# Separate a song with MVSEP

`mvsep_jobs.py` sends an `.ogg` master through two MVSEP jobs and keeps **only `.ogg` stems**. Requirements: Python 3.11+ with `requests` and `soundfile`, plus `ffmpeg` (with libvorbis) on PATH. Use a **new or empty directory per song**.

```console
python mvsep_jobs.py "music/song.ogg" --out "jobs/song"            # offline plan only
python mvsep_jobs.py "music/song.ogg" --out "jobs/song" --submit   # run or resume (uploads, may use credits)
```

From code (orchestrator):

```python
from mvsep_jobs import separate
stems = separate(Path("music/song.ogg"), Path("jobs/song"), api_key=None, log=print)
# {'drums': Path(...drums.ogg), 'backing': ..., 'kick': ..., 'snare': ..., 'toms': ..., 'hh': ..., 'ride': ..., 'crash': ...}
```

API key: the `api_key` argument, else `MVSEP_API_KEY`, else a hidden prompt in an interactive terminal. The key is never printed, logged or saved. Jobs use `is_demo=0`; MVSEP still receives your audio.

| Pass | Upload | API settings | Kept files |
|---|---|---|---|
| 1 — MVSep Drums | the song `.ogg` | `sep_type=44`, `add_opt1=6`, `add_opt2=0`, `add_opt3=0` | `drums.ogg`, `backing.ogg` (non-drum remainder) |
| 2 — DrumSep | `drums.ogg` | `sep_type=37`, `add_opt1=7`, `add_opt2=1` | `kick.ogg`, `snare.ogg`, `toms.ogg`, `hh.ogg`, `ride.ogg`, `crash.ogg` |

Both request `output_format=2` (16-bit FLAC; MVSEP has no Ogg output). Each result is downloaded to `<stem>.flac.part`, checked to decode fully, converted with `ffmpeg … -map_metadata -1 -c:a libvorbis -q:a 8` (original rate/channels), checked to decode with the same frame count (±2), then the FLAC is deleted. The finished directory holds exactly the eight `.ogg` files plus `mvsep.json`. No WAV files are created. Stems are matched by output file name, downloads only come from `https://*.mvsep.com`, and status is polled every 15 s. [MVSEP API reference](https://mvsep.com/full_api).

## Resume and recovery (automatic)

- **Rerun to resume.** `mvsep.json` records the source SHA-256, each pass's job, and SHA-256 of every finished `.ogg`. Existing jobs are polled, never re-uploaded; verified files are skipped; a deleted stem is re-downloaded from the existing job.
- **Lost upload reply / crash during upload.** Each upload is named `<song-slug>-<nonce>.ogg` (8-char random tag) and the tag is saved *before* posting. If the reply is lost, or a rerun finds the pass still `SUBMITTING`, the tool reads your MVSEP separation history: exactly one job containing the tag with the same algorithm → it is adopted and polled; none (after two more checks 20 s apart) → the upload is retried with a new tag. More than one match or an unreadable history → it stops without uploading again; rerun later.
- **Stops, never guesses:** changed source (use another directory), edited/untracked stem (move it aside to restore), lock file present (another run, or remove `.mvsep.lock` after confirming nothing is running), failed/expired job or a job missing a required stem (no automatic paid retry — start over in a new directory if wanted).
- Keep `mvsep.json` private (job hashes give access to results) and never delete it as a retry mechanism.

## Offline tests

```console
.venv/Scripts/python.exe -B -m unittest -v test_mvsep_jobs
```

Tests simulate MVSEP HTTP (including history), use generated FLAC data and real ffmpeg conversion; no account or network is used.
