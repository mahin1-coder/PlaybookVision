# Needs human: external-drive real-footage preflight failed

The overnight run stopped before baseline analysis, as required. No real-footage measurements, fixes, DEV/EVAL split, demo, or LinkedIn export were produced.

## Blocking input

The required file does not exist at:

`/Volumes/Untitled/playbookvision-data/real_game_01.mp4`

The same repository script was executed twice; both checks failed on the missing clip. Its SHA-256, duration, FPS, resolution, and evaluation split cannot be measured until the file is present.

## Checks that passed

- `/Volumes/Untitled` is mounted.
- The authorized `playbookvision-data` directory is writable: a tiny owned probe was created, written, synced, and removed successfully.
- The second check measured 12,700,160,000 free bytes (12.700 GB) on the Mac, above the required 8 GB minimum.
- `data/sample.mp4` is unchanged and still matches the known synthetic checksum. It was not used as a substitute.

Evidence and reproduction:

- [First preflight](runs/real-01/PREFLIGHT_1.md)
- [Confirmatory preflight](runs/real-01/PREFLIGHT_2.md)
- [Preflight script](scripts/real_preflight.py)
- [Input status](runs/real-01/INPUT.md)

## What to do

Place your real broadcast at the exact external-drive path above, then rerun the overnight brief. Do not replace `data/sample.mp4`. No court-label request is justified yet because the real-footage court stage has not run.

Keep all subsequent heavy outputs in `/Volumes/Untitled/playbookvision-data/runs/real-01/`. Existing local parquet files in `runs/real-01/` came from an earlier synthetic-input attempt and are not real-footage results.

After a successful real run, the remaining requested deliverables include the EVAL report, an accepted-homography-only DRAFT demo, a LinkedIn-ready video, and a post draft grounded in the actual measurements. No GitHub push was performed; pushing remains a later action.
