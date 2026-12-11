# PlaybookVision supervisor handoff

2026-12-10. The Claude Code supervisor takes control via `codex exec`; this chat is stopped.

## Current state

- Branch: `codex/playbookvision`. Previous HEAD: `d91acb7` (supervisor preflight checkpoint).
- Working tree was clean before this note; no unfinished changes needed stashing. This note is the only new change and is committed as the handoff checkpoint.
- No pipeline, training, or dependency installation from this chat is running. No Kaggle jobs were launched or monitored here.

## Done

- All eleven pipeline modules, cached CLI stages, labeling/training/evaluation tools, synthetic generator, and 1080p rendering are implemented in eight build commits.
- Last completed build validation: 42 passing tests, successful wheel build, and synthetic end-to-end outputs under `runs/end-to-end/`. See `PROGRESS.md` and `docs/PLAYBOOKVISION.md`.
- A default-mode run created partial shot/court artifacts in `runs/real-01/`, then stopped at detection because Ultralytics was missing. The subsequent editable package/YOLO/Torch installation in `.venv-pbv/` finished successfully; imports and inference have not been verified afterward. Some dependencies were inherited through `PYTHONPATH=/private/tmp/pbv-deps`; use Python 3.11, not the shell's default Python 3.13.

## Pending / next step

- **The real footage will be at `~/playbookvision-data/real_game_01.mp4`.** Verify that input before running; do not substitute `data/sample.mp4`, which was verified to remain the original synthetic fixture.
- The latest existing supervisor preflight reported that the footage directory and `codex` CLI were unavailable, with 13 GiB disk headroom. These are recorded observations, not newly rechecked statuses: see `NEEDS_HUMAN.md` and `SUPERVISOR_LOG.md`.
- Once preflight passes, run the real broadcast baseline, preserve its failures, and complete `runs/real-01/REAL_DIAGNOSIS.md`: 20-frame shot review; court acceptance/error metrics and 10 alignment overlays; manual+ORB comparison if classical failure exceeds 30%; player/referee and 30-second ID review; 50-crop team contact sheet/accuracy; possession timestamps; and the top three issues by impact. Fix genuine bugs without tuning thresholds to hide failures, then commit on this branch.
- No real-footage diagnosis or real accuracy measurements have been completed. The current `run.json.synthetic` field reflects detector configuration and must not be treated as proof of source provenance.
