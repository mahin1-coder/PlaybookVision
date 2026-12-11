# Supervisor log: real_game_01 overnight run

Started 2026-12-10 on branch `codex/playbookvision` at HEAD `4d91f4b`.

## Preflight: FAILED (hard stop)

| Check | Result |
| --- | --- |
| `~/playbookvision-data/real_game_01.mp4` or any `.mp4` in `~/playbookvision-data/` | **FAIL**: the directory `~/playbookvision-data/` does not exist |
| Synthetic fixture intact | OK: `data/sample.mp4` SHA-256 `375d2317…4fdd5` (unchanged, not touched) |
| Free disk | OK: 13 GiB free (threshold 8 GB), but the volume is 93% full |
| `codex` CLI available | **FAIL**: `codex` not on PATH or in the usual install dirs (/usr/local/bin, /opt/homebrew/bin, ~/.local/bin, ~/.npm-global/bin, nvm) |

No footage was downloaded (the brief forbids it). `runs/real-01/INPUT.md` was not created because there's no input to describe.

## Codex jobs

None run. Without a real clip there's nothing to diagnose. Every planned step (baseline, fix loop, downstream, demo, report) depends on that clip.

See `NEEDS_HUMAN.md`.

## External-drive retry, 2026-12-10: preflight failed

The updated requested path is `/Volumes/Untitled/playbookvision-data/real_game_01.mp4`. The volume is now mounted and the authorized project directory passed a create/write/fsync probe. Two executions of `scripts/real_preflight.py` found the clip absent; their saved Markdown outputs are in `runs/real-01/PREFLIGHT_1.md` and `PREFLIGHT_2.md`. The second check measured 12.700 GB free on the Mac, above the requested floor. Synthetic fixture integrity passed. No real pipeline, DEV/EVAL analysis, fix loop, test workload, render, download, Kaggle job, or GitHub push was started. Updated NEEDS_HUMAN.md identifies the exact input action. Old local synthetic-attempt artifacts must not be mistaken for this external run.

## SportsMOT acquisition retry, 2026-12-11

The ordered public sources were checked using `scripts/check_sportsmot_sources.py`, then checked again. Both mirrors return HTTP 404 for the required basketball category file and directory; the official source was skipped because no existing HF login was found. Exact evidence and response hashes are saved in the external `sportsmot/acquisition-check-1.json` and `acquisition-check-2.json`, with a metadata-only SHA-256 manifest. No dataset frame or GT payload was downloaded. New source-selection safeguards passed eight tests in two completed invocations. Full-suite and Git-diff verification attempts blocked in local file reads/mmap and were terminated; their stack samples are external. No full-suite pass or CV result is claimed. Updated INPUT, SPLIT, REAL_DIAGNOSIS, FINAL_REPORT, LINKEDIN_POST status, DECISIONS, and NEEDS_HUMAN to reflect the Step 0 stop. No posting or GitHub push.
