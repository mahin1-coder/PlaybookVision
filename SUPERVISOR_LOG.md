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
