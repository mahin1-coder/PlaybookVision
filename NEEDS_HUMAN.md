# Needs human: SportsMOT source selection failed

The latest request replaced the missing-file workflow with an autonomous SportsMOT download. The requested source checks were performed in order and confirmed by a second execution. Acquisition stopped at Step 0, as instructed; there is no real EVAL result, demo, or publishable LinkedIn post.

## Exact source results

### Hellfire98/sportsmot

- `https://huggingface.co/datasets/Hellfire98/sportsmot/resolve/main/splits_txt/basketball.txt` → HTTP 404, body `Entry not found`.
- `https://huggingface.co/api/datasets/Hellfire98/sportsmot/tree/main/splits_txt` → HTTP 404, body `{"error":"splits_txt does not exist on \"main\""}`.
- The root tree API succeeds and lists `test`, `train`, `val`, `.gitattributes`, and `README.md`; it does not contain the required category directory.

### Lekim89/sportsmot

- `https://huggingface.co/datasets/Lekim89/sportsmot/resolve/main/splits_txt/basketball.txt` → HTTP 404, body `Entry not found`.
- `https://huggingface.co/api/datasets/Lekim89/sportsmot/tree/main/splits_txt` → HTTP 404, body `{"error":"splits_txt does not exist on \"main\""}`.
- Its root tree API gives the same directory layout and also lacks the category directory.

These repositories have accessible frame/sequence trees. The verified failure is the missing authoritative basketball category map; this is not a claim that every sequence lacks GT. An incomplete, capped repository-info listing was not used to claim that files were absent.

### MCG-NJU/SportsMOT

Skipped under the explicit condition “only if an HF login already exists.” No configured HF token environment variable or standard cached active/stored token was found. No login was created, no credential was requested, and no authenticated download was attempted. Public search indexing of an official split is not a reason to disregard that access condition.

## Saved, reproducible evidence

Script: `scripts/check_sportsmot_sources.py`.

- `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-1.json`
- `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-2.json`

The records include exact HTTP status/body, response SHA-256 values, root paths, and the skipped-official-source reason. Both checks agree on the blocker. No frame or GT payload was downloaded, and no football or volleyball footage was fetched.

## What would unblock the run

A permitted source must provide the real `splits_txt/basketball.txt`, or the official source must become eligible through an already configured HF login. The mirror owner can restore the missing metadata; alternatively, a subsequent instruction can explicitly permit another authoritative metadata source. Do not invent a basketball split from filenames, silently select a visual sample, or treat synthetic footage as a substitute.

No court labels are requested at this point: the real footage has not reached registration. The game-level DEV/EVAL split, TrackEval metrics, downstream smoke test, and video/post deliverables remain unexecuted. No GitHub push occurred.

## Verification environment note

The source checker itself ran twice successfully to its expected acquisition-failure exit, and its eight source-selection tests passed. The full existing CV test suite and a Git-diff check stalled in local file reads/mmap, were sampled, and were terminated rather than being reported as passing. See `runs/real-01/SOURCE_CHECKS.md`. No cache/Git objects or user data were deleted to work around this condition.
