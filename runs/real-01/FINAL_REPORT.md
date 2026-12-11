# SportsMOT run — stopped at acquisition

The requested public mirrors expose mixed-sport sequences but omit the required basketball category map. Both the file URL and directory API return 404 for each mirror. No existing Hugging Face login was found, so the gated source was not attempted. Per the explicit Step 0 rule, the run stopped without downloading unclassified footage, inventing labels, or reporting unsupported EVAL numbers.

## Confirmed evidence

`scripts/check_sportsmot_sources.py` was run twice. Both records agree:

- `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-1.json`
- `/Volumes/Untitled/playbookvision-data/sportsmot/acquisition-check-2.json`

See [INPUT.md](INPUT.md) for source, license, citation, payload-size status, and checksum evidence, and [NEEDS_HUMAN.md](../../NEEDS_HUMAN.md) for exact errors and the access/metadata condition that would unblock the task. No original footage or synthetic fixture was deleted or overwritten.

## EVAL and fixes

No game-level split, detector/tracker metrics, court acceptance/error metrics, team labels, possessions, or real-play clusters were produced. There is no before/after fix result. Pipeline thresholds and application source were not changed. The new source-check script refuses invalid/duplicate category identifiers and respects the requested repository order and official-login condition.

## Requested LinkedIn deliverables

- `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin.mp4`: **not created**.
- `runs/real-01/LINKEDIN_POST.md`: a blocked-status note only, **not a ready-to-publish post**.

A video with real EVAL numbers or a metric-bearing promotional post cannot be produced honestly without a valid evaluation corpus. No posting or GitHub push occurred.
