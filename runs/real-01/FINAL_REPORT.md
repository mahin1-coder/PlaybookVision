# Overnight real-footage run — preflight stop

The external drive is available and writable, but the real video is missing at the required path. Per the explicit preflight rule, processing stopped before baseline analysis. There are no honest EVAL metrics or demo to deliver yet; the next action is to place the real clip at the path in NEEDS_HUMAN.md and rerun.

## Confirmed preflight

Both saved executions of [scripts/real_preflight.py](../../scripts/real_preflight.py) found the same blocking input failure. [PREFLIGHT_1.md](PREFLIGHT_1.md) and [PREFLIGHT_2.md](PREFLIGHT_2.md) preserve the results. The second execution measured 12.700 GB free on the Mac. External write/fsync succeeded and the owned temporary probe was removed. The synthetic fixture checksum is unchanged.

## EVAL status

| Stage | Honest result |
| --- | --- |
| Shots | Not run; no main-view percentage or real-frame review |
| Court | Not run; no acceptance/error metrics or alignment overlays |
| Detect / track | Not run; no player/referee or 30-second identity review |
| Teams | Not run; no 50-crop accuracy estimate or contact sheet |
| Possessions / roles | Not run; no real timestamps or possession count |
| Clustering | Not run; no real-play claim |
| Fix loop | Not started; no thresholds or application source changed |

## Demo and LinkedIn deliverables

No `demo_DRAFT.mp4` or LinkedIn export was produced. The intended heavy-output directory remains `/Volumes/Untitled/playbookvision-data/runs/real-01/`. A post draft must wait for actual results so it does not imply the existing synthetic demonstration validates broadcasts. No GitHub push occurred.

## Human action

Copy the real broadcast to `/Volumes/Untitled/playbookvision-data/real_game_01.mp4` and rerun the brief. See [NEEDS_HUMAN.md](../../NEEDS_HUMAN.md). Court labels have not been requested because no real court images were evaluated.
