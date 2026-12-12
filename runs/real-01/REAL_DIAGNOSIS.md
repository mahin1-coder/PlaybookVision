# Real-footage baseline diagnosis

The baseline runs, but its court coordinates are not trustworthy. Visual inspection found severely misplaced court templates despite small internal fit residuals. Generic person detection includes referees and spectators, and identities fragment. The playbook output is a smoke test, not a recovered tactical playbook.

## Scope and evidence

EVAL only: 15 GT-backed clips, 3 held-out games, 11829 source frames. Games were split before experiments (seed 42). Every source frame is scored; missing predictions remain false negatives. GT-backed EVAL consists of FIBA/college broadcasts, not an NBA benchmark. Other official-test clips have no public GT and are not in these metrics.

Frozen baseline: original stage-8 source `4d91f4bd51d9402b646e7a42e9beb89ffc167092`, MPS inference. Metric reruns are byte-identical; SHA-256 `6d7f1be1333d2d3637bb886cfad709783fb87cdd2ac7a59b22642834b4ecb660`. CPU is supported but these corpus results used MPS. No CUDA hardware was available.

Metric files: `/Volumes/Untitled/playbookvision-data/runs/real-01/metrics-baseline-eval`. Detailed definitions: `docs/REAL_EVALUATION.md`. Raw data and all large evidence stay on the external drive.

## Shots

Main view: 99.92% of all EVAL frames. Fixed blind spot check: 20/20 correct. All visually sampled frames were main view, so this sample does not validate rejection of crowds, replays or close-ups.

Contact sheet: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/shot_sheet_20.jpg`. Labels and predictions: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/baseline-mps-visual-score.json`.

Misclassifications: none in this sample.

## Court registration

Accepted homographies: 95.52% of main-view frames. Median internal fit/propagation residual: 0.0749 template feet. Accepted matrices with an inverse projective horizon inside the court rectangle: 9033. **Acceptance and small internal residuals are not court accuracy.**

Independent Hough-intersection consistency diagnostic: 150 sampled accepted frames, 1995 detected intersections, 107 automatic matches within the fixed 30-pixel gate (at width 640). Conditional median residual: 18.9063 pixels / 9.4125 template feet. This unlabeled nearest-template diagnostic has uncertain correspondences and selection bias; no true court reprojection accuracy can be reported without independent court labels.

Diagnostic JSON: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-eval-line-intersections.json`. The ten first-EVAL overlays below were opened and reviewed; all showed gross misalignment. Review: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_review.json`.

- 0.96s, frame 24: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000024.png`
- 4.48s, frame 112: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000112.png`
- 8.04s, frame 201: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000201.png`
- 11.60s, frame 290: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000290.png`
- 15.16s, frame 379: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000379.png`
- 18.72s, frame 468: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000468.png`
- 22.28s, frame 557: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000557.png`
- 25.84s, frame 646: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000646.png`
- 29.40s, frame 735: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000735.png`
- 32.96s, frame 824: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000824.png`

Manual calibration was not performed: the later instruction explicitly prohibits self-created court labels/manual clicks. A published-model plus propagation candidate is being evaluated instead. An unlabeled, DEV-only 200-frame pool and instructions have been prepared for future independent annotation; see NEEDS_HUMAN.md.

## Detection and tracking

Detection at IoU 0.5: precision 31.39%, recall 72.86%; 82082 matches, 179439 unmatched detections, 30568 missed GT boxes. Average player detections per source frame: 22.108. Average retained player-track rows per source frame: 9.261.

Official TrackEval: HOTA 26.13, MOTA 29.15, IDF1 26.53, ID switches 1087. Scores use the full GT-backed EVAL cohort. Unmatched detections are the requested referee/off-court proxy; they also include duplicates/localization errors, so they are not a pure referee count.

Fixed 30-second EVAL window (`v_-6Os86HzwCs_c001`, frames 0–749): official ID switches 63. Saved video: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-window-review/review.mp4`. The video was visually reviewed throughout the window: T1/T8 are referees at 2.04s, T3 is sideline staff, T14 is off court. Visible fragmentation examples: GT3 T22→T31 (frames 151→201), GT5 T4→T38 (151→251), GT9 T12→T30→T61 (151→301→501). These are examples, not a manual count of every official switch. Review: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-window-review/visual_review.json`.

## Team assignment

Fixed 50 random GT-player crops: 1 unratable; 27/49 correct on ratable crops, counting unmatched tracks as wrong (55.10%). Conditional on a matched track: 30 crops, accuracy 90.00%. Strict all-50 rate with the unratable crop counted wrong: 54.00%.

Contact sheets: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/team_crops_1.jpg`, `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/team_crops_2.jpg`. All crops were inspected. Crop 37 was too occluded to rate and was retained. Labels mean anonymous light/dark jersey groups, not verified named home/away teams. Mapping was fixed before candidate scoring; no per-clip label permutation is optimized against EVAL.

## Possession hypotheses

These are unvalidated geometry-based hypotheses. Bad court alignment, team errors, and ID switches can create false boundaries. Timestamps are local to each source clip; end times are exclusive. Anonymous Home/Away identities are not shared across games.

| Clip | Possession | Time (s) | Frames (inclusive) | Offense | End reason |
|---|---|---:|---:|---|---|
| v_-6Os86HzwCs_c001 | possession_0000 | 1.72–8.68 | 43–216 | Home | offense_change |
| v_-6Os86HzwCs_c001 | possession_0001 | 8.68–26.96 | 217–673 | Away | offense_change |
| v_-6Os86HzwCs_c001 | possession_0002 | 26.96–32.96 | 674–823 | Home | end_of_segment |
| v_-6Os86HzwCs_c003 | possession_0000 | 6.48–11.24 | 162–280 | Home | offense_change |
| v_-6Os86HzwCs_c003 | possession_0001 | 11.24–16.12 | 281–402 | Away | end_of_segment |
| v_-6Os86HzwCs_c007 | possession_0000 | 6.00–16.12 | 150–402 | Home | uncertain_offense |
| v_-6Os86HzwCs_c007 | possession_0001 | 17.76–22.00 | 444–549 | Home | end_of_segment |
| v_-6Os86HzwCs_c009 | possession_0000 | 9.16–19.40 | 229–484 | Home | offense_change |
| v_00HRwkvvjtQ_c001 | possession_0000 | 2.04–8.84 | 51–220 | Home | camera_cut |
| v_00HRwkvvjtQ_c001 | possession_0001 | 23.92–36.08 | 598–901 | Away | uncertain_offense |
| v_00HRwkvvjtQ_c001 | possession_0002 | 38.96–46.48 | 974–1161 | Home | end_of_segment |
| v_00HRwkvvjtQ_c003 | possession_0000 | 17.12–26.12 | 428–652 | Home | camera_cut |
| v_00HRwkvvjtQ_c003 | possession_0001 | 26.72–32.24 | 668–805 | Home | camera_cut |
| v_00HRwkvvjtQ_c003 | possession_0002 | 41.52–46.40 | 1038–1159 | Home | end_of_segment |
| v_00HRwkvvjtQ_c005 | possession_0000 | 1.60–12.08 | 40–301 | Home | camera_cut |
| v_00HRwkvvjtQ_c005 | possession_0001 | 13.68–18.64 | 342–465 | Away | offense_change |
| v_00HRwkvvjtQ_c007 | possession_0000 | 1.72–12.32 | 43–307 | Away | offense_change |
| v_00HRwkvvjtQ_c007 | possession_0001 | 12.32–16.16 | 308–403 | Home | uncertain_offense |
| v_00HRwkvvjtQ_c008 | possession_0000 | 34.88–38.48 | 872–961 | Home | end_of_segment |
| v_00HRwkvvjtQ_c011 | possession_0000 | 7.76–14.80 | 194–369 | Away | offense_change |
| v_00HRwkvvjtQ_c011 | possession_0001 | 14.80–18.84 | 370–470 | Home | offense_change |
| v_00HRwkvvjtQ_c011 | possession_0002 | 18.84–26.48 | 471–661 | Away | camera_cut |
| v_5ekaksddqrc_c001 | possession_0000 | 5.68–22.00 | 142–549 | Home | end_of_segment |
| v_5ekaksddqrc_c002 | possession_0000 | 17.08–24.08 | 427–601 | Away | uncertain_offense |
| v_5ekaksddqrc_c003 | possession_0000 | 3.16–24.64 | 79–615 | Away | uncertain_offense |
| v_5ekaksddqrc_c003 | possession_0001 | 30.12–36.72 | 753–917 | Home | uncertain_offense |
| v_5ekaksddqrc_c004 | possession_0000 | 2.72–32.96 | 68–823 | Home | end_of_segment |
| v_5ekaksddqrc_c005 | possession_0000 | 2.20–5.92 | 55–147 | Away | uncertain_offense |
| v_5ekaksddqrc_c005 | possession_0001 | 17.08–24.40 | 427–609 | Home | uncertain_offense |
| v_5ekaksddqrc_c005 | possession_0002 | 28.64–34.00 | 716–849 | Away | uncertain_offense |

## Highest-impact problems

1. **Court geometry:** accepted but visibly wrong homographies invalidate metric positions, possession direction, roles and diagrams. Low fitting residuals concealed semantic misregistration.
2. **Player discrimination:** generic person detection admits referees/spectators and misses on-court players. A ten-track cap cannot repair that input.
3. **Identity continuity and insufficient tactical evidence:** fragmentation undermines five-player trajectories; short clips and unlabeled possessions cannot establish recurring real plays.

Detailed possession index: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-possessions.json`. No thresholds were adjusted using EVAL. Candidate results belong in FINAL_REPORT.md after the fixed no-regression gate.
