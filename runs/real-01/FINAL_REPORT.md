# PlaybookVision — real-footage final report

PlaybookVision runs MP4/MOV broadcasts without per-video setup and retains image-space tracking when calibration is unavailable. Automatic court registration remains the main failure: 9.53% acceptance on scored EVAL and 0.00% on 18 additional held-out clips. This research release does not yet deliver reliable 2D reconstruction on arbitrary broadcasts or a real offensive playbook. The DRAFT showcase uses selected accepted intervals; its footage is not representative of average court coverage.

EVAL: 15 clips / 3 held-out games / 11829 frames
Detection @ IoU 0.5: precision 95.95% | recall 90.75%
Tracking: HOTA 44.53 | MOTA 88.45 | IDF1 45.29 | ID switches 824
Court: 9.53% of main-view frames accepted; accuracy unverified
Extra unscored EVAL: court acceptance 0.00% across 18 clips

Source repository: https://github.com/mahin1-coder/PlaybookVision. The footage and large artifacts stay on the external drive; dataset content is not redistributed in Git. LinkedIn video: `/Volumes/Untitled/playbookvision-data/runs/real-01/linkedin.mp4`; draft demo: `/Volumes/Untitled/playbookvision-data/runs/real-01/demo_DRAFT.mp4`.

## Scope and measurement discipline

The fixed seed-42 split groups entire video IDs, not adjacent clips. All 11829 frames of all 15 publicly GT-backed EVAL clips are scored, including missing predictions. These clips represent 3 games, covering FIBA/college footage rather than an NBA accuracy benchmark. The broader dataset contains 80 basketball clips / 18 games; 50 official-test clips have no public GT. The download, hashes and exact split are in INPUT.md and SPLIT.md.

The player detector is trained only on published DEV boxes. Internal weight selection uses a separate DEV game; input-size selection uses DEV only. No court labels were invented or clicked. Published pretrained models can have unknown training overlap with the underlying broadcasts; game holdout here is a holdout from our own training/tuning, not a proof of globally disjoint pretraining. No external-dataset generalization claim is made. EVAL is reused for the declared keep/reject gate across the reported trials; these are validation estimates, not a separate untouched final test.

Official TrackEval revision: `12c8791b303e0a0b50f753af204249e622d0281a`. HOTA is averaged over its standard 19 localization thresholds; MOTA/IDF1 use the official implementation. Detection precision/recall use one-to-one matching at IoU 0.5, not mAP. Metrics were recomputed twice from saved predictions and matched exactly. Best metric SHA-256: `23fabaf8e7c54088621be80f0e61b356278709e0fe7d6c3557b98fa592b7335c`. Inference used Apple MPS; CPU compatibility is tested separately. CUDA is implemented but was not hardware-tested.

## Baseline → selected version

| Metric | Immutable baseline | Selected version |
|---|---:|---:|
| Detection precision @ IoU 0.5 | 31.39% | 95.95% |
| Detection recall @ IoU 0.5 | 72.86% | 90.75% |
| HOTA | 26.13 | 44.53 |
| MOTA | 29.15 | 88.45 |
| IDF1 | 26.53 | 45.29 |
| ID switches | 1087 | 824 |
| Court acceptance / main-view frames (not accuracy) | 95.52% | 9.53% |
| Accepted matrices with inverse horizon inside court | 9033 | 0 |

Lower court acceptance can reflect deliberate rejection of bad estimates. The baseline accepted many visibly invalid matrices; acceptance alone is not an accuracy target. The selection gate checks detection/tracking and fixed visual-audit non-regression, then inspects court evidence. It does not reward a high count of invalid projections.

## Fix rounds and rejected attempts

### Round 1: Classical geometry rejection checks

**REJECTED on DEV** — Accepted overlays remained grossly misaligned. No EVAL trial was run.

Inverse-pole and floor checks did not resolve Hough/template ambiguity.

- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round1-dev/decision.json`

### Round 2: Published planar-grid calibration plus bounded propagation

**REJECTED standalone** — ID switches rose from 1087 to 1209. Better detection and lower invalid-projection acceptance did not satisfy the declared non-regression gate.

Train-only KaliCalib weights, fixed DEV evidence checks and floor-motion RANSAC propagation replace blind classical acceptance. No default/mean homography is substituted when calibration fails.

| EVAL metric | Before | Candidate |
|---|---:|---:|
| Detection precision @ IoU 0.5 | 31.39% | 55.33% |
| Detection recall @ IoU 0.5 | 72.86% | 87.84% |
| HOTA | 26.13 | 32.46 |
| MOTA | 29.15 | 53.25 |
| IDF1 | 26.53 | 30.72 |
| ID switches | 1087 | 1209 |
| Court acceptance / main-view frames (not accuracy) | 95.52% | 9.53% |
| Accepted matrices with inverse horizon inside court | 9033 | 0 |

- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round2/decision.json`
- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round2/eval-gate/gate.json`

### Round 3: DEV-trained on-court detector and native-640 coupled pipeline

**ACCEPTED** — The coupled candidate improved all declared detection/tracking metrics and fixed-population visual-audit scores versus the original baseline. This does not isolate a causal improvement from court calibration alone.

YOLO11n was fine-tuned only on DEV boxes, with one separate DEV validation game. A DEV-only resolution probe selected native 640 inference; the earlier 1280 sweep was partial and was never evaluated on EVAL. Separate COCO ball detection and calibration abstention remain integration dependencies. Conditional team accuracy fell on a larger, different matched subset; end-to-end fixed-population accuracy improved.

| EVAL metric | Before | Candidate |
|---|---:|---:|
| Detection precision @ IoU 0.5 | 31.39% | 95.95% |
| Detection recall @ IoU 0.5 | 72.86% | 90.75% |
| HOTA | 26.13 | 44.53 |
| MOTA | 29.15 | 88.45 |
| IDF1 | 26.53 | 45.29 |
| ID switches | 1087 | 824 |
| Court acceptance / main-view frames (not accuracy) | 95.52% | 9.53% |
| Accepted matrices with inverse horizon inside court | 9033 | 0 |

- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3/decision.json`
- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3/eval-gate/gate.json`
- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3/cohort-overlays/visual_review.json`

### Round 4: Separate low-confidence association stream

**REJECTED and reverted** — Small DEV gains failed to generalize: EVAL HOTA, MOTA, IDF1, ID switches and end-to-end team accuracy regressed against round 3.

Preserved low-confidence observations for ByteTrack before the output cap while keeping primary detection evaluation unchanged. The implementation and regression witness remain archived; production defaults were restored to round 3.

| EVAL metric | Before | Candidate |
|---|---:|---:|
| Detection precision @ IoU 0.5 | 95.95% | 95.95% |
| Detection recall @ IoU 0.5 | 90.75% | 90.75% |
| HOTA | 44.53 | 44.43 |
| MOTA | 88.45 | 88.32 |
| IDF1 | 45.29 | 44.98 |
| ID switches | 824 | 857 |
| Court acceptance / main-view frames (not accuracy) | 9.53% | 9.53% |
| Accepted matrices with inverse horizon inside court | 0 | 0 |

- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round4/decision.json`
- Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round4/eval-gate/gate.json`

## Stage diagnosis on EVAL

**Shots:** 99.92% of source frames classified as main view. Blind sample: 20/20 correct. All sampled images were main views, so this does not establish close-up/replay/crowd rejection accuracy. Misclassifications in the fixed sample: 0. Contact sheet: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/shot_sheet_20.jpg`.

**Court:** 9.53% of main-view frames accepted. Median internal fit/propagation residual: 0.07285730912879272 template feet. This is not independent court accuracy. Hough-intersection consistency: 79 sampled accepted frames, 167 automatic gated matches; conditional median 7.045208910165831 pixels at width 640 / 0.9443841974415222 template feet. The correspondences are unlabeled, may extrapolate visible Hough segments, and are conditional on a 30-pixel match gate. No true court-coordinate reprojection accuracy is available.

**Detection/tracking:** 9.007 primary player detections per source frame; 4312 unmatched detections and 10424 missed GT boxes. GT-unmatched detections proxy referee/off-court false positives but also include duplicates/localization errors. Primary detection metrics use the declared 0.25 threshold. The selected version uses primary player detections for association; the separate low-confidence repair was rejected. Every emitted track, including short interpolated gaps, is scored by TrackEval. A ten-player output cap does not prove that all ten are actual players.

**Teams:** fixed 50 GT-player crops, 1 unratable. Ratable end-to-end result: 37/49 = 75.51% (unmatched tracks count wrong). Matched-track-only result: 82.22% on 45 crops. Strict all-50 result, counting the unratable crop wrong: 74.00%. The baseline conditional score was 90.00% on only 30 matched crops; the selected conditional score is lower on a different, larger matched subset. The declared gate uses the fixed-population end-to-end score, which improved from 27/49 to 37/49. This does not establish a better color classifier in isolation. These are visually reviewed anonymous light/dark jersey groups, not roster/team-name accuracy. Crop 37 was occluded and retained rather than replaced. Contact sheets: `/Volumes/Untitled/playbookvision-data/runs/real-01/visual-eval/team_crops_1.jpg` and `team_crops_2.jpg`.

**Possessions/roles:** 2 unvalidated possession hypotheses; 0 usable five-role tensors; exclusions: `{"insufficient_track_coverage": 2}`. There are no possession/role labels, so counts are not accuracy.

**Clustering:** insufficient data (0 possessions). 0 per-clip clusters were produced as a smoke test only. Anonymous teams are never pooled across games. No cluster is presented as an authentic offensive play.

**Ball:** candidates and floor-plane projections are available, but SportsMOT supplies no ball GT. Ball accuracy and height are unmeasured; an elevated ball cannot be accurately placed on the floor from its image center alone.

## Per-game EVAL results

| Game | Clips | Precision | Recall | HOTA | MOTA | IDF1 | ID switches | Court accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v_-6Os86HzwCs | 4 | 93.52% | 87.75% | 45.56 | 84.77 | 51.25 | 164 | 8.08% |
| v_00HRwkvvjtQ | 6 | 95.88% | 91.56% | 42.32 | 88.87 | 40.45 | 399 | 0.00% |
| v_5ekaksddqrc | 5 | 97.39% | 91.37% | 46.61 | 89.95 | 48.22 | 261 | 22.34% |

## Fixed 30-second tracking review

Source `v_-6Os86HzwCs_c001`, frames 0–749, 0–30s: official ID switches 45, HOTA 45.15, MOTA 88.62, IDF1 51.26. These are window metrics, separate from the full-cohort headline scores. The same baseline window had 63 official switches. The prediction/GT diagnostic video is not used in the public showcase.

Review video: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3-window-review/review.mp4`; visual review: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3-window-review/visual_review.json`.

- The previously obvious gray-shirt referee boxes at source 2.04s are suppressed, but unmatched detections remain near the sidelines and during partial occlusion.
- Identity continuity is still weak: the yellow player GT3 is T3 at source frame 101 (4.04s) and T21 at frame 151 (6.04s).
- During the pan, GT6 changes T18 at source frame 201 (8.04s) to T30 at frame 251 (10.04s); GT5 changes T10 to T29 over the same sampled frames.
- A red unmatched T31 box remains near the far sideline/referee/advertising-board region at source 14.04s. GT-unmatched boxes are a proxy, not a pure referee count.

## Extra held-out games without public GT

Operational checks on 18 additional EVAL clips / 4 games / 12478 frames: 18 complete, 0 failed, 0 missing. Court acceptance: 0.0% of main-view frames. This is coverage, not accuracy. No detection precision/recall, HOTA, MOTA, IDF1 or ID switches can be scored without GT. These clips are not added to the headline accuracy cohort.

Per-clip coverage and failures: `/Volumes/Untitled/playbookvision-data/runs/real-01/best-unscored-summary.json`. This adds game diversity within SportsMOT; it is not an external-dataset validation.

## Possession timestamp index

Times are local to each source clip; end times are exclusive. Team identities are anonymous and local to a video. These are hypotheses for inspection, not validated boundaries.

| Clip | Possession | Start–end seconds | Offense |
|---|---|---|
| v_5ekaksddqrc_c002 | possession_0000 | 5.00–10.48 | Away |
| v_5ekaksddqrc_c005 | possession_0000 | 18.00–22.84 | Away |

## Generalization and interface checks

```json
{
  "scope": "Interface/CPU/container-format check on one short DEV excerpt and a synthetic negative, not a new-game accuracy benchmark.",
  "cases": [
    {
      "case": "cpu-mp4",
      "input": "/Volumes/Untitled/playbookvision-data/runs/real-01/generalization/real-dev.mp4",
      "input_metadata": {
        "fps": 25.0,
        "frames": 127,
        "width": 1280,
        "height": 720,
        "decodes": true
      },
      "returncode": 0,
      "expected_returncode": 0,
      "no_per_video_config": true,
      "passed": true,
      "artifacts_present": true,
      "demo": {
        "fps": 25.0,
        "frames": 279,
        "width": 1920,
        "height": 1080,
        "decodes": true
      },
      "calibration_abstention_message": true
    },
    {
      "case": "auto-mov",
      "input": "/Volumes/Untitled/playbookvision-data/runs/real-01/generalization/real-dev.mov",
      "input_metadata": {
        "fps": 25.0,
        "frames": 127,
        "width": 1280,
        "height": 720,
        "decodes": true
      },
      "returncode": 0,
      "expected_returncode": 0,
      "no_per_video_config": true,
      "passed": true,
      "artifacts_present": true,
      "demo": {
        "fps": 25.0,
        "frames": 279,
        "width": 1920,
        "height": 1080,
        "decodes": true
      },
      "calibration_abstention_message": true
    },
    {
      "case": "no-court",
      "input": "/Volumes/Untitled/playbookvision-data/runs/real-01/generalization/no-court.mov",
      "input_metadata": {
        "fps": 25.0,
        "frames": 50,
        "width": 640,
        "height": 360,
        "decodes": true
      },
      "returncode": 1,
      "expected_returncode": 1,
      "no_per_video_config": true,
      "passed": true,
      "clear_message": true,
      "diagnostics_present": true
    }
  ],
  "all_passed": true,
  "all_stages_reused_on_identical_run": true,
  "CUDA": "not hardware-tested",
  "large_evidence": "/Volumes/Untitled/playbookvision-data/runs/real-01/generalization"
}
```

Full local regression suite: 63 tests passed. Test log: `/Volumes/Untitled/playbookvision-data/runs/real-01/tests/release-full-suite.log`. Synthetic coordinate/role/DTW tests are functionality checks and do not validate real-video tactical accuracy. Model-download integrity, no-court failure behavior, cache reuse and packaging are also checked; see the saved verification artifacts.

## Honest failure examples and visual review

- **baseline court (EVAL):** A small internal residual coexists with a grossly misplaced template; this accepted baseline projection is not trustworthy. Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/baseline-mps/v_-6Os86HzwCs_c001/diagnostics/court_overlay_000024.png`.
- **selected court geometry (EVAL):** The accepted FIBA estimate is only coarse: the green NBA three-point arc visibly differs from the black FIBA marking. No labeled geometric accuracy is claimed. Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3/cohort-overlays/court_overlay_00_v_-6Os86HzwCs_c001_000150.png`.
- **selected court coverage (EVAL):** This held-out clip has no accepted court frames. Player image tracks continue while world coordinates remain invalid. Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/failure-examples/court_unavailable.png`.
- **selected tracking (EVAL):** The inspected 4s/6s samples show GT3 changing from T3 to T21. This witness illustrates fragmentation; the full fixed 30-second window has 45 official switches. Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/failure-examples/identity_fragmentation.png`.
- **selected team assignment (EVAL):** Visible jersey-group mistakes and unmatched players remain in the fixed blind crop audit. Crop 37 remains unratable and was not replaced. Evidence: `/Volumes/Untitled/playbookvision-data/runs/real-01/round3/team-audit/team_audit_2.png`.

## Remaining problems and exact next steps

1. Court registration remains the main limit on an end-to-end playbook. Use the externally prepared, unlabeled 200-frame DEV pool to obtain independent court annotations; train a landmark model across NBA/FIBA/college markings, then evaluate on separately labeled unseen games. Do not manufacture labels from the current estimates. NEEDS_HUMAN.md lists the pool and instructions. No manual clicking is required to run the released tool.
2. Improve identity continuity through occlusion and camera motion using a properly licensed basketball-specific appearance model and longer disjoint-game evaluation. Preserve the existing benchmark and report any detection/recall/coverage tradeoffs.
3. Collect longer possessions with validated offense, ball events and team identity before claiming recurring sets, role accuracy or authentic play names. Short SportsMOT clips remain smoke tests.

The original iCloud checkout is retained as a backup. Active source is `/Users/m.mahin/Developer/PlaybookVision`; full reachable Git history was recovered and checked with git fsck. The generated virtual environment was rebuilt rather than copied byte-for-byte; see MIGRATION.md. All large outputs remain under `/Volumes/Untitled/playbookvision-data/`. No footage or annotations were added to Git, and no LinkedIn post was sent.

Footage: SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0. See INPUT.md and THIRD_PARTY.md for source revisions, licenses and citations.
