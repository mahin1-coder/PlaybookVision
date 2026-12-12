# Real-footage evaluation

This study uses SportsMOT basketball footage and published on-court-player boxes. It does not provide ball, team, possession, play, or court-calibration ground truth. The source footage and annotations remain external.

## Source and split

See `runs/real-01/INPUT.md` for pinned mirror revisions, the SHA-256 manifest, conversion settings, license and citation. `runs/real-01/SPLIT.md` records the fixed game-level split. All clips sharing the video ID before `_cNNN` stay together. Missing official-test GT is disclosed; those clips cannot contribute to supervised detection or tracking metrics.

The acquisition scripts under `scripts/sportsmot/` preserve the actual research workflow and its authorized external-drive paths. They record visual sport categorization, retries, quota backoff, downloads, conversion, and two complete hash passes. The official public repo did not contain the requested basketball sequence list, so the permitted visual fallback was used. No court keypoint annotations were created.

## Immutable experiments

```bash
python scripts/freeze_pipeline.py --out .candidate-example --evidence /path/to/evidence
python scripts/run_sportsmot_corpus.py \
  --data /path/to/sportsmot --out /path/to/results \
  --source /absolute/path/to/.candidate-example \
  --gt-only --partition DEV --until project --device cpu
```

Use `--partition EVAL` only after freezing choices on DEV. Corpus status preserves failed sequences. Do not compare a partially processed cohort to a completed one. The baseline is the original pipeline source; later local edits cannot change its running jobs.

## Metrics

```bash
python scripts/evaluate_sportsmot.py \
  --data /path/to/sportsmot --runs /path/to/results \
  --out /path/to/metrics --partition EVAL --trackeval /path/to/TrackEval
```

Detection is micro precision/recall at IoU 0.5 after the detector stage's person/referee/court filters and before the track occupancy cap. Matching maximizes valid match count first, then IoU. It is not mAP. GT-unmatched predictions are the requested referee/off-court proxy; they also include duplicate and localization errors.

Tracking uses official TrackEval HOTA, CLEAR MOTA/ID switches, and Identity IDF1 on `tracks.parquet`, including explicitly interpolated gaps. Frame indexes become MOT one-based indexes. Per-game summaries use the evaluator's own sequence-combination functions. Every GT-backed EVAL sequence and every source frame is retained; missing predictions are empty predictions, not excluded examples. DEV-only named subsets are available for debugging; the evaluator refuses named EVAL subsets.

The pinned research evaluator is JonathonLuiten/TrackEval commit `12c8791b303e0a0b50f753af204249e622d0281a`. A compatibility shim restores deprecated NumPy dtype aliases without changing metric formulas. Perfect-track and known identity-swap fixtures test the integration. An optional BURST dependency warning does not affect the MOTChallenge metrics.

Court acceptance is a coverage statistic, not calibration accuracy. Internal model/propagation fitting residuals reuse inferred correspondences. `scripts/evaluate_court_lines.py` adds an explicitly unlabeled line-intersection/template consistency diagnostic with match counts. Neither establishes true court-coordinate error. Directly inspect projected-template overlays; a small fitting residual can coexist with a visibly wrong court.

## Visual checks

`prepare_evidence.py` samples fixed blind shot frames and GT-player crops before viewing predictions. Jersey labels are visual dark/light groups; anonymous-team mapping is fixed by the algorithm's ordering. One-to-one GT/prediction correspondence is used. Unmatched samples count as wrong, and unratable crops remain disclosed in the total denominator.

`make_window_review.py` chooses a fixed EVAL clip and its first 30 seconds. The diagnostic video displays prediction IDs and matched GT IDs for inspection only. It is never an input to the pipeline or a public demo. Official identity switches and visible fragmentation examples remain separate measurements.

Repeat every measurement script and save matching outputs before quoting a number. Preserve source manifests, raw evaluator results, failed runs, and visual review records. Do not tune on EVAL.

## Training and limits

`train_sportsmot_players.py` uses published DEV player boxes, with a game-separated internal DEV validation set. The training manifest records selected frames and GT hashes; no EVAL image is used for training or checkpoint selection. This does not create court annotations.

`prepare_court_labeling.py` prepares a future DEV-only labeling pool marked **UNLABELED**. Missing labels must not be treated as negative examples. Independent court labels are needed before claiming metric calibration accuracy. A short SportsMOT clip is a possession/role/clustering smoke test, not proof of a recovered real playbook. Held-out-game results do not establish accuracy on every league, arena, close-up, replay, or broadcast format.
