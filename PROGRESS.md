# PlaybookVision progress

Implementation and final autonomous checks are in progress. The full pixel-based synthetic pipeline already produces all requested outputs. The original CAV application is preserved.

Current runnable example:

```bash
pip install -e '.[test]'
python scripts/synthetic_demo.py --out runs/end-to-end
pbv run data/sample.mp4 --config data/synthetic.yaml --out runs/end-to-end
```

Current outputs: `runs/end-to-end/demo.mp4`, `tracking.parquet`, `possessions.json`, `playbook/index.json`, `playbook/play_000/diagram.mp4`, and `synthetic_evaluation.json`.

Initial pixel-based synthetic measurements: 2,160/2,160 player positions matched (100% coverage), mean coordinate error 0.2773 ft, p95 0.4580 ft, maximum 0.6805 ft, ball mean error 0.2768 ft. Three possessions produce one HDBSCAN cluster. Registration: three manual anchor frames, 213 ORB/RANSAC-propagated frames, 16 rejected camera-cut frames. These are functional synthetic results, not broadcast accuracy claims.

Unseeded classical registration on the first synthetic frame: line residual 0.1194 ft; recovered outer corners are within approximately 0.5 ft of ground truth. An earlier flow-only propagation smoke test accepted all 216 frames with p95 inlier fit residual 0.0581 ft.

An initial integration cache assertion failed while package source was being edited during its run: code fingerprints correctly invalidated the cache. Re-run final checks without concurrent code edits. A host PyArrow CPU-probe warning is emitted by this sandbox; parquet reads/writes work.

## Build checkpoints

1. **Scaffold and executable baseline complete.** The initial implementation predated receipt of the autonomous brief; this checkpoint includes the working package, config/CLI, every stage, synthetic generator, annotation/training/evaluation utilities, documentation, and 27 passing tests. Full `pbv run data/sample.mp4 --config data/synthetic.yaml --out runs/end-to-end` succeeds. The next checkpoints harden each requested stage without introducing broken intermediate releases.
2. **Detection, tracking, and overlay validated.** Added pixel-component, stable jersey/referee, gap-boundary, and overlay checks. All 31 tests pass. The full sample pipeline succeeds and all ten stage caches are reused. Default broadcast inference remains pretrained YOLO; the synthetic backend is explicitly selected only by the synthetic config.
3. **Court registration and projection validated.** Added an unseeded classical recovery test (all four corners within 1 ft), straight-motion smoothing checks, typed geometry interfaces, and frame-skipping in the labeling UI. All 33 tests pass; full sample pipeline succeeds. A separate 12-frame CLI run without manual calibration succeeds in `runs/classical/`. Synthetic first-shot identity evaluation matches all 720 labeled player boxes with zero ID switches, misses, or false positives (`runs/end-to-end/id_evaluation.json`).
4. **Team assignment validated.** Added tests with 20% opposite-jersey crop contamination, reference-to-name mapping, per-track vote consistency, and ball labeling. Identical appearances now fail with a clear error before KMeans. All 35 tests pass; full sample pipeline succeeds. The unseeded 12-frame court run has 100% valid frames and p95 coordinate error 0.767 ft on independent projected checkpoints.
5. **Possessions and roles validated.** Added sustained-uncertainty termination, visible-ball ambiguity resolution, and rejection of long player occlusions rather than inventing role trajectories. All 38 tests pass; full sample pipeline succeeds with all stage caches reused. The sample retains three possessions and a `3×5×2×32` role tensor.
6. **Clustering, actions, and playbook validated.** Added direct HDBSCAN family-separation, defender-dependent ball-screen, close handoff, and Horns-name checks. All 42 tests pass; full sample pipeline succeeds and reuses every stage cache. The playbook contains an actual member medoid, source possession IDs, per-member events, action frequencies, and an animated coaching diagram. Ruff and formatting checks pass.
7. **Showcase composer complete.** The opening now states “Broadcast in -> Playbook out.” All 42 tests pass; the full sample pipeline regenerates a 1920×1080 split-screen showcase with fading trails, team labels, title cards, and the ending medoid playbook montage in `runs/end-to-end/demo.mp4`. The coaching animation is `runs/end-to-end/playbook/play_000/diagram.mp4`.

## Current limitations, by impact

1. Real basketball footage has not been supplied. YOLO ball recall, unseeded cropped-court registration, team mapping, and offensive segmentation need real-video evaluation.
2. Court colors/lines cannot reliably distinguish a full-court replay from live action. Camera cuts reset IDs and can split actual possessions.
3. Occlusions, missed balls, gray referee uniforms, and similar jersey colors can cause gaps or ID switches. There is no jersey-number identity yet.
4. Tactical names are heuristics. Learned court keypoints require a separately labeled training set. DTW distances scale quadratically with possession count.

## Next actions when you return

1. Run a short real broadcast with known jersey colors and manually check court anchors/registration before processing a full game.
2. Label about 200 diverse court frames and train the supplied 27-keypoint model; reserve separate games/shots for validation.
3. Label a short real clip for identities and held-out landmarks, then measure ID switches and court error and tune thresholds.
