# PlaybookVision — final progress

All eight build steps are complete on branch `codex/playbookvision`. The complete pixel-based synthetic pipeline runs successfully, all **42 pytest tests pass**, Ruff and formatting checks pass, and the package wheel builds. The existing CAV application is preserved. No paid APIs were used. No real broadcast video was supplied; the results below are synthetic functional validation.

## Outputs ready to inspect

| Artifact | Path |
| --- | --- |
| 1080p showcase, 24.08 seconds at 12 FPS | `runs/end-to-end/demo.mp4` |
| Split-screen preview | `runs/end-to-end/preview.jpg` |
| Final tracking in NBA feet | `runs/end-to-end/tracking.parquet` |
| Three offensive possessions | `runs/end-to-end/possessions.json` |
| Ranked playbook: one repeated set, three members | `runs/end-to-end/playbook/index.json` |
| Medoid trajectory, source frame/track IDs, ball | `runs/end-to-end/playbook/play_000/prototype.npz` |
| Animated 1080p coaching diagram | `runs/end-to-end/playbook/play_000/diagram.mp4` |
| Coordinate, held-out homography, and ID metrics | `runs/end-to-end/evaluation.json` |
| Generated source video and independent truth | `data/sample.mp4`, `data/ground_truth.parquet` |
| Reproducible synthetic config and anchors | `data/synthetic.yaml`, `data/calibration.json` |
| Unseeded classical registration smoke run | `runs/classical/homographies.parquet` |
| Operating guide | `docs/PLAYBOOKVISION.md` |
| Assumptions and implementation choices | `DECISIONS.md` |

## Verified measurements

- Player coverage: **2,160 / 2,160 positions, 100%**. Mean error **0.277 ft**, p95 **0.458 ft**, maximum **0.681 ft**; every matched position is within 3 ft.
- Ball coverage: **100%**. Mean ground-plane error **0.276 ft**.
- Held-out homography evaluation: **15 non-anchor frames, 405 landmarks**, no rejected evaluation frames; RMSE **0.297 ft**, p95 **0.417 ft**.
- Identity: **0 within-shot switches**; 20 changes across the two intentional camera cuts, where ten player identities deliberately reset. The report separates these cases.
- Registration: 3 manual anchor frames, 213 ORB/RANSAC propagations, and 16 correctly excluded camera-cut frames. The independent 12-frame **unseeded classical** run accepts all frames and has p95 checkpoint error **0.767 ft**.
- Three possessions produce a `3 × 5 × 2 × 32` role tensor and one HDBSCAN cluster with a real member medoid. At most ten player rows appear in any frame.
- Export: `demo.mp4` is **1920 × 1080**, 289 frames, 12 FPS; coaching animation is 1920 × 1080, 36 frames, 12 FPS. Both are silent.
- Unchanged rerun: all ten stage caches reused. Tests also verify cache corruption recovery and forced rebuilds.

## Known issues, ranked by impact

1. **Real-video accuracy remains unmeasured.** Pretrained COCO YOLO cannot detect the fixture's drawn rectangles, so that explicitly synthetic config uses a pixel-color component detector. Real broadcasts use YOLO by default. Ball recall, cropped-court registration, team identity, and possession boundaries need a real broadcast trial.
2. **Court visibility and camera cuts limit continuity.** Unseeded classical geometry is ambiguous on cropped or heavily occluded courts; provide one manual anchor per shot or train the court keypoint model. Cuts reset IDs and split observed offensive segments. Court-color/line heuristics cannot reliably exclude full-court replays.
3. **Occlusion and identity limits.** No jersey-number recognition yet. Similar jerseys, solid-gray referee uniforms, and missing balls can cause gaps, wrong team votes, or ID switches. Player trajectories are sparse, with only short gaps interpolated. An airborne ball has only an approximate ground-plane position.
4. **Tactical labels are heuristics.** Screens, handoffs, and set names are geometric review aids. DTW is quadratic in possession count. The pose scaffold is ready but has no basketball-trained checkpoint bundled.

## Top three next actions in the morning

1. **Inspect the demo, then try a short real clip.** Install with `pip install -e '.[test]'` in Python 3.11, set jersey RGB references in a copy of `configs/playbookvision/default.yaml`, label a court anchor with `pbv label`, and run `pbv run real_clip.mp4 --config my.yaml --out runs/real`.
2. **Label about 200 diverse frames and train the court model.** Use `pbv label real_clip.mp4 --count 200 --out labels/court.json --dataset datasets/court`; press F to skip unsuitable frames. Split validation by game/shot, then run `python scripts/train_court.py --data datasets/court/court.yaml --device cpu` (or `--device 0` for CUDA).
3. **Measure a labeled real segment before scaling.** Create held-out landmarks and short-clip identity CSV labels, then run `pbv evaluate runs/real --landmarks labels/heldout.json --identities labels/ids.csv`. Use those results to tune registration thresholds, ball model, jersey mapping, and possession stability.

## Reproduce the completed synthetic run

```bash
python3.11 -m venv .venv-pbv
source .venv-pbv/bin/activate
pip install -e '.[test]'
python scripts/synthetic_demo.py --out runs/end-to-end
pbv run data/sample.mp4 --config data/synthetic.yaml --out runs/end-to-end
python scripts/evaluate_synthetic.py --data data --run-dir runs/end-to-end
python -m pytest -q
```

The generator creates data only when the sample is absent and refuses to overwrite an existing sample. Source video and generated outputs are ignored by Git; the generator, tests, configs, and code are committed. Earlier `runs/synthetic/` artifacts came from the preliminary injected-detection smoke test; **use `runs/end-to-end/` for the final non-injected results**.

## Build checkpoints

1. **Scaffold and executable baseline complete.** The initial implementation predated receipt of the autonomous brief; this checkpoint includes the working package, config/CLI, every stage, synthetic generator, annotation/training/evaluation utilities, documentation, and 27 passing tests. Full `pbv run data/sample.mp4 --config data/synthetic.yaml --out runs/end-to-end` succeeds. The next checkpoints harden each requested stage without introducing broken intermediate releases.
2. **Detection, tracking, and overlay validated.** Added pixel-component, stable jersey/referee, gap-boundary, and overlay checks. All 31 tests pass. The full sample pipeline succeeds and all ten stage caches are reused. Default broadcast inference remains pretrained YOLO; the synthetic backend is explicitly selected only by the synthetic config.
3. **Court registration and projection validated.** Added an unseeded classical recovery test (all four corners within 1 ft), straight-motion smoothing checks, typed geometry interfaces, and frame-skipping in the labeling UI. All 33 tests pass; full sample pipeline succeeds. A separate 12-frame CLI run without manual calibration succeeds in `runs/classical/`. Synthetic first-shot identity evaluation matches all 720 labeled player boxes with zero ID switches, misses, or false positives (`runs/end-to-end/id_evaluation.json`).
4. **Team assignment validated.** Added tests with 20% opposite-jersey crop contamination, reference-to-name mapping, per-track vote consistency, and ball labeling. Identical appearances now fail with a clear error before KMeans. All 35 tests pass; full sample pipeline succeeds. The unseeded 12-frame court run has 100% valid frames and p95 coordinate error 0.767 ft on independent projected checkpoints.
5. **Possessions and roles validated.** Added sustained-uncertainty termination, visible-ball ambiguity resolution, and rejection of long player occlusions rather than inventing role trajectories. All 38 tests pass; full sample pipeline succeeds with all stage caches reused. The sample retains three possessions and a `3×5×2×32` role tensor.
6. **Clustering, actions, and playbook validated.** Added direct HDBSCAN family-separation, defender-dependent ball-screen, close handoff, and Horns-name checks. All 42 tests pass; full sample pipeline succeeds and reuses every stage cache. The playbook contains an actual member medoid, source possession IDs, per-member events, action frequencies, and an animated coaching diagram. Ruff and formatting checks pass.
7. **Showcase composer complete.** The opening now states “Broadcast in -> Playbook out.” All 42 tests pass; the full sample pipeline regenerates a 1920×1080 split-screen showcase with fading trails, team labels, title cards, and the ending medoid playbook montage in `runs/end-to-end/demo.mp4`. The coaching animation is `runs/end-to-end/playbook/play_000/diagram.mp4`.

8. **Final pass complete.** The strict ball-coverage check exposed tiny-box IoU association loss at 8 FPS. Configurable association padding fixed it while retaining source boxes for projection. All 42 tests pass, including full MP4 coordinate and ball-coverage checks; the full 1080p sample pipeline runs, an unchanged rerun reuses every cache, and the reproducible synthetic evaluator confirms the metrics above. Added explicit synthetic provenance to `run.json`, fresh evaluation reports, final visual/video inspection, lint/format/whitespace checks, and a successful isolated wheel build. Final outputs and ranked next actions are listed at the top.

## Environment and resolved failures

Verification used Python 3.11 with temporary dependencies in `/private/tmp/pbv-deps`; use the documented virtual environment for normal operation. Initial missing compiled/support dependencies were installed successfully. A wheel build without isolation lacked the host wheel command; the declared isolated build succeeded. An early cache assertion was invalidated by concurrent source edits; serial checks now pass. The sandbox emits PyArrow CPU-probe messages during parquet operations; reads/writes and all tests succeed. No build step remains blocked or stubbed.
