# PlaybookVision

A Python 3.11 research pipeline for player tracking, anonymous jersey grouping, estimated court coordinates and exploratory trajectory analysis from basketball broadcasts. Possession boundaries, roles and play names are heuristic. The real-footage study did not recover a verified offensive playbook; see the [final report](../runs/real-01/FINAL_REPORT.md).

This package coexists with the original CAV dashboard in this repository. Its modules live in `src/playbookvision/`. The root requirements install PlaybookVision; optional legacy dashboard dependencies are in `requirements-cav.txt`. Build decisions and results are recorded in `DECISIONS.md` and `PROGRESS.md`.

## Setup

```bash
python3.11 -m venv .venv-pbv
source .venv-pbv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[test]'
# Equivalent dependency installation:
# pip install -r requirements-playbookvision.txt && pip install -e . --no-deps
```

With uv: `uv venv --python 3.11 .venv-pbv`, activate it, then `uv pip install -e '.[test]'`.

Automatic device selection prefers CUDA, then available Apple MPS, then CPU. `--device cpu` forces CPU; `--device 0` selects the first CUDA GPU. Install a PyTorch/torchvision build appropriate for your CUDA runtime when using CUDA. CPU processing is slow. Stock player inference uses the DEV-trained YOLO11n checkpoint at 640 pixels, a separate COCO ball model, and published KaliCalib court weights. All three download automatically with hash checks. `PBV_MODEL_DIR` selects their shared cache. CPU and MPS were checked locally; CUDA was not hardware-tested. Supervision is pinned to 0.26.1 to retain its ByteTrack API.

OpenCV's GUI build is required for interactive labeling. Use `opencv-python`, not `opencv-python-headless`, on the labeling machine. MP4 encoding requires an OpenCV build with a working `mp4v` encoder. Output videos are silent.

## Run

Run without a config for the stock automatic pipeline. If overrides are needed, copy `configs/playbookvision/default.yaml` or write a partial YAML. `teams.names` sets display labels; optional `teams.jersey_colors` supplies two RGB hex appearance references in the same order. These references do not validate semantic team identity. `teams.colors` controls display colors. Without reference colors, dark-to-light appearance clusters receive the configured names in order; inspect `teams.json` to verify the mapping.

```bash
pbv run broadcast.mp4 --out runs/game
pbv run broadcast.mov --out runs/mov-game
pbv run broadcast.mp4 --out runs/configured-game --config configs/playbookvision/default.yaml
pbv run broadcast.mp4 --out runs/game --device cpu
python -m playbookvision --help
```

**No manual court anchors are required by the default `court.method: auto`.** It uses a published planar-grid model, evidence gates and bounded floor-motion propagation, and abstains when geometry is unsupported. Classical registration is experimental and unreliable on the reviewed real footage. The historical configuration is retained as `configs/playbookvision/classical_baseline.yaml`. Manual anchors and the custom pose workflow below are optional experiments; they do not establish generalization across broadcasts.

Detection/tracking operate on main-court views even when registration is rejected. Only accepted geometry produces court positions; otherwise x/y remain invalid. Rejected frames remain in `frames.parquet` and `homographies.parquet` as diagnostics. Videos with no recognizable main-court view exit with a clear message and saved diagnostics. There is no fabricated full roster for occluded players: `tracking.parquet` is a sparse per-frame table of observed and short-gap-interpolated tracks. Camera cuts reset trackers, registration, and trails. IDs are unique within a run, but appearance stitching applies within a shot; cross-camera identity persistence is not claimed.

## Outputs

```text
runs/game/
  run.json                      # source checksum, effective config, video metadata
  frames.parquet                # frame, time, shot_id, cut, main_view, view scores
  shots.json
  homographies.parquet          # frame, valid, h[9], error_ft, method
  detections.parquet            # YOLO boxes, confidence, LAB, court feet
  tracks.parquet                # ByteTrack and conservative appearance stitching
  teams.parquet                 # stabilized team labels and vote confidence
  teams.json                    # cluster-to-team mapping and appearance centers
  tracking.parquet               # estimated court coordinates and validity flags
  possessions.json              # inclusive frame intervals, offense, attack direction
  possession_tracking.parquet   # extra offense-normalized coordinates
  shot_clock.json               # optional OCR samples and reset frames
  roles.npz                     # N x 5 x 2 x T, role centers, IDs, source sample frames
  roles.json                    # included/excluded possessions and reasons
  playbook/
    index.json                  # ranked clusters and noise possessions
    distances.npz               # inspectable pairwise DTW distances
    play_000/
      prototype.npz             # actual medoid, source frames, role track IDs, ball
      members.json
      actions.json              # event intervals and roles for each member
      diagram.mp4               # coaching-whiteboard animation
  demo.mp4                      # 1920x1080 by default, title + broadcast/court + montage
  .cache/                       # content-verified stage completion manifests
```

`tracking.parquet` includes `frame`, `time`, `shot_id`, `track_id`, `team`, `kind` (`player`/`ball`), `x`, `y`, `confidence`, `observed`, `valid_position`, `team_confidence`, source bounding boxes `x1,y1,x2,y2`, and diagnostic appearance fields. Coordinates use the full 94×50 ft court, with `(0,0)` at the near left corner and `x` along court length. Invalid positions must be excluded using `valid_position`. Players use bottom-center feet; the ball uses its detected center projected onto the floor. An airborne ball cannot have a physically correct court position recovered from a single homography; it is explicitly marked `ball_center_ground_plane` in `position_source`.

`possessions.json` stores `id`, `start_frame`, `end_frame`, `crossing_frame`, `offense_team`, `attack_direction` (+1/-1), duration, shot, and termination reason. Left-attacking sets are rotated 180° in `possession_tracking.parquet`, so normalized offense attacks right. Global `tracking.parquet` coordinates remain in the original court convention.

## Cached stages

Each stage command builds its prerequisites and reuses verified outputs:

```bash
pbv shots broadcast.mp4 --out runs/game --config my.yaml
pbv court broadcast.mp4 --out runs/game --config my.yaml
pbv detect broadcast.mp4 --out runs/game --config my.yaml
pbv track broadcast.mp4 --out runs/game --config my.yaml
pbv teams broadcast.mp4 --out runs/game --config my.yaml
pbv project broadcast.mp4 --out runs/game --config my.yaml
pbv possessions broadcast.mp4 --out runs/game --config my.yaml
pbv roles broadcast.mp4 --out runs/game --config my.yaml
pbv plays broadcast.mp4 --out runs/game --config my.yaml
pbv render broadcast.mp4 --out runs/game --config my.yaml
```

`--force` on a stage rebuilds that stage. `pbv run --force` rebuilds all stages. Source content, configuration, local weight/calibration files, package code, and upstream manifests are fingerprinted. Every output is SHA-256 checked before reuse, including diagrams and cluster members. The cache is deliberately conservative: changing configuration can invalidate earlier stages. Incomplete stages receive no completion manifest. A run-directory lock prevents concurrent writers; after a hard-killed process, remove `.pbv.lock` only after confirming that the process has stopped. Old cluster folders may remain after a rerun; only `playbook/index.json` identifies the current playbook.

## Optional: label court landmarks

```bash
pbv label broadcast.mp4 --frames 0,450,900 --out labels/calibration.json
# Also generate images, YOLO-pose labels, and dataset-specific court.yaml:
pbv label broadcast.mp4 --frames 0,150,300,450,600,750,900,1050,1200,1350 \
  --out labels/calibration.json --dataset datasets/court
```

The right panel highlights the requested canonical landmark in orange. Click the corresponding source pixel. Press **N** to skip an invisible landmark, **F** to skip a close-up/replay frame, **Backspace** to undo, **S** to save the current frame and advance (at least four points), **Q/Escape** to exit. Saved frames are preserved when reopening the same annotation file. Never guess an occluded landmark. Label near/far according to the highlighted diagram; consistently preserve left/right physical orientation across anchors. Replays with similar colors/lines can pass the main-view heuristic; tune the view classifier for your source.

Set `court.calibration` to the saved JSON path, relative to the config file. A manual anchor takes precedence on its exact frame. ORB feature matching with a ratio test and image-to-image RANSAC propagates calibration between frames; normalized matrix EMA reduces jitter. Forward/backward-checked optical flow is the fallback and can be selected with `court.propagation: flow`. Current-frame reprojection error gates EMA lag. Registration resets at a cut, and each new shot should have its own anchor or a reliable model estimate. `error_ft` is an inlier fit residual for labeled/model/feature points, not an independent accuracy estimate; use the held-out evaluation below.

The 27 landmark IDs are defined, in training order, in `court.court_keypoints()`: outer corners; half-court sideline intersections; eight paint corners; two rim centers; center and four center-circle extrema; four arc-to-corner-line intersections; and two free-throw-circle centers. NBA dimensions are the default. Custom length/width scale this template and are not a substitute for a different ruleset's marking geometry.

For noninteractive annotation, use:

```json
{"frames": [{"frame": 0, "points": {
  "near_left": [120, 950], "far_left": [300, 220],
  "near_right": [1800, 950], "far_right": [1550, 220]
}}]}
```

## Optional: train a court pose model

Label a diverse set from multiple camera pans, arenas, and visible court halves. The exporter puts every fifth annotated frame in validation; **reorganize splits by game/shot for meaningful evaluation**, since neighboring frames otherwise leak visual context. At least five saved frames are needed for this automatic split to contain validation images. A small dataset demonstrates the workflow; it does not guarantee generalization.

To label about 200 frames, sample evenly across a representative clip and skip close-ups/replays or invisible landmarks. Prefer several games and camera angles rather than 200 adjacent frames. For example:

```bash
pbv label broadcast.mp4 --count 200 --out labels/game_court.json --dataset datasets/court
```

This opens each sampled frame in turn; save four or more visible landmarks per frame, ideally 8–12. Repeat on other games, use distinct video filenames, and keep one game's frames entirely in validation. There is no jersey-number identity recognition yet.

```bash
python scripts/train_court.py --data datasets/court/court.yaml --epochs 100 \
  --batch 4 --image-size 1280 --device cpu
# CUDA: --device 0
```

The supplied `configs/playbookvision/court_dataset.yaml` describes the same 27×3 pose format. The trainer disables flips, mosaic, and perspective augmentation to preserve court identities. Set `court.method: pose` and `court.model` to the resulting `best.pt`. Standard `yolo11n-pose.pt` and COCO pose checkpoints are training initializations with human landmarks; they cannot register the court directly. The runtime validates the landmark count.

## Possessions, roles, and clustering

Offense is inferred from sustained attacking-half player means, ball proximity when available, and the relative depth of opposing formations. This is a heuristic, especially unreliable during turnovers, dead balls, free throws, and missing-ball intervals. `possessions.team_attacks_right` can specify known directions (e.g. `{Home: true, Away: false}`). Split footage at halftime if this mapping changes. Camera cuts, long tracking gaps, stable offensive-team/direction changes, and optional shot-clock resets split intervals. These are **observable half-court segments**, not guaranteed official statistical possessions; a camera cut can split one real possession.

Role learning uses KMeans initialization, then an EM-style Hungarian assignment/mean update loop over opening formations. Each player keeps its role for the entire play, even through crossings. Five sufficiently covered offensive tracks are required; excluded possessions are listed in `roles.json`. The default representation resamples up to the first eight seconds after the inferred half-court entry to 64 samples. Shorter qualifying possessions are time-normalized over their available duration; original sample frame numbers are retained. No trajectory crosses a cut or a long gap.

Distance is the sum of five multivariate DTW distances with a Sakoe-Chiba constraint. `tslearn` implements DTW; an exact NumPy implementation is available when its optional compiled stack is unavailable. HDBSCAN is the default; `plays.method: agglomerative` uses average linkage and a configurable distance threshold. Teams are clustered independently. A prototype is a member medoid, preserving a real trajectory set. Distance construction is quadratic in possession count and can be costly for full seasons; start with a short clip and reduce the resampling length.

Fewer than 20 complete role-aligned possessions is explicitly labeled insufficient data; that display floor is not statistical validation. Current real-footage clustering is a smoke test only, with no complete role tensors or verified plays. Anonymous teams must not be pooled across games.

Ball screens and off-ball screens require visible nearby defenders; handoffs require a ball-handler change at close range. Cuts and corner spacing use geometry and motion. Frequent tags and opening positions produce tentative names such as Horns PnR, Spain PnR, Floppy, and 5-out drive. These names and proximity-based actions are aids for review, not validated tactical recognition. Diagrams use arrows for movement, zig-zags near the handler for dribbles, T-bars for screens, and dashed lines for observed handler transfers. The default player detector is DEV-fine-tuned for on-court players; the separate ball detector remains an original COCO model with unmeasured ball accuracy. Referee rejection assumes stripes and can miss solid-gray referee uniforms; it is configurable.

`track.ball_association_padding_px` expands tiny ball boxes for ByteTrack's overlap matching so a few pixels of motion do not repeatedly lose the track. Original detected boxes remain the source for output overlays and projection. The default is 8 pixels; tune it for source resolution and ball speed.

Optional jersey embeddings: `pip install -e '.[embeddings]'`, then `teams.method: clip`. This downloads the configured CLIP model and clusters torso embeddings. Optional OCR: `pip install -e '.[ocr]'`, set `possessions.ocr.enabled: true`, and provide the scorebug shot-clock ROI `[x,y,width,height]`. OCR resets are noisy and disabled by default.

## Evaluation and tests

The real SportsMOT benchmark uses the pinned official TrackEval integration in [REAL_EVALUATION.md](REAL_EVALUATION.md), with a fixed game-separated split and twice-confirmed outputs. The lightweight `pbv evaluate` commands below are for independent user-supplied labels; they do not replace HOTA/MOTA/IDF1 evaluation.

Label **held-out** frames with `pbv label`; do not reuse the registration anchors to report accuracy:

```bash
pbv evaluate runs/game --landmarks labels/heldout.json --out runs/game/evaluation.json
```

The report includes mean and RMS court-coordinate error in feet, p95, per-frame residuals, and missing/rejected frames. Evaluate physical court orientation consistently.

For a short clip, create CSV ground truth:

```csv
frame,gt_id,x1,y1,x2,y2
0,player_a,100,200,145,330
1,player_a,102,200,147,330
```

```bash
pbv evaluate runs/game --identities labels/identities.csv --iou 0.5
python -m pytest -q
```

Identity evaluation uses one-to-one Hungarian IoU matching on labeled frames and counts predicted-ID changes for each ground-truth player over gaps of at most 30 source frames. It also reports matches, misses, and false positives. This is a focused switch counter, not a full MOTChallenge/IDF1 evaluator. Label every player on each evaluated frame to interpret false-positive counts. Both evaluation inputs can be supplied together.

Tests cover perspective projection/RANSAC outlier rejection, invalid homographies, EMA lag, possession switches/cuts/gaps/resets, normalization, player-permutation role recovery, role persistence through crossing, synthetic DTW families, medoids, missing-context screen rejection, ID switches, and cache corruption/rebuilds.

## No-weights synthetic smoke demo

```bash
python scripts/synthetic_demo.py --out runs/synthetic
```

If `data/sample.mp4` is absent, this creates three repeated synthetic possessions with moving colored blobs, a perspective court, small camera pans, and intervening camera cuts. It writes independent `data/ground_truth.parquet`, expected homographies, a calibration JSON, and `data/synthetic.yaml`. Existing data are preserved. Every pipeline stage runs against the actual decoded MP4; no detections, homographies, tracks, or possessions are injected. The fixture config explicitly uses `detect.backend: synthetic`, a connected-component color detector for drawn rectangles. Ground truth is read only after the pipeline finishes, to produce `synthetic_evaluation.json`. This is a functional integration check, not evidence of YOLO or real-broadcast accuracy.

The equivalent cached CLI invocation is:

```bash
pbv run data/sample.mp4 --config data/synthetic.yaml --out runs/end-to-end
python scripts/evaluate_synthetic.py --data data --run-dir runs/end-to-end
```

The evaluator writes `runs/end-to-end/evaluation.json` with player and ball coverage/errors, reprojection on synthetic frames excluding manual anchors, and ID switches both within shots and across cuts. The end-to-end pytest generates its own MP4, verifies at least 85% player-position coverage with p95 court error below 2.5 ft and at least 95% within 3 ft, checks ball coverage/error, checks three possessions and their shared cluster, verifies video resolution, and checks that an unchanged rerun reuses the cache.

## Modules

The eleven requested stage modules are `shots`, `court`, `detect`, `track`, `teams`, `project`, `possessions`, `roles`, `plays`, `render`, and `cli`. `config`, `common`, and `pipeline` provide configuration, artifact IO, and caching. `labeling`, `evaluate`, and `synthetic` support annotation and verification. All model imports are lazy so geometry and trajectory tests do not require downloading weights.

API references: [Supervision 0.26.1 ByteTrack](https://supervision.roboflow.com/0.26.1/trackers/), [Ultralytics pose training](https://docs.ultralytics.com/tasks/pose/), and [Ultralytics pose dataset format](https://docs.ultralytics.com/datasets/pose/).
