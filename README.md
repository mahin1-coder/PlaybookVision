# PlaybookVision

An offline Python research pipeline for player tracking, ball candidates, estimated court coordinates, and exploratory offensive-play analysis from basketball broadcasts.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pbv run /path/to/game.mp4 --out /path/to/run
# MOV inputs work through the same command:
pbv run /path/to/game.mov --out /path/to/another-run
```

No per-video configuration is required. Automatic device selection prefers CUDA, then Apple MPS, then CPU; `--device cpu` selects CPU explicitly. The first real run downloads the DEV-trained on-court player detector, a separate original COCO ball detector, and the published train-only KaliCalib court model. The player model uses native 640-pixel inference; see [its model card](MODEL_CARD.md). Keep the run directory on a drive with enough space. `PBV_MODEL_DIR=/path/to/models` selects the shared model cache.

**Research prototype:** accepting a video does not guarantee accurate calibration or play recognition. Court estimates require visible evidence; unavailable coordinates stay invalid, while image-space tracking continues. Videos without a recognizable main-court view exit with a clear message and saved diagnostics. Default Team A/B labels are anonymous jersey-color groups, not identified rosters. Referees and occlusion remain difficult. Read the [real-footage evaluation](runs/real-01/FINAL_REPORT.md) before interpreting outputs.

## Current measured limits

On 15 held-out-game EVAL clips (11,829 frames), detection precision/recall are **95.95% / 90.75%** at IoU 0.5. Official TrackEval gives HOTA **44.53**, MOTA **88.45**, IDF1 **45.29**, and **824 ID switches**. Automatic court registration accepts **9.53%** of main-view frames; it accepts **0%** on 18 additional unscored EVAL clips. Accepted estimates still lack independent court ground truth. The short clips yield no complete role-aligned possessions or verified plays. These are within-SportsMOT research results, not reliable reconstruction of arbitrary broadcasts. Full before/after results and rejected fixes are in [FINAL_REPORT.md](runs/real-01/FINAL_REPORT.md).

## Outputs

| Artifact | Meaning |
|---|---|
| `tracking.parquet` | Per-frame boxes, local track IDs, anonymous team, court x/y, validity and observation flags |
| `court_status.json`, `court_anchors.json` | Calibration availability, model provenance and rejection evidence |
| `possessions.json` | Heuristic offensive segments with frame ranges |
| `roles.npz`, `roles.json` | Five-role alignment for usable possessions |
| `playbook/` | Candidate clusters, medoid trajectories, action tags and diagrams |
| `demo.mp4` | 1080p broadcast overlay plus a live court panel |
| `.cache/` | Content-verified stage completion manifests |

Court coordinates use the configured 94 × 50 NBA template in feet by default. Mapping FIBA or college footage into that template is approximate; it is not verified physical metrology. Ball coordinates project its image center onto the floor and cannot recover its height. Low internal fitting residuals are not independent calibration accuracy.

## Re-run individual stages

```bash
pbv shots game.mp4 --out runs/game
pbv court game.mp4 --out runs/game
pbv track game.mp4 --out runs/game
pbv run game.mp4 --out runs/game        # reuse valid artifacts
pbv run game.mp4 --out runs/game --force
```

Available stages: `shots`, `court`, `detect`, `track`, `teams`, `project`, `possessions`, `roles`, `plays`, `render`. A stage builds its prerequisites. `--force` on a stage rebuilds that target; changed inputs, configuration, source or artifacts invalidate the cache. Use distinct output directories for concurrent runs.

Optional YAML configuration controls team names/colors, model paths, court dimensions and thresholds. The default `court.method: auto` uses the published planar-grid model and bounded floor-motion propagation. `classical` preserves the Hough/template baseline; it is unreliable on real broadcasts. `pose` supports the repository's own 27-landmark training schema. Do not substitute a model with a different landmark order.

## Tests and evaluation

```bash
pytest -q
# Install a local copy of official TrackEval for the optional metric integration tests:
PBV_TRACKEVAL_PATH=/path/to/TrackEval pytest -q
```

The suite checks projection math, cache integrity, possession segmentation, role assignment, DTW clustering, failure handling, and known tracking-metric fixtures. Real-footage scripts and the game-level split are documented in [the evaluation guide](docs/REAL_EVALUATION.md). No real footage, SportsMOT annotations or model weights are distributed here. The synthetic fixture generator is available with `python scripts/synthetic_demo.py --help`.

For custom court-model labeling/training and the original stage reference, see [the detailed guide](docs/PLAYBOOKVISION.md). Automatic operation does not require clicking court points. A short clip is a clustering smoke test; it cannot establish a team's real playbook.

## Research demo

The local 1080p H.264 showcase and ready-to-paste LinkedIn text are indexed in [MEDIA.md](runs/real-01/MEDIA.md). Read its selection warning alongside the [post](runs/real-01/LINKEDIN_POST.md). No footage is embedded in this repository.

## Licenses

Core PlaybookVision code is AGPL-3.0-or-later. The unmodified KaliCalib network retains CeCILL-2.1; see [third-party notices](THIRD_PARTY.md). SportsMOT footage and annotations are CC BY-NC 4.0 and have separate distribution restrictions. Research videos must retain attribution; the code license does not grant rights to broadcast footage.

The original CAV camera-dashboard files are preserved. Their previous setup is in [the legacy guide](docs/LEGACY_CAV.md); its optional dependencies are in `requirements-cav.txt`.
