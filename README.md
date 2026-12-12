<div align="center">
  <img src="docs/assets/playbookvision-banner.svg" alt="PlaybookVision — basketball broadcast tracking and estimated court coordinates" width="100%" />
  <p><strong>Turn basketball broadcasts into player tracks and estimated court positions.</strong></p>
  <p>
    <a href="https://github.com/mahin1-coder/PlaybookVision/actions/workflows/tests.yml"><img src="https://github.com/mahin1-coder/PlaybookVision/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests and wheel build" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-526779" alt="AGPL-3.0 license" /></a>
  </p>
  <p>
    <a href="https://www.linkedin.com/feed/update/urn:li:activity:7537383063220072448/">Watch the model demo</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#real-footage-results">Evaluation</a> ·
    <a href="MODEL_CARD.md">Model card</a> ·
    <a href="CONTRIBUTING.md">Contributing</a>
  </p>
</div>

PlaybookVision is a local Python pipeline for broadcast player tracking, jersey-color grouping, court projection, and exploratory trajectory analysis. Give it an MP4 or MOV; it writes inspectable data and an annotated video. Each stage is cached and can be rerun independently.

> [!NOTE]
> **Research prototype.** Detection and tracking have real-footage benchmarks. Court registration frequently fails, and recurring-play recognition is not validated. Unavailable court positions stay invalid while image-space tracking continues. See the [results and limitations](#real-footage-results) before interpreting a court diagram.

## See the model in action

[**Watch the 45-second model demo on LinkedIn →**](https://www.linkedin.com/feed/update/urn:li:activity:7537383063220072448/)

The demo shows actual predicted boxes and IDs on the broadcast, with corresponding dots and trails on the court. Tracking-only examples explicitly show when calibration is unavailable. Working court intervals are selected for illustration; they do not represent average coverage or real-time inference speed. The banner above is an illustration, not a model prediction.

## Quick start

Use **Python 3.11**. Clone the repository and install the package:

```bash
git clone https://github.com/mahin1-coder/PlaybookVision.git
cd PlaybookVision
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Run your video:

```bash
pbv run /path/to/game.mp4 --out runs/game
# MOV uses the same interface:
pbv run /path/to/game.mov --out runs/another-game
```

No per-video YAML or manual court clicks are required. First use downloads the trained player detector, the separate COCO ball detector, and the published KaliCalib court model. Model hashes are verified. An internet connection is needed for uncached weights; video processing runs locally.

Device selection prefers **CUDA → Apple MPS → CPU**. Force CPU with `--device cpu`. CPU processing is slow; playback frame rate in a rendered demo is not inference throughput. Set `PBV_MODEL_DIR=/path/to/models` to choose the shared model cache. Use an output drive with enough space for per-frame artifacts and video.

## What it produces

| Output | Contents |
|:--|:--|
| `tracking.parquet` | Per-frame boxes, track IDs, anonymous teams, estimated x/y and `valid_position` |
| `court_status.json` / `court_anchors.json` | Calibration availability, provenance and rejection diagnostics |
| `possessions.json` | Heuristic offensive segments with source frame ranges |
| `roles.npz` / `roles.json` | Five-role trajectories for sufficiently covered possessions, plus exclusions |
| `playbook/` | Exploratory trajectory clusters, medoids, heuristic action tags and diagrams |
| `demo.mp4` | Broadcast overlays alongside the live court panel |
| `.cache/` | Content-verified stage manifests for repeatable runs |

Court coordinates use a **94 × 50 ft NBA template** by default. FIBA and college geometry are approximate in that template. Filter on `valid_position` before using x/y. Team A/B are anonymous jersey groups, not identified rosters; the ball is a candidate projected onto the floor, not a recovered 3D position.

Short clips are clustering smoke tests. The real-footage study produced **no complete role-aligned possessions and no verified offensive plays**; the `playbook/` interface does not establish tactical accuracy.

## How it works

```mermaid
flowchart LR
    V["MP4 / MOV"] --> S["Main court views"]
    S --> C["Court registration"]
    C --> T["Detect · track · teams"]
    T --> P["Court projection"]
    P --> A["Possessions · roles · clusters"]
    P --> R["Annotated video"]
    A --> R
```

- **Players and ball:** a DEV-trained YOLO11n player detector and a separate COCO ball model; ByteTrack with conservative stitching and short-gap interpolation.
- **Court:** published planar-grid calibration with evidence checks and bounded motion propagation. Rejected calibration produces unavailable world coordinates.
- **Analysis:** jersey-color stabilization, heuristic possession boundaries, role alignment, role-wise DTW and HDBSCAN or agglomerative clustering.

The default path uses automatic court registration. Classical Hough/template registration and a custom court-pose workflow are available for experiments; see the [detailed guide](docs/PLAYBOOKVISION.md).

## Real-footage results

**SportsMOT · 15 GT-backed EVAL clips · 3 held-out games · 11,829 frames.** The split groups whole video IDs. Player-model training and input-size selection use DEV games; all source frames in the scored EVAL cohort remain in the metrics.

| Metric | Original baseline | Selected pipeline |
|:--|--:|--:|
| Detection precision @ IoU 0.5 | 31.39% | **95.95%** |
| Detection recall @ IoU 0.5 | 72.86% | **90.75%** |
| HOTA | 26.13 | **44.53** |
| MOTA | 29.15 | **88.45** |
| IDF1 | 26.53 | **45.29** |
| ID switches ↓ | 1,087 | **824** |

Tracking metrics use official TrackEval. These are **full-pipeline validation results**, not isolated checkpoint accuracy or an untouched final test: EVAL was reused for the declared keep/reject decisions. Unknown upstream pretrained-model overlap has not been independently audited.

**Court coverage is the main failure:** only **9.53%** of scored main-view frames have an accepted homography. Acceptance is **0% across 18 additional unscored EVAL clips**. The baseline accepted many visibly incorrect matrices; accepting more frames is not proof of better calibration. No independent court ground truth is available. Identity continuity, jersey assignment and ball localization also remain imperfect.

[Full report](runs/real-01/FINAL_REPORT.md) · [Baseline diagnosis](runs/real-01/REAL_DIAGNOSIS.md) · [Metric JSON](runs/real-01/round3-native-metrics.json) · [Split](runs/real-01/SPLIT.md) · [Evaluation workflow](docs/REAL_EVALUATION.md)

## Cached stages and configuration

```bash
pbv shots game.mp4 --out runs/game
pbv track game.mp4 --out runs/game
pbv run game.mp4 --out runs/game          # reuse verified artifacts
pbv run game.mp4 --out runs/game --force  # rebuild all stages
```

Stages: `shots`, `court`, `detect`, `track`, `teams`, `project`, `possessions`, `roles`, `plays`, `render`. A stage builds its prerequisites. A stage-level `--force` rebuilds that target; `run --force` rebuilds everything. Changed inputs, configuration, source or artifact contents invalidate the cache. Give concurrent runs different output directories.

Optional YAML overrides only what you need:

```yaml
video:
  device: cpu
teams:
  names: ["Team A", "Team B"]
  colors: ["#42a5f5", "#ef5350"]
```

```bash
pbv run game.mp4 --out runs/game --config my-config.yaml
```

The [default preset](configs/playbookvision/default.yaml) matches the current built-in settings. The [classical baseline preset](configs/playbookvision/classical_baseline.yaml) preserves the original experimental configuration; it is unreliable on the reviewed real broadcasts. Custom pose models must follow the documented court-landmark schema.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

Tests cover projection math, possession segmentation, role assignment, DTW clustering, cache integrity, failure handling and tracking-metric fixtures. To enable the official evaluator integration tests, set `PBV_TRACKEVAL_PATH=/path/to/TrackEval`; see the [evaluation guide](docs/REAL_EVALUATION.md) for its pinned revision. CI runs the test suite and builds a wheel on Linux/Python 3.11. CPU and MPS have local checks; CUDA has not been hardware-tested here.

For a no-weights functionality check, use `python scripts/synthetic_demo.py --help`. Synthetic results do not validate real-broadcast accuracy. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow.

## Project guide

| Start here | Details |
|:--|:--|
| [Usage and optional labeling](docs/PLAYBOOKVISION.md) | Configuration, schema, annotation and court-model training |
| [Evaluation](docs/REAL_EVALUATION.md) | Data split, TrackEval, visual audits and reproducible measurements |
| [Model card](MODEL_CARD.md) | Training provenance, checkpoint hashes and model limitations |
| [Experiments](research/experiments/README.md) | Frozen accepted and rejected source changes |
| [Media index](runs/real-01/MEDIA.md) | Local video artifacts and verification records |
| [Future validation](NEEDS_HUMAN.md) | Independent court labels and longer-possession data still needed |

## License and attribution

Core code is **AGPL-3.0-or-later**. The unmodified KaliCalib network retains **CeCILL-2.1**. See [LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md), and the [model card](MODEL_CARD.md).

Footage and annotations: **SportsMOT (Cui et al., ICCV 2023), CC BY-NC 4.0**. No source footage, annotations or model weights are stored in Git; the player checkpoint is a separate [model release](https://github.com/mahin1-coder/PlaybookVision/releases/tag/models-v1). Code licensing does not grant broadcast-footage rights.

The original CAV dashboard is preserved separately; its setup is in the [legacy guide](docs/LEGACY_CAV.md).
