# PlaybookVision player detector v1

Research checkpoint, based on Ultralytics YOLO11n. Class 0 is an on-court basketball player. This checkpoint is not a ball detector, court calibrator, roster identifier or tactical-play model.

Weight file: `pbv-player-v1.pt` (5481306 bytes). SHA-256: `7dab6c646ddd7776e7ecd5c2eb226e08cf5ec70b398ae9b504341a84c21f1bf0`.

## Training provenance

Published SportsMOT player boxes only; no invented court labels. Fixed seed 42. Training: 674 images / 6086 boxes from games v_4LXTUim5anY, v_4r8QL_wglzQ, v_BgwzTUxJaeU. Internal validation: 260 images / 2213 boxes from v_2j7kLB-vEEk. Zero EVAL frames used for training, weight selection or input-size choice.

Twenty scheduled epochs, native 640 input, batch 2, Apple MPS. Best checkpoint selected by Ultralytics internal DEV-game validation. The exact training script is included in the model release; SHA-256 `9ddcdd22561b8604f355e9f0ebbc6d8c5cb4a9a3b52d6f81a36b95ae9d70b86e`. Training-data manifest SHA-256: `cc400b0f8fb205f34ed440b4eb29cf6f6231dc8cb9b403c77ec95a0343818eb6`. Recipe and settings are in the accompanying JSON and `scripts/train_sportsmot_players.py`.

## Operation and validation

Default inference uses 640 pixels and a 0.25 primary confidence threshold, chosen without EVAL tuning. A separate pinned original COCO YOLO11n supplies ball candidates. Models download automatically into the shared cache on first use; `PBV_MODEL_DIR` chooses its location.

The following are **full-pipeline EVAL results**, including court abstention, filtering and tracking. They are not isolated checkpoint accuracy or an untouched final test:

EVAL: 15 clips / 3 held-out games / 11829 frames
Detection @ IoU 0.5: precision 95.95% | recall 90.75%
Tracking: HOTA 44.53 | MOTA 88.45 | IDF1 45.29 | ID switches 824
Court: 9.53% of main-view frames accepted; accuracy unverified

Read `runs/real-01/FINAL_REPORT.md` for the baseline, rejected trials, per-game results, blind crop audit, and failure evidence. Identity continuity and jersey grouping remain imperfect. Court estimates are approximate and often unavailable. No real offensive playbook or universal broadcast accuracy is established. Upstream pretrained-model overlap with the underlying broadcasts has not been independently audited.

## Sources and licenses

Base model/software: Ultralytics YOLO11n, AGPL-3.0, https://github.com/ultralytics/ultralytics . Core source and the exact training recipe are provided with this repository/release; see LICENSE and THIRD_PARTY.md.

Training data: SportsMOT, Yutao Cui et al., ICCV 2023, https://arxiv.org/abs/2304.05170 . Dataset license: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/ . Original frames and annotations are not redistributed here. Software licensing does not grant rights to broadcast footage or upstream data. This is a research artifact, not a claim of commercial data/footage clearance.
