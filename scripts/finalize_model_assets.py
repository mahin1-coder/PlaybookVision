"""Prepare an immutable, accepted research checkpoint release without any dataset files."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from report_values import headline_lines

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--training", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
p.add_argument("--gate", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--repo-card", type=Path, default=Path("MODEL_CARD.md"))
a = p.parse_args()
gate = json.loads(a.gate.read_text())
assert gate["numeric_gate_passed"]
assert Path(gate["candidate"]).resolve() == a.metrics.resolve()
metric_bytes = (a.metrics / "metrics.json").read_bytes()
proof = json.loads((a.metrics / "verification.json").read_text())
assert (
    proof["identical_metric_reruns"]
    and hashlib.sha256(metric_bytes).hexdigest() == proof["metrics_sha256"]
)
m = json.loads(metric_bytes)
card = json.loads((a.training / "model-card.json").read_text())
assert card["EVAL_training_frames"] == 0
source = Path(card["weight_file"])
assert hashlib.sha256(source.read_bytes()).hexdigest() == card["sha256"]
a.out.mkdir(parents=True, exist_ok=True)
weights = a.out / "pbv-player-v1.pt"
shutil.copyfile(source, weights)
training_source = a.training / "training-script.py"
assert hashlib.sha256(training_source.read_bytes()).hexdigest() == card["training_script_sha256"]
shutil.copyfile(training_source, a.out / "training-script.py")
card.update(
    status="accepted research checkpoint; full pipeline validated under the declared gate",
    release_filename=weights.name,
    eval_scope="Full coupled pipeline, not detector-only or independent court accuracy.",
    EVAL_metrics_sha256=proof["metrics_sha256"],
    EVAL_pipeline_headlines=headline_lines(m),
    runtime_image_size=640,
    primary_confidence=0.25,
    source_repository="https://github.com/mahin1-coder/PlaybookVision",
    release_url="https://github.com/mahin1-coder/PlaybookVision/releases/tag/models-v1",
)
(a.out / "model-card.json").write_text(json.dumps(card, indent=2) + "\n")
text = f"""# PlaybookVision player detector v1

Research checkpoint, based on Ultralytics YOLO11n. Class 0 is an on-court basketball player. This checkpoint is not a ball detector, court calibrator, roster identifier or tactical-play model.

Weight file: `pbv-player-v1.pt` ({card["bytes"]} bytes). SHA-256: `{card["sha256"]}`.

## Training provenance

Published SportsMOT player boxes only; no invented court labels. Fixed seed 42. Training: {card["training_images"]} images / {card["training_boxes"]} boxes from games {", ".join(card["training_games"])}. Internal validation: {card["validation_images"]} images / {card["validation_boxes"]} boxes from {", ".join(card["validation_games"])}. Zero EVAL frames used for training, weight selection or input-size choice.

Twenty scheduled epochs, native 640 input, batch 2, Apple MPS. Best checkpoint selected by Ultralytics internal DEV-game validation. The exact training script is included in the model release; SHA-256 `{card["training_script_sha256"]}`. Training-data manifest SHA-256: `{card["dataset_manifest_sha256"]}`. Recipe and settings are in the accompanying JSON and `scripts/train_sportsmot_players.py`.

## Operation and validation

Default inference uses 640 pixels and a 0.25 primary confidence threshold, chosen without EVAL tuning. A separate pinned original COCO YOLO11n supplies ball candidates. Models download automatically into the shared cache on first use; `PBV_MODEL_DIR` chooses its location.

The following are **full-pipeline EVAL results**, including court abstention, filtering and tracking. They are not isolated checkpoint accuracy or an untouched final test:

{chr(10).join(headline_lines(m))}

Read `runs/real-01/FINAL_REPORT.md` for the baseline, rejected trials, per-game results, blind crop audit, and failure evidence. Identity continuity and jersey grouping remain imperfect. Court estimates are approximate and often unavailable. No real offensive playbook or universal broadcast accuracy is established. Upstream pretrained-model overlap with the underlying broadcasts has not been independently audited.

## Sources and licenses

Base model/software: Ultralytics YOLO11n, AGPL-3.0, https://github.com/ultralytics/ultralytics . Core source and the exact training recipe are provided with this repository/release; see LICENSE and THIRD_PARTY.md.

Training data: SportsMOT, Yutao Cui et al., ICCV 2023, https://arxiv.org/abs/2304.05170 . Dataset license: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/ . Original frames and annotations are not redistributed here. Software licensing does not grant rights to broadcast footage or upstream data. This is a research artifact, not a claim of commercial data/footage clearance.
"""
(a.out / "MODEL_CARD.md").write_text(text)
a.repo_card.write_text(text)
files = ["pbv-player-v1.pt", "MODEL_CARD.md", "model-card.json", "training-script.py"]
manifest = "".join(
    hashlib.sha256((a.out / name).read_bytes()).hexdigest() + "  " + name + "\n" for name in files
)
(a.out / "SHA256SUMS").write_text(manifest)
(a.out / "NOTES.md").write_text(
    "Research player checkpoint v1.\n\nUse the default `pbv run <video> --out <dir>` interface; weights are acquired automatically.\n\nSee MODEL_CARD.md for DEV-only training provenance, full-pipeline EVAL scope, limitations and data licenses. No original SportsMOT frames or annotations are distributed.\n\nModel SHA-256: "
    + card["sha256"]
    + "\n"
)
print(
    json.dumps(
        {
            "weights_sha256": card["sha256"],
            "release_manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
            "assets": files,
            "out": str(a.out),
        },
        indent=2,
    )
)
