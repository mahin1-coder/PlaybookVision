"""Record a completed DEV-only training artifact; never choose weights using EVAL."""

import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--training", type=Path, required=True)
p.add_argument("--log", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
assert "Training finished; select best.pt by internal DEV-game validation only" in a.log.read_text(
    errors="replace"
)
manifest = a.training / "dataset/dataset-manifest.json"
data = json.loads(manifest.read_text())
assert data["EVAL_training_frames"] == 0
assert all(r["global_partition"] == "DEV" for r in data["records"])
assert not set(data["training_games"]) & set(data["validation_games"])
weights = a.training / "dev-only/weights/best.pt"
settings = json.loads((a.training / "training-settings.json").read_text())
assert settings["seed"] == 42 and settings["epochs"] == 20
report = {
    "model": "PBV on-court player detector v1",
    "status": "completed research training; EVAL acceptance pending",
    "weight_file": str(weights),
    "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    "bytes": weights.stat().st_size,
    "base_model": "Ultralytics YOLO11n",
    "base_weights_sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "classes": {"0": "on-court player"},
    "ball_detection": "Separate original COCO YOLO11n, class 32; not trained/evaluated as a ball detector here.",
    "selection": "Ultralytics best.pt from internal held-out DEV game validation; no EVAL weight/hyperparameter selection.",
    "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "training_games": data["training_games"],
    "validation_games": data["validation_games"],
    "training_images": data["training_images"],
    "validation_images": data["validation_images"],
    "training_boxes": sum(
        r["boxes"] for r in data["records"] if r["internal_partition"] == "train"
    ),
    "validation_boxes": sum(
        r["boxes"] for r in data["records"] if r["internal_partition"] == "val"
    ),
    "EVAL_training_frames": 0,
    "seed": 42,
    "training_settings": settings,
    "training_script_snapshot": str(a.training / "training-script.py"),
    "training_script_sha256": hashlib.sha256(
        (a.training / "training-script.py").read_bytes()
    ).hexdigest(),
    "data_source": "SportsMOT (Cui et al., ICCV 2023), published GT boxes; no invented court labels.",
    "data_license": "CC BY-NC 4.0; https://creativecommons.org/licenses/by-nc/4.0/",
    "model_software": "Ultralytics AGPL-3.0; see THIRD_PARTY.md. Software licensing does not grant broadcast/data rights.",
    "limitations": [
        "Only three training games and one internal validation game.",
        "Research artifact; held-out results must be read in FINAL_REPORT.md.",
        "No roster identity, precise court calibration, ball-height reconstruction or tactical-play validation.",
    ],
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        {k: v for k, v in report.items() if k not in ["training_settings", "limitations"]}, indent=2
    )
)
