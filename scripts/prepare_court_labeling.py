"""Prepare a game-balanced DEV labeling pool, with no fabricated point annotations."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from playbookvision.court import court_keypoints

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--count", type=int, default=200)
a = p.parse_args()
split = json.loads((a.data / "game-split.json").read_text())
meta = {r["name"]: r for r in json.loads((a.data / "basketball-metadata.json").read_text())}
groups = {}
for r in split["sequences"]:
    if r["partition"] == "DEV":
        groups.setdefault(r["game"], []).append(r)
rng = np.random.default_rng(20261211)
records = []
a.out.mkdir(exist_ok=True, parents=True)
images = a.out / "images"
images.mkdir(exist_ok=True)
for index, (game, rows) in enumerate(sorted(groups.items())):
    rows = sorted(rows, key=lambda r: r["name"])
    counts = [int(meta[r["name"]]["seqinfo"]["seqlength"]) for r in rows]
    cumulative = np.cumsum(counts).tolist()
    n = a.count // len(groups) + int(index < a.count % len(groups))
    for selected in sorted(rng.choice(cumulative[-1], n, replace=False)):
        ix = bisect.bisect_right(cumulative, int(selected))
        row = rows[ix]
        frame = int(selected) - (cumulative[ix - 1] if ix else 0)
        m = meta[row["name"]]
        source = (
            a.data
            / row["mirror_split"]
            / row["name"]
            / m["seqinfo"]["imdir"]
            / (f"{frame + 1:06d}" + m["seqinfo"]["imext"])
        )
        dest = images / (row["name"] + f"_f{frame:06d}.jpg")
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if dest.exists():
            assert hashlib.sha256(dest.read_bytes()).hexdigest() == sha, (
                "Refusing to overwrite a changed labeling image"
            )
        else:
            shutil.copy2(source, dest)
        records.append(
            {
                "image": str(dest),
                "sequence": row["name"],
                "game": game,
                "partition": "DEV",
                "source_frame_zero_based": frame,
                "sha256": sha,
                "annotation_status": "UNLABELED",
            }
        )
manifest = {
    "purpose": "Future human or independently sourced court annotations; no labels were created by this script.",
    "seed": 20261211,
    "count": len(records),
    "games": len(groups),
    "images": records,
}
(a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
landmarks = court_keypoints()
lines = [
    "# Court labeling pool",
    "",
    f"{len(records)} game-balanced DEV frames, across {len(groups)} games. Every image is UNLABELED. No court coordinates were guessed, clicked, or used as training labels.",
    "",
    "Do not interpret absent label files as negative court examples. Export only reviewed annotations into a training dataset. Keep every EVAL game out of training and threshold selection.",
    "",
    "Use named ground-plane court landmarks below. Mark only clearly visible points; leave occluded or off-screen points unannotated. The floor projection of a basket is not the elevated rim: never use the visible rim as a planar homography correspondence. FIBA and college markings differ from the NBA template; record the actual league geometry before creating metric labels.",
    "",
    "The repository includes `pbv label <source.mp4> --frames <source_frame_zero_based> --out calibration.json --dataset <dataset-dir>` for optional interactive annotation and `scripts/train_court.py` for training the repository's 27-landmark schema. This pool itself is not a YOLO dataset and must not be trained as if it contained ground truth.",
    "",
    "For this study, no independent court GT exists on EVAL. A separate held-out annotation set is required to claim court-coordinate accuracy. The current reports disclose this limitation.",
    "",
    "| Name | Canonical NBA template x,y (ft) |",
    "|---|---|",
]
for name, xy in landmarks.items():
    lines.append(f"| {name} | {xy[0]:.4f}, {xy[1]:.4f} |")
(a.out / "INSTRUCTIONS.md").write_text("\n".join(lines) + "\n")
summary = {
    "images": len(records),
    "games": len(groups),
    "partition": "DEV",
    "annotation_count": 0,
    "manifest_sha256": hashlib.sha256((a.out / "manifest.json").read_bytes()).hexdigest(),
}
print(json.dumps(summary, indent=2))
