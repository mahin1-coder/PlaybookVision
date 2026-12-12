"""Save ten uniformly spaced accepted EVAL court overlays across the fixed cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playbookvision.court import court_line_mask

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--metrics", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
m = json.loads((a.metrics / "metrics.json").read_text())
assert m["partition"] == "EVAL"
population = []
for seq in m["per_sequence"]:
    root = a.runs / seq["name"]
    if not (root / "homographies.parquet").exists():
        continue
    frames = pd.read_parquet(root / "frames.parquet").set_index("frame")
    h = pd.read_parquet(root / "homographies.parquet")
    for row in h[h.valid].itertuples():
        if bool(frames.loc[row.frame, "main_view"]):
            population.append((seq["name"], row))
chosen = (
    np.unique(np.linspace(0, len(population) - 1, min(10, len(population))).astype(int))
    if population
    else []
)
records = []
for i, k in enumerate(chosen):
    name, row = population[k]
    root = a.runs / name
    meta = json.loads((root / "run.json").read_text())
    cap = cv2.VideoCapture(meta["video"]["path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame))
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError((name, row.frame))
    matrix = np.asarray(row.h).reshape(3, 3)
    template = court_line_mask(meta["config"]["court"]["length"], meta["config"]["court"]["width"])
    mask = (
        cv2.warpPerspective(
            template,
            np.linalg.inv(matrix) @ np.diag([1 / 8, 1 / 8, 1.0]),
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_NEAREST,
        )
        > 0
    )
    image[mask] = (0.25 * image[mask] + 0.75 * np.array([80, 255, 80])).astype(np.uint8)
    cv2.rectangle(image, (0, 0), (image.shape[1], 55), (15, 15, 15), -1)
    cv2.putText(
        image,
        f"EVAL {name} f{row.frame} | accepted template estimate, not GT",
        (12, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.59,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    path = a.out / f"court_overlay_{i:02d}_{name}_{row.frame:06d}.png"
    assert cv2.imwrite(str(path), image)
    records.append(
        {
            "sequence": name,
            "frame": int(row.frame),
            "seconds": row.frame / meta["video_info"]["fps"],
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
report = {
    "partition": "EVAL",
    "runs": str(a.runs),
    "accepted_frame_population": len(population),
    "sampling": "Uniformly spaced over all accepted main-view frames ordered by fixed cohort and frame; no image-based selection.",
    "overlays": records,
    "warning": "Visual evidence only; no independently labeled court-accuracy metric.",
}
(a.out / "overlays.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        {"accepted_frames": len(population), "saved_overlays": len(records), "out": str(a.out)},
        indent=2,
    )
)
