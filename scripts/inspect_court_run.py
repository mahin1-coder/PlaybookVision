"""Reproducible shot/court counts and visual evidence; fitting residual is not GT error."""

import argparse
import hashlib
import json
import pathlib

import cv2
import numpy as np
import pandas as pd

from playbookvision.court import court_line_mask

p = argparse.ArgumentParser()
p.add_argument("run", type=pathlib.Path)
p.add_argument("--partition", choices=["DEV", "EVAL"], required=True)
args = p.parse_args()
run = args.run
meta = json.loads((run / "run.json").read_text())
video = pathlib.Path(meta["video"]["path"])
frames = pd.read_parquet(run / "frames.parquet")
hom = pd.read_parquet(run / "homographies.parquet")
joined = frames.merge(hom, on="frame", validate="one_to_one")
main = joined.main_view.astype(bool)
valid = joined.valid.astype(bool)
accepted = main & valid
out = run / "diagnostics"
out.mkdir(exist_ok=True)
total = len(frames)
nmain = int(main.sum())
naccepted = int(accepted.sum())
errors = joined.loc[accepted, "error_ft"].dropna()
summary = {
    "partition": args.partition,
    "source": str(video),
    "source_sha256": meta["video"]["sha256"],
    "processed_frames": total,
    "main_view_frames": nmain,
    "main_view_percent": 100 * nmain / total if total else None,
    "accepted_main_frames": naccepted,
    "accepted_homography_percent_of_main": 100 * naccepted / nmain if nmain else None,
    "median_internal_fit_residual_ft": float(errors.median()) if len(errors) else None,
    "residual_warning": "Internal fitting/propagation residual, not independently labeled court-coordinate accuracy.",
    "homography_methods": {
        str(k): int(v) for k, v in joined.loc[accepted, "method"].value_counts().items()
    },
    "overlays": [],
}
selected = joined.loc[accepted]
if len(selected):
    selected = selected.iloc[
        np.unique(np.linspace(0, len(selected) - 1, min(10, len(selected))).astype(int))
    ]
cap = cv2.VideoCapture(str(video))
template = court_line_mask(meta["config"]["court"]["length"], meta["config"]["court"]["width"])
unit = np.diag([1 / 8, 1 / 8, 1.0])
for _, row in selected.iterrows():
    frame = int(row.frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, im = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot decode overlay frame {frame}")
    h = np.asarray(row.h, dtype=float).reshape(3, 3)
    warp = cv2.warpPerspective(
        template, np.linalg.inv(h) @ unit, (im.shape[1], im.shape[0]), flags=cv2.INTER_NEAREST
    )
    overlay = im.copy()
    mask = warp > 0
    overlay[mask] = (0.25 * im[mask] + 0.75 * np.array([80, 255, 80])).astype(np.uint8)
    cv2.rectangle(overlay, (0, 0), (im.shape[1], 55), (15, 15, 15), -1)
    text = f"{args.partition} frame {frame} | {row.method} | internal fit {row.error_ft:.3f} ft (not GT)"
    cv2.putText(
        overlay, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA
    )
    path = out / f"court_overlay_{frame:06d}.png"
    cv2.imwrite(str(path), overlay)
    summary["overlays"].append(
        {
            "frame": frame,
            "seconds": frame / meta["video_info"]["fps"],
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
# Twenty seeded shot-review frames. Predictions are kept separate from the raw sheet to reduce review bias.
indices = np.sort(np.random.default_rng(42).choice(total, min(20, total), replace=False))
sheet = np.full((5 * 205, 4 * 320, 3), 24, np.uint8)
checks = []
for pos, index in enumerate(indices):
    row = frames.iloc[index]
    frame = int(row.frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, im = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot decode spot-check frame {frame}")
    x = pos % 4 * 320
    y = pos // 4 * 205
    sheet[y : y + 180, x : x + 320] = cv2.resize(im, (320, 180))
    cv2.putText(
        sheet,
        f"{pos:02d}: frame {frame}",
        (x + 7, y + 198),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    checks.append(
        {
            "index": pos,
            "frame": frame,
            "seconds": frame / meta["video_info"]["fps"],
            "predicted_main_view": bool(row.main_view),
            "visual_label": None,
            "notes": "",
        }
    )
cap.release()
cv2.imwrite(str(out / "shots_spot_check_20.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
labels = out / "shots_spot_check_labels.json"
if labels.exists():
    prior = {r["frame"]: r for r in json.loads(labels.read_text())}
    for r in checks:
        if r["frame"] in prior:
            r.update({k: prior[r["frame"]][k] for k in ["visual_label", "notes"]})
labels.write_text(json.dumps(checks, indent=2) + "\n")
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
