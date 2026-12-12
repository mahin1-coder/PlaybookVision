"""Official metrics and diagnostic video for a fixed 30-second EVAL window.

The review video labels predictions with matched GT identities for inspection only.
It is never used as pipeline input or as a public tracking demonstration.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from evaluate_sportsmot import box_iou, official_metrics
from scipy.optimize import linear_sum_assignment

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--trackeval", type=Path, required=True)
p.add_argument("--ffmpeg", type=Path)
p.add_argument("--video", action="store_true")
a = p.parse_args()
a.out.mkdir(exist_ok=True, parents=True)
split = json.loads((a.data / "game-split.json").read_text())
meta = {r["name"]: r for r in json.loads((a.data / "basketball-metadata.json").read_text())}
eligible = [
    r
    for r in split["sequences"]
    if r["partition"] == "EVAL"
    and r["gt_expected"]
    and int(meta[r["name"]]["seqinfo"]["seqlength"])
    / float(meta[r["name"]]["seqinfo"]["framerate"])
    >= 30
]
row = sorted(eligible, key=lambda r: r["name"])[0]
name = row["name"]
fps = float(meta[name]["seqinfo"]["framerate"])
n = round(30 * fps)
gt = np.loadtxt(a.data / row["mirror_split"] / name / "gt/gt.txt", delimiter=",", ndmin=2)
gt = gt[gt[:, 0] <= n]
tracks = pd.read_parquet(a.runs / name / "tracks.parquet")
tracks = tracks[(tracks.frame < n) & (tracks.kind == "player")]
seq = row["mirror_split"] + "/" + name
root = a.out / "window_gt"
gtfile = root / seq / "gt/gt.txt"
gtfile.parent.mkdir(parents=True, exist_ok=True)
np.savetxt(gtfile, gt, delimiter=",", fmt="%.6f")
pred = a.out / "predictions"
predfile = pred / "pbv/data" / (seq + ".txt")
predfile.parent.mkdir(parents=True, exist_ok=True)
with predfile.open("w") as f:
    for r in tracks.sort_values(["frame", "track_id"]).itertuples():
        f.write(
            f"{r.frame + 1},{r.track_id},{r.x1},{r.y1},{r.x2 - r.x1},{r.y2 - r.y1},{r.confidence},-1,-1,-1\n"
        )
metrics, _, _ = official_metrics(root, pred, {seq: n}, a.out / "trackeval", a.trackeval)
report = {
    "partition": "EVAL",
    "sequence": name,
    "start_seconds": 0,
    "end_seconds": 30,
    "frames": n,
    "runs": str(a.runs),
    "tracking": metrics,
    "video_warning": "Diagnostic prediction/GT labels; no GT injection into pipeline.",
}
(a.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
if not a.video:
    raise SystemExit(0)
cap = cv2.VideoCapture(str(a.data / "mp4" / (name + ".mp4")))
writer = cv2.VideoWriter(
    str(a.out / "review-mp4v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720)
)
assert writer.isOpened()
groups = {int(f): t for f, t in tracks.groupby("frame")}
gtgroups = {int(f) - 1: t for f, t in pd.DataFrame(gt).groupby(0)}
last = {}
changes = []
written = 0
for frame in range(n):
    ok, im = cap.read()
    if not ok:
        raise RuntimeError(frame)
    table = groups.get(frame, tracks.iloc[:0])
    g = gtgroups.get(frame)
    boxes = np.empty((0, 4)) if g is None else g[[2, 3, 4, 5]].to_numpy(float)
    if len(boxes):
        boxes[:, 2:] += boxes[:, :2]
    iou = box_iou(boxes, table[["x1", "y1", "x2", "y2"]].to_numpy(float))
    lookup = {}
    if iou.size:
        left, right = linear_sum_assignment(-((iou >= 0.5) * 1000 + iou))
        for x, y in zip(left, right, strict=True):
            if iou[x, y] < 0.5:
                continue
            gid = int(g.iloc[x, 1])
            tid = int(table.iloc[y].track_id)
            lookup[tid] = gid
            if gid in last and last[gid]["track_id"] != tid:
                changes.append(
                    {
                        "frame": frame,
                        "seconds": frame / fps,
                        "gt_id": gid,
                        "previous": last[gid],
                        "new_track_id": tid,
                    }
                )
            last[gid] = {"frame": frame, "track_id": tid}
    for r in table.itertuples():
        gid = lookup.get(int(r.track_id))
        color = (70, 220, 100) if gid is not None else (40, 80, 255)
        cv2.rectangle(im, (round(r.x1), round(r.y1)), (round(r.x2), round(r.y2)), color, 2)
        label = f"T{r.track_id}/G{gid}" if gid is not None else f"T{r.track_id}/unmatched"
        cv2.putText(
            im,
            label,
            (round(r.x1), max(25, round(r.y1) - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(im, (0, 0), (im.shape[1], 45), (15, 15, 15), -1)
    cv2.putText(
        im,
        f"EVAL diagnostic | {frame / fps:05.2f}s | T=predicted track / G=GT match | red=unmatched",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    target = round((frame + 1) * 10 / fps)
    while written < target:
        writer.write(cv2.resize(im, (1280, 720)))
        written += 1
writer.release()
cap.release()
(a.out / "iou_identity_changes.json").write_text(
    json.dumps(
        {
            "warning": "Independent per-frame IoU correspondence changes, not the official CLEAR IDSW definition.",
            "events": changes,
        },
        indent=2,
    )
    + "\n"
)
if a.ffmpeg:
    subprocess.run(
        [
            str(a.ffmpeg),
            "-y",
            "-i",
            str(a.out / "review-mp4v.mp4"),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(a.out / "review.mp4"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
