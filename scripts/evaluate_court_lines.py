"""Unlabeled detected-line intersection consistency; never a homography-GT metric.

Sample accepted frames deterministically. Match independently detected Hough-line
intersections to projected planar template intersections with a fixed pixel gate.
Report match coverage as well as residuals: correspondence is automatic and can be
wrong, especially for a bad homography. This cannot establish metric accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from playbookvision.calibration_auto import floor_polygon
from playbookvision.court import court_keypoints, project_points


def intersections(image):
    scale = 640 / image.shape[1]
    small = cv2.resize(image, (640, round(image.shape[0] * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    polygon = floor_polygon(small)
    mask = np.zeros_like(gray)
    if polygon is None:
        return np.empty((0, 2)), scale
    cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
    edges[mask == 0] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 45, minLineLength=70, maxLineGap=12)
    if lines is None:
        return np.empty((0, 2)), scale
    lines = sorted(lines[:, 0], key=lambda q: -np.linalg.norm(q[2:] - q[:2]))[:30]
    points = []
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            da = a[2:].astype(float) - a[:2]
            db = b[2:].astype(float) - b[:2]
            cos = abs(float(da @ db)) / max(1e-9, np.linalg.norm(da) * np.linalg.norm(db))
            if cos > np.cos(np.deg2rad(25)):
                continue
            l1 = np.cross([a[0], a[1], 1], [a[2], a[3], 1])
            l2 = np.cross([b[0], b[1], 1], [b[2], b[3], 1])
            q = np.cross(l1, l2)
            if abs(q[2]) < 1e-8:
                continue
            q = q[:2] / q[2]
            if (
                not (0 <= q[0] < small.shape[1] and 0 <= q[1] < small.shape[0])
                or cv2.pointPolygonTest(polygon, tuple(q), False) < 0
            ):
                continue
            # Keep actual intersections close to both observed segments, not arbitrary extended rays.
            if min(np.linalg.norm(q - a[:2]), np.linalg.norm(q - a[2:])) > np.linalg.norm(da) + 10:
                continue
            if min(np.linalg.norm(q - b[:2]), np.linalg.norm(q - b[2:])) > np.linalg.norm(db) + 10:
                continue
            if not points or min(np.linalg.norm(q - x) for x in points) > 8:
                points.append(q)
    return np.asarray(points, float).reshape(-1, 2), scale


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--partition", choices=["DEV", "EVAL"], required=True)
p.add_argument("--samples-per-clip", type=int, default=10)
a = p.parse_args()
split = json.loads((a.data / "game-split.json").read_text())
records = []
all_px = []
all_ft = []
# Only line/line corners, excluding elevated baskets and circle-center guesses.
points = court_keypoints()
names = [n for n in points if n.startswith(("near_", "far_", "half_")) or "_paint_" in n]
canonical = np.array([points[n] for n in names], float)
for row in split["sequences"]:
    if row["partition"] != a.partition or not row["gt_expected"]:
        continue
    path = a.runs / row["name"] / "homographies.parquet"
    if not path.exists():
        continue
    hom = pd.read_parquet(path)
    valid = hom[hom.valid]
    indices = (
        np.unique(np.linspace(0, len(valid) - 1, min(a.samples_per_clip, len(valid))).astype(int))
        if len(valid)
        else []
    )
    cap = cv2.VideoCapture(str(a.data / "mp4" / (row["name"] + ".mp4")))
    for _, r in valid.iloc[indices].iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
        ok, image = cap.read()
        if not ok:
            raise RuntimeError((row["name"], int(r.frame)))
        detected, scale = intersections(image)
        h = np.asarray(r.h).reshape(3, 3)
        predicted = project_points(canonical, np.linalg.inv(h)) * scale
        inview = (
            np.isfinite(predicted).all(1)
            & (predicted[:, 0] >= 0)
            & (predicted[:, 0] < 640)
            & (predicted[:, 1] >= 0)
            & (predicted[:, 1] < image.shape[0] * scale)
        )
        world = canonical[inview]
        predicted = predicted[inview]
        residual = []
        if len(detected) and len(predicted):
            distance = np.linalg.norm(detected[:, None, :] - predicted[None, :, :], axis=2)
            left, right = linear_sum_assignment(distance)
            for i, j in zip(left, right, strict=True):
                if distance[i, j] > 30:
                    continue
                px = float(distance[i, j])
                ft = float(np.linalg.norm(project_points([detected[i] / scale], h)[0] - world[j]))
                if not np.isfinite(ft):
                    continue
                residual.append({"pixels_at_width_640": px, "template_feet": ft})
                all_px.append(px)
                all_ft.append(ft)
        records.append(
            {
                "sequence": row["name"],
                "frame": int(r.frame),
                "detected_intersections": len(detected),
                "projected_template_intersections_in_view": len(predicted),
                "matched_within_30px": len(residual),
                "matches": residual,
            }
        )
    cap.release()
report = {
    "partition": a.partition,
    "runs": str(a.runs),
    "sampled_accepted_frames": len(records),
    "detected_intersections": sum(r["detected_intersections"] for r in records),
    "automatic_matches": len(all_px),
    "median_intersection_residual_pixels_at_width_640": float(np.median(all_px))
    if all_px
    else None,
    "median_intersection_residual_template_feet": float(np.median(all_ft)) if all_ft else None,
    "warning": "Unlabeled automatic nearest-template correspondence with a 30px gate, conditional on accepted frames and matches; not independently labeled reprojection accuracy. Failed matches remain in counts.",
    "per_frame": records,
}
a.out.parent.mkdir(exist_ok=True, parents=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "per_frame"}, indent=2))
