"""Measure independent image-edge support of DEV model anchors; no court GT claim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from playbookvision.court import court_line_mask


def evidence(image, h):
    height, width = image.shape[:2]
    scale = 640 / width
    small = cv2.resize(image, (640, round(height * scale)))
    hinv = np.diag([scale, scale, 1]) @ np.linalg.inv(h)
    corners = np.array([[0, 0, 1], [94, 0, 1], [94, 50, 1], [0, 50, 1]], float)
    den = corners @ hinv[2]
    if den.min() < 0 < den.max():
        return {"physical": False, "reason": "inverse_horizon_inside_court"}
    xy = corners @ hinv.T
    xy = xy[:, :2] / xy[:, 2:]
    quad = xy.astype(np.float32)
    if not np.isfinite(xy).all() or not cv2.isContourConvex(quad):
        return {"physical": False, "reason": "nonconvex_footprint"}
    expected = (
        cv2.warpPerspective(
            court_line_mask(94, 50),
            hinv @ np.diag([1 / 8, 1 / 8, 1]),
            (small.shape[1], small.shape[0]),
        )
        > 64
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    wood = cv2.inRange(hsv, (5, 20, 55), (40, 255, 255))
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    floor = np.zeros_like(wood)
    if contours:
        cv2.fillConvexPoly(floor, cv2.convexHull(max(contours, key=cv2.contourArea)), 255)
    valid = expected & (floor > 0)
    n = int(valid.sum())
    dist = distance[valid]
    quadmask = np.zeros_like(wood)
    cv2.fillConvexPoly(quadmask, quad.astype(np.int32), 255)
    intersection = int(((quadmask > 0) & (floor > 0)).sum())
    projected = int((quadmask > 0).sum())
    floorarea = int((floor > 0).sum())
    return {
        "physical": True,
        "visible_line_pixels": n,
        "line_support_within_4px": float(np.mean(dist <= 4)) if n else 0.0,
        "median_edge_distance_px_640": float(np.median(dist)) if n else None,
        "projected_floor_precision": intersection / max(1, projected),
        "floor_coverage": intersection / max(1, floorarea),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.probe.read_text())
    rows = []
    for r in d["records"]:
        h = r.get("field_to_image_960")
        if h is None:
            continue
        cap = cv2.VideoCapture(str(a.data / "mp4" / (r["sequence"] + ".mp4")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
        ok, image = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(r)
        inv = (
            np.diag([image.shape[1] / 960, image.shape[0] / 540, 1])
            @ np.asarray(h)
            @ np.diag([2800 / 94, 1500 / 50, 1])
        )
        ev = evidence(image, np.linalg.inv(inv))
        rows.append(
            {
                "sequence": r["sequence"],
                "frame": r["frame"],
                "landmarks": r["keypoints"],
                "inliers": r["inliers"],
                "inlier_ratio": r["inliers"] / r["keypoints"],
                **ev,
            }
        )
    a.out.write_text(
        json.dumps(
            {
                "partition": "DEV",
                "warning": "Edge support and model consensus are diagnostics, not independently labeled homography accuracy.",
                "anchors": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(rows, indent=2))
