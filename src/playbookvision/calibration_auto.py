"""Automatic published-grid calibration with explicit abstention and provenance.

The grid is from CEA-LIST/KaliCalib. Model grid predictions are observations,
not hand-created labels. Internal fit and optical-flow residuals are not GT error.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import Context, device, iter_frames, write_json, write_table
from .court import court_line_mask, normalize_homography, project_points, reprojection_error

WEIGHTS_SHA256 = "d3718c40a06cbaf6beb14b669755866b2d7766a9258d431f44521a208951752c"
WEIGHTS_URL = "https://raw.githubusercontent.com/CEA-LIST/KaliCalib/3b3f52b59e8e38e155ba7e9c681281d44748c173/models/model_test.pth"
log = logging.getLogger("playbookvision")


def field_grid(length=94.0, width=50.0):
    """Published 7x13 nonuniform planar grid, normalized into the requested court."""
    rows = []
    y = 1500.0
    for j in range(7):
        rows.extend([[i * length / 12, y * width / 1500] for i in range(13)])
        y -= 175 + 30 * j
    return np.array(rows, np.float32)


def floor_polygon(image):
    small = cv2.resize(image, (480, 270))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 20, 55), (40, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea)).reshape(-1, 2).astype(np.float32)
    if cv2.contourArea(hull) < 480 * 270 * 0.05:
        return None
    return hull * np.array([image.shape[1] / 480, image.shape[0] / 270], np.float32)


def geometry_evidence(image, h, length=94.0, width=50.0):
    height, imwidth = image.shape[:2]
    scale = 640 / imwidth
    small = cv2.resize(image, (640, round(height * scale)))
    try:
        inverse = np.diag([scale, scale, 1.0]) @ np.linalg.inv(normalize_homography(h))
    except (ValueError, np.linalg.LinAlgError):
        return {"valid": False, "reason": "singular_matrix"}
    corners = np.array([[0, 0, 1], [length, 0, 1], [length, width, 1], [0, width, 1]], float)
    den = corners @ inverse[2]
    if np.min(np.abs(den)) < 1e-8 or den.min() < 0 < den.max():
        return {"valid": False, "reason": "inverse_horizon_inside_court"}
    xy = corners @ inverse.T
    xy = xy[:, :2] / xy[:, 2:]
    quad = xy.astype(np.float32)
    if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 1e6 or not cv2.isContourConvex(quad):
        return {"valid": False, "reason": "nonconvex_footprint"}
    polygon = floor_polygon(small)
    if polygon is None:
        return {"valid": False, "reason": "floor_not_visible"}
    floor = np.zeros(small.shape[:2], np.uint8)
    cv2.fillConvexPoly(floor, polygon.astype(np.int32), 255)
    quadmask = np.zeros_like(floor)
    cv2.fillConvexPoly(quadmask, quad.astype(np.int32), 255)
    intersection = int(((quadmask > 0) & (floor > 0)).sum())
    precision = intersection / max(1, int((quadmask > 0).sum()))
    coverage = intersection / max(1, int((floor > 0).sum()))
    expected = (
        cv2.warpPerspective(
            court_line_mask(length, width),
            inverse @ np.diag([1 / 8, 1 / 8, 1]),
            (small.shape[1], small.shape[0]),
        )
        > 64
    )
    edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 60, 140)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    visible = expected & (floor > 0)
    n = int(visible.sum())
    dist = distance[visible]
    return {
        "valid": True,
        "reason": "geometry_consistent",
        "visible_line_pixels": n,
        "line_support": float(np.mean(dist <= 4)) if n else 0.0,
        "median_edge_distance_px_640": float(np.median(dist)) if n else None,
        "projected_floor_precision": precision,
        "floor_coverage": coverage,
    }


def accepts_evidence(ev, min_support=0.6):
    return bool(
        ev.get("valid")
        and ev["visible_line_pixels"] >= 200
        and ev["projected_floor_precision"] >= 0.8
        and ev["floor_coverage"] >= 0.4
        and ev["line_support"] >= min_support
    )


def weights_path(ctx):
    from .models import cache_root, download_verified

    if ctx.config["court"]["model"]:
        return Path(ctx.config["court"]["model"])
    return download_verified(WEIGHTS_URL, cache_root(ctx) / "kalicalib-test.pth", WEIGHTS_SHA256)


class GridModel:
    def __init__(self, path, target):
        import torch

        from .vendor.kalicalib.model_resnet import makeModel

        self.torch = torch
        self.target = f"cuda:{target}" if str(target).isdigit() else target
        self.model = makeModel()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.to(self.target).eval()

    def estimate(self, image, cfg):
        torch = self.torch
        small = (
            cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (960, 540)).astype(np.float32) / 255
        )
        data = (
            ((small - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
            .transpose(2, 0, 1)
            .astype(np.float32)
        )
        with torch.inference_mode():
            heatmaps = self.model(torch.from_numpy(data)[None].to(self.target))[0].cpu().numpy()
        ids = heatmaps.argmax(axis=0)
        source = []
        world = []
        for k, point in enumerate(field_grid(cfg["length"], cfg["width"])):
            yy, xx = np.where(ids == k)
            if len(xx) >= 3:
                source.append(
                    [xx.mean() * 4 * image.shape[1] / 960, yy.mean() * 4 * image.shape[0] / 540]
                )
                world.append(point)
        count = len(source)
        if count < cfg["auto_min_landmarks"]:
            return None, {"landmarks": count, "reason": "too_few_model_landmarks"}
        source = np.float32(source)
        world = np.float32(world)
        inverse, inliers = cv2.findHomography(
            world, source, cv2.RANSAC, 10 * image.shape[1] / 960, maxIters=2000
        )
        count_inliers = int(inliers.sum()) if inliers is not None else 0
        info = {
            "landmarks": count,
            "inliers": count_inliers,
            "inlier_ratio": count_inliers / count,
            "reason": "insufficient_model_consensus",
        }
        if (
            inverse is None
            or count_inliers < cfg["auto_min_landmarks"]
            or count_inliers / count < cfg["min_inlier_ratio"]
        ):
            return None, info
        keep = inliers.ravel().astype(bool)
        if cv2.contourArea(cv2.convexHull(world[keep])) < 100:
            return None, {**info, "reason": "model_landmarks_cover_too_little_court"}
        try:
            h = normalize_homography(np.linalg.inv(inverse))
        except (ValueError, np.linalg.LinAlgError):
            return None, {**info, "reason": "degenerate_model_fit"}
        error = reprojection_error(h, source[keep], world[keep])
        if not np.isfinite(error):
            return None, {**info, "reason": "nonfinite_model_residual"}
        ev = geometry_evidence(image, h, cfg["length"], cfg["width"])
        info.update(ev)
        info["error_ft"] = error
        if error > cfg["max_error_ft"] or not accepts_evidence(ev, cfg["auto_line_support"]):
            return None, {**info, "reason": "model_fit_or_line_evidence_rejected"}
        return (h, source[keep], world[keep], error), {**info, "reason": "accepted_model_anchor"}


def propagate(previous, image, h, cfg):
    old = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    new = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    polygon = floor_polygon(previous)
    if polygon is None:
        return None
    mask = np.zeros(old.shape, np.uint8)
    cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
    points = cv2.goodFeaturesToTrack(old, 500, 0.015, 10, mask=mask)
    if points is None or len(points) < 16:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, winSize=(21, 21), maxLevel=3)
    if nxt is None:
        return None
    back, bst, _ = cv2.calcOpticalFlowPyrLK(new, old, nxt, None, winSize=(21, 21), maxLevel=3)
    if back is None:
        return None
    keep = (
        (status.ravel() > 0)
        & (bst.ravel() > 0)
        & (np.linalg.norm(points.reshape(-1, 2) - back.reshape(-1, 2), axis=1) < 1.5)
    )
    if keep.sum() < 16:
        return None
    a, b = points.reshape(-1, 2)[keep], nxt.reshape(-1, 2)[keep]
    motion, inliers = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if motion is None or inliers.sum() < 16 or inliers.mean() < cfg["min_inlier_ratio"]:
        return None
    keep = inliers.ravel().astype(bool)
    try:
        matrix = normalize_homography(h @ np.linalg.inv(motion))
    except (ValueError, np.linalg.LinAlgError):
        return None
    ev = geometry_evidence(image, matrix, cfg["length"], cfg["width"])
    if not accepts_evidence(ev, cfg["auto_line_support"]):
        return None
    src = b[keep]
    dst = project_points(a[keep], h)
    error = reprojection_error(matrix, src, dst)
    if not np.isfinite(error) or error > cfg["max_error_ft"]:
        return None
    return (matrix, src, dst, error), ev


def run(ctx: Context):
    cfg = ctx.config["court"]
    frames = pd.read_parquet(ctx.path("frames.parquet")).set_index("frame")
    rows = []
    anchors = []
    model_error = None
    model_sha256 = None
    try:
        model_path = weights_path(ctx)
        model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        model = GridModel(model_path, device(ctx.config))
    except (OSError, RuntimeError, ValueError) as exc:
        model = None
        model_error = str(exc)
        log.warning("Automatic court model unavailable: %s; preserving image-space tracking", exc)
    stride = max(1, round(ctx.fps * cfg["auto_stride_seconds"]))
    max_age = round(ctx.fps * cfg["auto_max_age_seconds"])
    previous = None
    last_h = None
    shot = None
    last_anchor = -max_age - 1
    for i, image in iter_frames(ctx):
        meta = frames.loc[i]
        result = None
        ev = {}
        method = "invalid"
        reason = "no_main_view"
        if meta.shot_id != shot or not meta.main_view:
            previous = None
            last_h = None
            last_anchor = -max_age - 1
        shot = meta.shot_id
        if meta.main_view:
            reason = "no_reliable_model_anchor"
            if model is not None and (
                i % stride == 0 or (i > 0 and not frames.loc[i - 1].main_view)
            ):
                result, info = model.estimate(image, cfg)
                anchors.append({"frame": i, **info, "accepted": result is not None})
                if result is not None:
                    last_anchor = i
                    method = "kalicalib-model"
                    ev = info
            if (
                result is None
                and previous is not None
                and last_h is not None
                and i - last_anchor <= max_age
            ):
                candidate = propagate(previous, image, last_h, cfg)
                if candidate is not None:
                    result, ev = candidate
                    method = "floor-optical-flow"
            if result is not None:
                reason = "accepted_estimate"
        valid = result is not None
        if valid:
            h, _, _, error = result
            last_h = h
            previous = image
        else:
            h = None
            error = None
            last_h = None
            previous = None
        rows.append(
            {
                "frame": i,
                "valid": valid,
                "method": method,
                "error_ft": error,
                "h": h.ravel().tolist() if h is not None else None,
                "rejection_reason": None if valid else reason,
                "anchor_frame": last_anchor if valid else None,
                "line_support": ev.get("line_support"),
                "median_edge_distance_px_640": ev.get("median_edge_distance_px_640"),
            }
        )
    write_table(ctx.path("homographies.parquet"), rows)
    write_json(
        ctx.path("court_anchors.json"),
        {
            "source": "CEA-LIST/KaliCalib@3b3f52b59e8e38e155ba7e9c681281d44748c173",
            "weights_sha256": model_sha256,
            "model_error": model_error,
            "anchors": anchors,
            "warning": "Learned grid and propagated estimates, not court ground truth. NBA-template normalization is approximate for FIBA courts.",
        },
    )
    n = sum(r["valid"] for r in rows)
    write_json(
        ctx.path("court_status.json"),
        {
            "accepted_frames": n,
            "processed_frames": len(rows),
            "projection_available": n > 0,
            "model_error": model_error,
            "note": "Image-space tracking remains available without calibration. Accepted estimates are not independently verified court accuracy.",
        },
    )
    del model
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
