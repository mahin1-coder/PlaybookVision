"""NBA geometry, RANSAC registration, line hypotheses, and temporal validation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .common import Context, device, iter_frames, read_json, write_json, write_table

Registration = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]


def court_keypoints(length: float = 94.0, width: float = 50.0) -> dict[str, tuple[float, float]]:
    """Named landmarks, in the SAME order used by court pose training (27 points)."""
    sx, sy = length / 94.0, width / 50.0
    arc = 5.25 + np.sqrt(23.75**2 - 22**2)
    points = {
        "near_left": (0, 0),
        "far_left": (0, 50),
        "near_right": (94, 0),
        "far_right": (94, 50),
        "half_near": (47, 0),
        "half_far": (47, 50),
        "left_paint_near_base": (0, 17),
        "left_paint_far_base": (0, 33),
        "left_paint_near_ft": (19, 17),
        "left_paint_far_ft": (19, 33),
        "right_paint_near_base": (94, 17),
        "right_paint_far_base": (94, 33),
        "right_paint_near_ft": (75, 17),
        "right_paint_far_ft": (75, 33),
        "left_rim": (5.25, 25),
        "right_rim": (88.75, 25),
        "center": (47, 25),
        "circle_near": (47, 19),
        "circle_far": (47, 31),
        "circle_left": (41, 25),
        "circle_right": (53, 25),
        "left_arc_near": (arc, 3),
        "left_arc_far": (arc, 47),
        "right_arc_near": (94 - arc, 3),
        "right_arc_far": (94 - arc, 47),
        "left_ft_center": (19, 25),
        "right_ft_center": (75, 25),
    }
    return {k: (float(x * sx), float(y * sy)) for k, (x, y) in points.items()}


def project_points(points: ArrayLike, homography: ArrayLike) -> NDArray[np.float64]:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    h = np.asarray(homography, dtype=float).reshape(3, 3)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ h.T
    valid = np.abs(homogeneous[:, 2]) > 1e-9
    result = np.full((len(points), 2), np.nan)
    result[valid] = homogeneous[valid, :2] / homogeneous[valid, 2:]
    return result


def normalize_homography(h: ArrayLike) -> NDArray[np.float64]:
    h = np.asarray(h, dtype=float).reshape(3, 3)
    if not np.isfinite(h).all() or abs(h[2, 2]) < 1e-10:
        raise ValueError("Non-finite or unnormalizable homography")
    h = h / h[2, 2]
    if abs(np.linalg.det(h)) < 1e-10 or np.linalg.cond(h) > 1e12:
        raise ValueError("Degenerate homography")
    return h


def reprojection_error(h: ArrayLike, image_points: ArrayLike, court_points: ArrayLike) -> float:
    residuals = np.linalg.norm(project_points(image_points, h) - np.asarray(court_points), axis=1)
    return float(np.sqrt(np.mean(residuals**2))) if len(residuals) else float("inf")


def estimate_homography(
    image_points: ArrayLike, court_points: ArrayLike, threshold: float = 2.5
) -> tuple[NDArray[np.float64], NDArray[np.bool_], float]:
    import cv2

    src, dst = np.asarray(image_points, float), np.asarray(court_points, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("At least four corresponding 2D landmarks are required")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Landmarks must be finite")
    if np.linalg.matrix_rank(src - src.mean(0)) < 2 or np.linalg.matrix_rank(dst - dst.mean(0)) < 2:
        raise ValueError("Landmarks must not be collinear")
    h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    if h is None or inliers is None or inliers.sum() < 4:
        raise ValueError("RANSAC could not find four inliers")
    h = normalize_homography(h)
    mask = inliers.ravel().astype(bool)
    return h, mask, reprojection_error(h, src[mask], dst[mask])


@dataclass
class HomographySmoother:
    alpha: float = 0.4
    matrix: np.ndarray | None = None

    def update(self, matrix, src=None, dst=None, max_error: float = 2.5):
        new = normalize_homography(matrix)
        candidate = (
            new
            if self.matrix is None
            else normalize_homography(self.alpha * new + (1 - self.alpha) * self.matrix)
        )
        # Never let temporal lag invalidate current reliable correspondences.
        if src is not None and reprojection_error(candidate, src, dst) > max_error:
            candidate = new
        self.matrix = candidate
        return candidate.copy()

    def reset(self):
        self.matrix = None


def court_line_mask(length=94.0, width=50.0, scale=8):
    import cv2

    mask = np.zeros((int(width * scale) + 1, int(length * scale) + 1), np.uint8)

    def point(x, y):
        return round(x * length / 94 * scale), round(y * width / 50 * scale)

    def line(a, b):
        cv2.line(mask, point(*a), point(*b), 255, 2)

    for a, b in [
        ((0, 0), (94, 0)),
        ((0, 50), (94, 50)),
        ((0, 0), (0, 50)),
        ((94, 0), (94, 50)),
        ((47, 0), (47, 50)),
    ]:
        line(a, b)
    cv2.circle(mask, point(47, 25), round(6 * scale * length / 94), 255, 2)
    for flip in (False, True):

        def x(v, flip=flip):
            return 94 - v if flip else v

        for a, b in [((0, 17), (19, 17)), ((0, 33), (19, 33)), ((19, 17), (19, 33))]:
            line((x(a[0]), a[1]), (x(b[0]), b[1]))
        cv2.circle(mask, point(x(19), 25), round(6 * scale * length / 94), 255, 2)
        theta = np.linspace(-np.arcsin(22 / 23.75), np.arcsin(22 / 23.75), 150)
        pts = np.array([point(x(5.25 + 23.75 * np.cos(t)), 25 + 23.75 * np.sin(t)) for t in theta])
        cv2.polylines(mask, [pts.astype(np.int32)], False, 255, 2)
        arc_x = 5.25 + np.sqrt(23.75**2 - 22**2)
        line((x(0), 3), (x(arc_x), 3))
        line((x(0), 47), (x(arc_x), 47))
    return mask


def _line_intersection(a, b):
    p = np.cross(a, b)
    return p[:2] / p[2] if abs(p[2]) > 1e-8 else None


def propagate_orb(
    previous_gray: NDArray[np.uint8],
    gray: NDArray[np.uint8],
    previous_h: NDArray[np.float64],
    max_error_ft: float = 2.5,
) -> Registration | None:
    """Compose an image-to-image ORB/RANSAC transform with calibrated court geometry."""
    import cv2

    orb = cv2.ORB_create(nfeatures=1800, edgeThreshold=12, fastThreshold=9)
    old_points, old_desc = orb.detectAndCompute(previous_gray, None)
    new_points, new_desc = orb.detectAndCompute(gray, None)
    if old_desc is None or new_desc is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(old_desc, new_desc, k=2)
    matches = [
        pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]
    if len(matches) < 8:
        return None
    old = np.array([old_points[m.queryIdx].pt for m in matches], float)
    new = np.array([new_points[m.trainIdx].pt for m in matches], float)
    image_h, inliers = cv2.findHomography(old, new, cv2.RANSAC, 3.0)
    if image_h is None or inliers.sum() < 8 or inliers.mean() < 0.5:
        return None
    inliers = inliers.ravel().astype(bool)
    try:
        matrix = normalize_homography(previous_h @ np.linalg.inv(image_h))
        world = project_points(old[inliers], previous_h)
        source = new[inliers]
        error = reprojection_error(matrix, source, world)
        if not np.isfinite(error) or error > max_error_ft:
            return None
        return matrix, source, world, error
    except (ValueError, np.linalg.LinAlgError):
        return None


def classical_registration(frame: NDArray[np.uint8], cfg: dict) -> Registration | None:
    """Conservative unseeded Hough/rectangle hypotheses scored against all court lines.

    Broadcast crops make geometric correspondences ambiguous. Calibration is strongly
    recommended; this fallback only accepts hypotheses supported by independent lines.
    """
    import cv2

    from .shots import court_masks

    _, white = court_masks(frame)
    edges = cv2.Canny(white, 50, 150)
    h, w = frame.shape[:2]
    raw = cv2.HoughLinesP(edges, 2, np.pi / 180, 70, minLineLength=w * 0.09, maxLineGap=25)
    if raw is None:
        return None
    segments = sorted(raw[:, 0], key=lambda a: -np.linalg.norm(a[2:] - a[:2]))[:18]
    lines = []
    for x1, y1, x2, y2 in segments:
        line = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
        line /= np.linalg.norm(line[:2])
        if not any(
            abs(np.dot(line[:2], old[:2])) > 0.999
            and min(abs(line[2] - old[2]), abs(line[2] + old[2])) < 15
            for old in lines
        ):
            lines.append(line)
    pairs = [(a, b) for a, b in combinations(lines, 2) if abs(np.dot(a[:2], b[:2])) > 0.8]
    template = court_line_mask(cfg["length"], cfg["width"])
    distance = cv2.distanceTransform(255 - template, cv2.DIST_L2, 3) / 8
    py, px = np.nonzero(white)
    sample = np.column_stack((px, py))[:: max(1, len(px) // 1200)]
    best = None
    candidates = [(0, 94, 0, 50), (0, 19, 17, 33), (75, 94, 17, 33)]
    for (a, b), (c, d) in combinations(pairs, 2):
        if abs(np.dot(a[:2], c[:2])) > 0.85:
            continue
        intersections = [_line_intersection(u, v) for u, v in [(a, c), (a, d), (b, d), (b, c)]]
        if any(p is None for p in intersections):
            continue
        quad = np.asarray(intersections)
        if (
            quad[:, 0].min() < -w * 0.2
            or quad[:, 0].max() > w * 1.2
            or quad[:, 1].min() < -h * 0.2
            or quad[:, 1].max() > h * 1.2
            or abs(cv2.contourArea(quad.astype(np.float32))) < w * h * 0.04
        ):
            continue
        # Resolve near/far and left/right consistently with the image axes.
        order = np.argsort(quad[:, 1])
        top, bottom = quad[order[:2]], quad[order[2:]]
        top, bottom = top[np.argsort(top[:, 0])], bottom[np.argsort(bottom[:, 0])]
        source = np.array([bottom[0], top[0], top[1], bottom[1]])
        for x0, x1, y0, y1 in candidates:
            target = np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]], float)
            target *= [cfg["length"] / 94, cfg["width"] / 50]
            try:
                matrix, _, _ = estimate_homography(source, target, cfg["max_error_ft"])
            except ValueError:
                continue
            world = project_points(sample, matrix)
            inside = (
                np.isfinite(world).all(1)
                & (world[:, 0] >= 0)
                & (world[:, 0] <= cfg["length"])
                & (world[:, 1] >= 0)
                & (world[:, 1] <= cfg["width"])
            )
            if inside.mean() < 0.5:
                continue
            xy = (world[inside] * 8).astype(int)
            residuals = distance[xy[:, 1], xy[:, 0]]
            error = float(np.quantile(residuals, 0.7))
            if error <= cfg["max_error_ft"] and (best is None or error < best[3]):
                best = matrix, source, target, error
    return best


def run(ctx: Context):
    import cv2

    cfg = ctx.config["court"]
    if cfg["method"] == "auto" and not cfg["calibration"]:
        from .calibration_auto import run as automatic_run

        return automatic_run(ctx)
    frames = pd.read_parquet(ctx.path("frames.parquet")).set_index("frame")
    landmarks = court_keypoints(cfg["length"], cfg["width"])
    labels = read_json(Path(cfg["calibration"])) if cfg["calibration"] else {"frames": []}
    anchors = {int(row["frame"]): row["points"] for row in labels["frames"]}
    model = None
    if cfg["method"] == "pose":
        if not cfg["model"]:
            raise ValueError("court.model must point to a trained 27-keypoint court pose model")
        from ultralytics import YOLO

        model = YOLO(cfg["model"])
    smoother = HomographySmoother(cfg["ema_alpha"])
    previous_gray, previous_points, previous_world, previous_shot = None, None, None, None
    hold = 0
    rows = []
    for i, frame in iter_frames(ctx):
        meta = frames.loc[i]
        if meta.shot_id != previous_shot or not meta.main_view:
            smoother.reset()
            previous_gray = previous_points = previous_world = None
        previous_shot = meta.shot_id
        result, method = None, "invalid"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if meta.main_view:
            source = target = None
            if i in anchors:
                names = [k for k in anchors[i] if k in landmarks]
                source = np.array([anchors[i][k] for k in names], float)
                target = np.array([landmarks[k] for k in names], float)
                method = "manual"
            elif model is not None:
                pred = model.predict(frame, device=device(ctx.config), verbose=False)[0]
                if pred.keypoints is not None and len(pred.keypoints.xy):
                    xy, conf = pred.keypoints.xy.cpu().numpy(), pred.keypoints.conf
                    index = int(np.argmax(pred.boxes.conf.cpu().numpy()))
                    if xy.shape[1] != len(landmarks):
                        raise ValueError(
                            f"Court model needs {len(landmarks)} landmarks, got {xy.shape[1]}"
                        )
                    mask = conf[index].cpu().numpy() > cfg["keypoint_confidence"]
                    source, target = xy[index][mask], np.array(list(landmarks.values()))[mask]
                    method = "pose"
            if (
                source is None
                and previous_gray is not None
                and smoother.matrix is not None
                and cfg["propagation"] == "orb"
            ):
                result = propagate_orb(previous_gray, gray, smoother.matrix, cfg["max_error_ft"])
                if result is not None:
                    method = "orb-ransac"
            if (
                result is None
                and source is None
                and previous_gray is not None
                and previous_points is not None
            ):
                points, status, _ = cv2.calcOpticalFlowPyrLK(
                    previous_gray, gray, previous_points.astype(np.float32).reshape(-1, 1, 2), None
                )
                if points is not None:
                    back, back_status, _ = cv2.calcOpticalFlowPyrLK(
                        gray, previous_gray, points, None
                    )
                    if back is not None:
                        mask = (
                            (status.ravel() > 0)
                            & (back_status.ravel() > 0)
                            & (np.linalg.norm(back.reshape(-1, 2) - previous_points, axis=1) < 1.5)
                        )
                        source, target = points.reshape(-1, 2)[mask], previous_world[mask]
                        method = "optical-flow"
            if result is None and source is not None and len(source) >= 4:
                try:
                    matrix, inliers, error = estimate_homography(
                        source, target, cfg["max_error_ft"]
                    )
                    if inliers.mean() >= cfg["min_inlier_ratio"] and error <= cfg["max_error_ft"]:
                        result = matrix, source[inliers], target[inliers], error
                except ValueError:
                    pass
            if result is None and model is None:
                result = classical_registration(frame, cfg)
                method = "classical" if result else "invalid"
        if result:
            matrix, source, target, error = result
            matrix = smoother.update(matrix, source, target, cfg["max_error_ft"])
            error = max(error, reprojection_error(matrix, source, target))
            previous_gray, previous_points, previous_world = gray, source, target
            hold = 0
            valid = True
        else:
            hold += 1
            # A held estimate is recorded for diagnostics but is never used for projection.
            matrix = smoother.matrix if hold <= cfg["max_hold_frames"] else None
            error, valid = None, False
            previous_gray = previous_points = previous_world = None
        rows.append(
            dict(
                frame=i,
                valid=valid,
                method=method if valid else "invalid",
                error_ft=error,
                h=None if matrix is None else matrix.ravel().tolist(),
            )
        )
    table = write_table(ctx.path("homographies.parquet"), rows)
    write_json(
        ctx.path("court_status.json"),
        {
            "accepted_frames": int(table.valid.sum()),
            "processed_frames": len(table),
            "projection_available": bool(table.valid.any()),
            "note": "Image-space tracking continues without court coordinates; classical estimates require visual validation.",
        },
    )
    write_json(
        ctx.path("court_anchors.json"),
        {
            "source": cfg["method"],
            "anchors": [],
            "warning": "Internal residuals are not independent court ground truth.",
        },
    )
