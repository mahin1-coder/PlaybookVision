"""YOLO detections, torso appearance, referee rejection, and court filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration_auto import floor_polygon as court_floor_polygon
from .common import Context, device, iter_frames, write_table
from .court import project_points
from .models import player_model_path

DETECTION_COLUMNS = [
    "frame",
    "shot_id",
    "kind",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "court_x",
    "court_y",
    "lab_l",
    "lab_a",
    "lab_b",
    "referee_score",
]


def torso_crop(frame, box):
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 + 0.2 * w)), min(frame.shape[1], int(x1 + 0.8 * w))
    y1, y2 = max(0, int(y1 + 0.15 * h)), min(frame.shape[0], int(y1 + 0.55 * h))
    return frame[y1:y2, x1:x2]


def dominant_color(crop):
    import cv2
    from sklearn.cluster import KMeans

    if not crop.size:
        return np.array([128.0, 128.0, 128.0])
    lab = cv2.cvtColor(cv2.resize(crop, (20, 24)), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    if np.unique(lab, axis=0).shape[0] == 1:
        return lab[0]
    model = KMeans(n_clusters=2, n_init=3, random_state=0).fit(lab)
    counts = np.bincount(model.labels_)
    return model.cluster_centers_[int(np.argmax(counts))]


def referee_score(crop):
    """Conservative grayscale vertical-stripe score; not a learned referee model."""
    import cv2

    if not crop.size or min(crop.shape[:2]) < 8:
        return 0.0
    small = cv2.resize(crop, (32, 40))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(float)
    columns = gray.mean(0)
    transitions = np.mean(np.abs(np.diff(columns)) > 22)
    vertical = np.mean(np.abs(np.diff(gray, axis=1)))
    horizontal = np.mean(np.abs(np.diff(gray, axis=0)))
    achromatic = np.mean(hsv[:, :, 1] < 55)
    contrast = min(1.0, np.std(columns) / 48)
    return float(
        achromatic * contrast * min(1.0, transitions * 3) * min(1.0, vertical / (horizontal + 1))
    )


def synthetic_boxes(frame, config):
    """Detect drawn colored components from pixels; never access fixture ground truth."""
    import cv2

    references = config["teams"]["jersey_colors"] or config["teams"]["colors"]
    colors = [(tuple(int(c[i : i + 2], 16) for i in (5, 3, 1)), "player") for c in references]
    colors.append(((25, 145, 255), "ball"))
    result = []
    for color, kind in colors:
        delta = np.linalg.norm(frame.astype(float) - np.array(color), axis=2)
        mask = (delta < (42 if kind == "player" else 48)).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:n]:
            if area < (75 if kind == "player" else 12):
                continue
            if kind == "player" and (h < 12 or w < 5):
                continue
            result.append((np.array([x, y, x + w - 1, y + h - 1], float), 0.99, kind))
    return result


def run(ctx: Context):
    cfg, court = ctx.config["detect"], ctx.config["court"]
    model = ball_model = None
    if cfg["backend"] == "yolo":
        from ultralytics import YOLO

        model = YOLO(player_model_path(ctx, cfg["model"]))
        ball_model = YOLO(player_model_path(ctx, cfg["ball_model"])) if cfg["ball_model"] else None
    meta = pd.read_parquet(ctx.path("frames.parquet")).set_index("frame")
    homographies = pd.read_parquet(ctx.path("homographies.parquet")).set_index("frame")
    rows = []
    for i, frame in iter_frames(ctx):
        if not meta.loc[i].main_view:
            continue
        matrix = (
            np.asarray(homographies.loc[i, "h"]).reshape(3, 3)
            if homographies.loc[i].valid
            else None
        )
        floor_polygon = court_floor_polygon(frame) if matrix is None else None
        boxes = synthetic_boxes(frame, ctx.config) if cfg["backend"] == "synthetic" else []
        if model is not None:
            predictors = [
                (
                    model,
                    [cfg["player_class"]]
                    if ball_model
                    else [cfg["player_class"], cfg["ball_class"]],
                    False,
                )
            ]
            if ball_model:
                predictors.append((ball_model, [cfg["ball_class"]], True))
            for predictor, classes, ball_only in predictors:
                result = predictor.predict(
                    frame,
                    classes=classes,
                    conf=min(cfg["confidence"], cfg["ball_confidence"]),
                    imgsz=cfg["image_size"],
                    device=device(ctx.config),
                    verbose=False,
                )[0]
                for box, score, class_id in zip(
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.conf.cpu().numpy(),
                    result.boxes.cls.cpu().numpy(),
                    strict=True,
                ):
                    kind = (
                        "ball"
                        if ball_only or (ball_model is None and int(class_id) == cfg["ball_class"])
                        else "player"
                    )
                    boxes.append((box, float(score), kind))
        for box, score, kind in boxes:
            if score < cfg["ball_confidence" if kind == "ball" else "confidence"]:
                continue
            x1, y1, x2, y2 = map(float, box)
            point = [(x1 + x2) / 2, y2 if kind == "player" else (y1 + y2) / 2]
            x, y = (np.nan, np.nan) if matrix is None else project_points([point], matrix)[0]
            margin = court["margin_ft"]
            if matrix is not None:
                if not np.isfinite([x, y]).all() or not (
                    -margin <= x <= court["length"] + margin
                    and -margin <= y <= court["width"] + margin
                ):
                    continue
            elif kind == "player" and floor_polygon is not None:
                import cv2

                # Ground contact must lie near visible floor. The image margin follows
                # bbox height because feet units are unavailable without calibration.
                distance = cv2.pointPolygonTest(
                    floor_polygon.astype(np.float32), tuple(map(float, point)), True
                )
                if distance < -0.1 * (y2 - y1):
                    continue
            crop = torso_crop(frame, box)
            stripe = referee_score(crop) if kind == "player" else 0.0
            if stripe >= cfg["referee_threshold"]:
                continue
            color = dominant_color(crop) if kind == "player" else [0.0, 0.0, 0.0]
            rows.append(
                dict(
                    frame=i,
                    shot_id=int(meta.loc[i].shot_id),
                    kind=kind,
                    confidence=float(score),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    court_x=float(x),
                    court_y=float(y),
                    lab_l=float(color[0]),
                    lab_a=float(color[1]),
                    lab_b=float(color[2]),
                    referee_score=stripe,
                )
            )
    table = write_table(ctx.path("detections.parquet"), rows, DETECTION_COLUMNS)
    if table.empty or not (table.kind == "player").any():
        raise ValueError(
            "No on-court players detected; inspect registration, view thresholds, and model classes"
        )
