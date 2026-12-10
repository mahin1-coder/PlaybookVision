"""Held-out homography residuals and IoU-matched identity switches."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .common import read_json, write_json
from .court import court_keypoints, project_points


def evaluate_homographies(homographies, annotations, length=94.0, width=50.0):
    lookup = homographies.set_index("frame")
    canonical = court_keypoints(length, width)
    records, errors, missing = [], [], []
    for row in annotations["frames"]:
        frame = int(row["frame"])
        if frame not in lookup.index or not lookup.loc[frame, "valid"]:
            missing.append(frame)
            continue
        names = [n for n in row["points"] if n in canonical]
        if not names:
            continue
        source = [row["points"][n] for n in names]
        target = np.array([canonical[n] for n in names])
        residuals = np.linalg.norm(project_points(source, lookup.loc[frame, "h"]) - target, axis=1)
        errors.extend(residuals.tolist())
        records.append(
            dict(frame=frame, landmarks=len(names), rmse_ft=float(np.sqrt(np.mean(residuals**2))))
        )
    return dict(
        evaluated_frames=len(records),
        missing_or_rejected_frames=missing,
        landmark_count=len(errors),
        mean_ft=float(np.mean(errors)) if errors else None,
        rmse_ft=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        p95_ft=float(np.percentile(errors, 95)) if errors else None,
        frames=records,
    )


def box_iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.maximum(0.0, high - low).prod(2)
    area_a = np.maximum(0.0, a[:, 2:] - a[:, :2]).prod(1)
    area_b = np.maximum(0.0, b[:, 2:] - b[:, :2]).prod(1)
    return overlap / np.maximum(1e-9, area_a[:, None] + area_b[None] - overlap)


def count_id_switches(predicted, truth, min_iou=0.5, max_gap=30):
    required = {"frame", "gt_id", "x1", "y1", "x2", "y2"}
    if not required.issubset(truth.columns):
        raise ValueError(f"Identity CSV requires {sorted(required)}")
    if truth.duplicated(["frame", "gt_id"]).any():
        raise ValueError("Duplicate ground-truth identities in a frame")
    boxes, previous, switches, matched, misses, false_positives, events = (
        ["x1", "y1", "x2", "y2"],
        {},
        0,
        0,
        0,
        0,
        [],
    )
    for frame, gt in truth.groupby("frame", sort=True):
        pred = predicted[predicted.frame == frame]
        if "kind" in pred:
            pred = pred[pred.kind == "player"]
        iou = box_iou(gt[boxes], pred[boxes])
        gt_indices, pred_indices = linear_sum_assignment(1 - iou)
        accepted = [
            (a, b) for a, b in zip(gt_indices, pred_indices, strict=False) if iou[a, b] >= min_iou
        ]
        matched += len(accepted)
        misses += len(gt) - len(accepted)
        false_positives += len(pred) - len(accepted)
        for a, b in accepted:
            identity, track_id = str(gt.iloc[a].gt_id), int(pred.iloc[b].track_id)
            if identity in previous:
                last_id, last_frame = previous[identity]
                if last_id != track_id and frame - last_frame <= max_gap:
                    switches += 1
                    events.append(
                        dict(
                            frame=int(frame), gt_id=identity, previous_id=last_id, track_id=track_id
                        )
                    )
            previous[identity] = track_id, frame
    return dict(
        id_switches=switches,
        matched=matched,
        misses=misses,
        false_positives=false_positives,
        iou_threshold=min_iou,
        max_gap_frames=max_gap,
        events=events,
    )


def evaluate_run(run_dir, landmarks, identities, out, iou=0.5):
    result = {}
    metadata = read_json(run_dir / "run.json") if (run_dir / "run.json").exists() else {}
    if landmarks:
        court = metadata.get("config", {}).get("court", {})
        result["homography"] = evaluate_homographies(
            pd.read_parquet(run_dir / "homographies.parquet"),
            read_json(landmarks),
            court.get("length", 94.0),
            court.get("width", 50.0),
        )
    if identities:
        result["tracking"] = count_id_switches(
            pd.read_parquet(run_dir / "tracking.parquet"), pd.read_csv(identities), iou
        )
    write_json(out, result)
    return result


def evaluate_synthetic_coordinates(
    predicted: pd.DataFrame, truth: pd.DataFrame, tolerance_ft: float = 3.0
) -> dict:
    """Match players by frame/team in court space and report accuracy AND coverage.

    Includes observed and short-gap-interpolated positions. Ground truth is used
    only here, after the full image-based pipeline has produced its artifacts.
    """
    errors, total, matched, ball_errors, ball_total = [], 0, 0, [], 0
    predicted = predicted[predicted.valid_position]
    groups = {int(f): g for f, g in predicted.groupby("frame")}
    for frame, gt in truth.groupby("frame"):
        pred = groups.get(int(frame), predicted.iloc[:0])
        for team, players in gt[gt.kind == "player"].groupby("team"):
            total += len(players)
            actual = pred[(pred.kind == "player") & (pred.team == team)]
            if actual.empty:
                continue
            distance = np.linalg.norm(
                players[["x", "y"]].to_numpy()[:, None] - actual[["x", "y"]].to_numpy()[None],
                axis=2,
            )
            a, b = linear_sum_assignment(distance)
            errors.extend(distance[a, b].tolist())
            matched += len(a)
        gt_ball, pred_ball = gt[gt.kind == "ball"], pred[pred.kind == "ball"]
        ball_total += len(gt_ball)
        if len(gt_ball) and len(pred_ball):
            ball_errors.append(
                float(
                    np.linalg.norm(
                        gt_ball.iloc[0][["x", "y"]].to_numpy(float)
                        - pred_ball.iloc[0][["x", "y"]].to_numpy(float)
                    )
                )
            )
    return dict(
        synthetic=True,
        ground_truth_player_positions=total,
        matched_positions=matched,
        coverage=matched / max(1, total),
        tolerance_ft=tolerance_ft,
        mean_error_ft=float(np.mean(errors)) if errors else None,
        p95_error_ft=float(np.percentile(errors, 95)) if errors else None,
        max_error_ft=float(np.max(errors)) if errors else None,
        fraction_within_tolerance=float(np.mean(np.asarray(errors) <= tolerance_ft))
        if errors
        else 0.0,
        ball_mean_error_ft=float(np.mean(ball_errors)) if ball_errors else None,
        ball_coverage=len(ball_errors) / max(1, ball_total),
    )
