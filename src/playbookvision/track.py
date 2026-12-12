"""Supervision ByteTrack with conservative spatial/appearance ID stitching."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .common import Context, write_table
from .detect import DETECTION_COLUMNS


def interpolate_short_gaps(table: pd.DataFrame, max_gap: int, valid_frames=None) -> pd.DataFrame:
    extra = []
    numeric = [
        "x1",
        "y1",
        "x2",
        "y2",
        "court_x",
        "court_y",
        "lab_l",
        "lab_a",
        "lab_b",
        "confidence",
    ]
    for _, group in table.groupby(["shot_id", "track_id"], sort=False):
        records = group.sort_values("frame").to_dict("records")
        for a, b in zip(records[:-1], records[1:], strict=False):
            gap = b["frame"] - a["frame"] - 1
            if not 0 < gap <= max_gap:
                continue
            for frame in range(int(a["frame"]) + 1, int(b["frame"])):
                if valid_frames is not None and frame not in valid_frames:
                    continue
                t = (frame - a["frame"]) / (b["frame"] - a["frame"])
                row = dict(a, frame=frame, observed=False)
                row.update({k: (1 - t) * a[k] + t * b[k] for k in numeric})
                extra.append(row)
    if extra:
        table = pd.concat([table, pd.DataFrame(extra)], ignore_index=True)
    return table.sort_values(["frame", "track_id"]).reset_index(drop=True)


def run(ctx: Context):
    import supervision as sv

    if not hasattr(sv, "ByteTrack"):
        raise RuntimeError("PlaybookVision requires supervision==0.26.1 (sv.ByteTrack)")
    cfg = ctx.config["track"]
    detections = pd.read_parquet(ctx.path("detections.parquet"))
    frames = pd.read_parquet(ctx.path("frames.parquet"))
    valid = set(frames.loc[frames.main_view, "frame"])
    grouped = {int(f): g for f, g in detections.groupby("frame")}
    rows, next_id, shot = [], 1, None
    trackers, mapping, memory = {}, {}, {}
    for meta in frames.itertuples():
        if meta.shot_id != shot:
            trackers = {
                kind: sv.ByteTrack(
                    track_activation_threshold=(
                        cfg["activation_threshold"]
                        if kind == "player"
                        else ctx.config["detect"]["ball_confidence"]
                    ),
                    lost_track_buffer=cfg["lost_buffer"],
                    minimum_matching_threshold=cfg["match_threshold"],
                    frame_rate=max(1, round(ctx.fps)),
                )
                for kind in ("player", "ball")
            }
            mapping, memory, shot = {}, {}, meta.shot_id
        group = grouped.get(meta.frame, detections.iloc[:0])
        for kind in ("player", "ball"):
            subset = group[group.kind == kind].sort_values("confidence", ascending=False)
            subset = subset.head(cfg["max_players"] if kind == "player" else 1).reset_index(
                drop=True
            )
            association_boxes = (
                subset[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32).reshape(-1, 4)
            )
            if kind == "ball":
                # Tiny ball boxes lose IoU after only a few pixels of motion.
                # Expand association boxes, while output/projection use source boxes.
                pad = cfg["ball_association_padding_px"]
                association_boxes += np.array([-pad, -pad, pad, pad], dtype=np.float32)
            sv_detections = sv.Detections(
                xyxy=association_boxes,
                confidence=subset.confidence.to_numpy(dtype=np.float32),
                class_id=np.zeros(len(subset), dtype=int),
                data={"row_index": np.arange(len(subset))},
            )
            tracked = trackers[kind].update_with_detections(sv_detections)
            current = []
            for local_id, index in zip(
                tracked.tracker_id, tracked.data.get("row_index", []), strict=False
            ):
                row = subset.iloc[int(index)].to_dict()
                current.append(((kind, int(local_id)), row))
            occupied = {mapping[key] for key, _ in current if key in mapping}
            unknown = [(key, row) for key, row in current if key not in mapping]
            candidates = [
                (gid, prev)
                for gid, prev in memory.items()
                if gid not in occupied
                and prev["kind"] == kind
                and 0 < meta.frame - prev["frame"] <= cfg["reid_gap_frames"]
            ]
            if unknown and candidates:
                cost = np.full((len(unknown), len(candidates)), 1e6)
                for a, (_, row) in enumerate(unknown):
                    for b, (_, prev) in enumerate(candidates):
                        if not np.isfinite(
                            [row["court_x"], row["court_y"], prev["court_x"], prev["court_y"]]
                        ).all():
                            continue
                        distance = np.linalg.norm(
                            [row["court_x"] - prev["court_x"], row["court_y"] - prev["court_y"]]
                        )
                        color = np.linalg.norm(
                            [row[k] - prev[k] for k in ("lab_l", "lab_a", "lab_b")]
                        )
                        if (
                            distance <= cfg["reid_distance_ft"]
                            and color <= cfg["reid_color_distance"]
                        ):
                            cost[a, b] = distance + color / 20
                a_indices, b_indices = linear_sum_assignment(cost)
                for a, b in zip(a_indices, b_indices, strict=False):
                    if cost[a, b] < 1e6:
                        gid = candidates[b][0]
                        # Retire stale raw IDs; two raw tracks can never own one identity.
                        mapping = {k: v for k, v in mapping.items() if v != gid}
                        mapping[unknown[a][0]] = gid
            for key, row in current:
                if key not in mapping:
                    mapping[key], next_id = next_id, next_id + 1
                gid = mapping[key]
                if gid in memory:
                    for color in ("lab_l", "lab_a", "lab_b"):
                        row[color] = 0.3 * row[color] + 0.7 * memory[gid][color]
                row.update(track_id=gid, observed=True)
                memory[gid] = row.copy()
                rows.append(row)
    table = pd.DataFrame(rows, columns=DETECTION_COLUMNS + ["track_id", "observed"])
    if table.empty:
        raise ValueError(
            "ByteTrack produced no tracks; lower track.activation_threshold or check detections"
        )
    table = interpolate_short_gaps(table, cfg["interpolate_gap_frames"], valid)
    # Gap filling can overlap real detections: always enforce the court occupancy cap.
    players = table[table.kind == "player"].sort_values(["observed", "confidence"], ascending=False)
    players = players.groupby("frame", sort=False).head(cfg["max_players"])
    balls = (
        table[table.kind == "ball"]
        .sort_values(["observed", "confidence"], ascending=False)
        .groupby("frame")
        .head(1)
    )
    write_table(
        ctx.path("tracks.parquet"), pd.concat([players, balls]).sort_values(["frame", "track_id"])
    )
