"""EM/Hungarian spatial-role alignment and fixed-length trajectory tensors."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from .common import Context, read_json, save_npz, write_json


def learn_roles(positions, max_iterations=50, tolerance=0.001):
    """Fit K=5 canonical positions to N formations using alternating assignments.

    positions: (N, 5, 2). Returns centers (5,2) and role->player indexes (N,5).
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 3 or positions.shape[1:] != (5, 2) or not np.isfinite(positions).all():
        raise ValueError("Role learning expects finite (N, 5, 2) positions")
    if not len(positions):
        return np.full((5, 2), np.nan), np.empty((0, 5), dtype=int)
    centers = (
        KMeans(n_clusters=5, n_init=10, random_state=0)
        .fit(positions.reshape(-1, 2))
        .cluster_centers_
    )
    assignments = np.empty((len(positions), 5), dtype=int)
    for _ in range(max_iterations):
        aligned = []
        for i, formation in enumerate(positions):
            roles, players = linear_sum_assignment(
                np.sum((centers[:, None] - formation[None]) ** 2, axis=2)
            )
            assignments[i, roles] = players
            aligned.append(formation[assignments[i]])
        updated = np.mean(aligned, axis=0)
        delta = np.linalg.norm(updated - centers)
        centers = updated
        if delta < tolerance:
            break
    # Deterministic role numbers: depth first, then lateral position.
    order = np.lexsort((centers[:, 1], centers[:, 0]))
    return centers[order], assignments[:, order]


def align_trajectories(trajectories, **kwargs):
    trajectories = np.asarray(trajectories, float)
    if trajectories.ndim != 4 or trajectories.shape[1:3] != (5, 2):
        raise ValueError("Expected (N, 5, 2, T) trajectories")
    # Opening formation establishes a stable role per player for the entire play.
    opening = trajectories[..., : max(1, trajectories.shape[-1] // 8)].mean(axis=-1)
    centers, assignment = learn_roles(opening, **kwargs)
    aligned = np.array([t[a] for t, a in zip(trajectories, assignment, strict=False)]).reshape(
        trajectories.shape
    )
    return aligned, centers, assignment


def resample_possession(group, pos, cfg, fps):
    start = pos.get("crossing_frame", pos["start_frame"])
    end = min(pos["end_frame"], start + round(cfg["seconds"] * fps) - 1)
    group = group[
        group.frame.between(start, end)
        & group.valid_position
        & (group.kind == "player")
        & (group.team == pos["offense_team"])
    ]
    selected = group.groupby("track_id").size().sort_values(ascending=False).head(5)
    if len(selected) != 5 or end <= start:
        return None, "fewer_than_five_tracks"
    frames = np.linspace(start, end, cfg["samples"])
    trajectories, ids = [], []
    for track_id in selected.index:
        player = group[group.track_id == track_id].sort_values("frame")
        coverage = len(player) / (end - start + 1)
        if (
            coverage < cfg["min_coverage"]
            or player.frame.min() > start + 2
            or player.frame.max() < end - 2
        ):
            return None, "insufficient_track_coverage"
        # Do not bridge occlusions longer than 0.5s during tensor construction.
        if len(player) > 1 and player.frame.diff().max() > max(2, round(0.5 * fps)):
            return None, "long_track_gap"
        trajectories.append(
            np.array(
                [
                    np.interp(frames, player.frame, player[col])
                    for col in ("normalized_x", "normalized_y")
                ]
            )
        )
        ids.append(int(track_id))
    tensor = np.asarray(trajectories)
    if not np.isfinite(tensor).all():
        return None, "invalid_projection"
    return (tensor, ids, frames), None


def run(ctx: Context):
    cfg = ctx.config["roles"]
    tracking = pd.read_parquet(ctx.path("possession_tracking.parquet"))
    possessions = read_json(ctx.path("possessions.json"))
    tensors, ids, track_ids, frames, excluded = [], [], [], [], []
    for pos in possessions:
        data, reason = resample_possession(tracking, pos, cfg, ctx.fps)
        if data is None:
            excluded.append(dict(id=pos["id"], reason=reason))
            continue
        tensor, players, time = data
        tensors.append(tensor)
        track_ids.append(players)
        ids.append(pos["id"])
        frames.append(time)
    raw = np.asarray(tensors).reshape(-1, 5, 2, cfg["samples"])
    if len(raw):
        aligned, centers, assignment = align_trajectories(
            raw, max_iterations=cfg["max_iterations"], tolerance=cfg["tolerance"]
        )
        ordered_ids = np.take_along_axis(np.asarray(track_ids), assignment, axis=1)
    else:
        aligned, centers, ordered_ids = raw, np.full((5, 2), np.nan), np.empty((0, 5), dtype=int)
    save_npz(
        ctx.path("roles.npz"),
        trajectories=aligned,
        centers=centers,
        possession_ids=np.asarray(ids, dtype="U32"),
        track_ids=ordered_ids,
        frames=np.asarray(frames).reshape(-1, cfg["samples"]),
    )
    write_json(
        ctx.path("roles.json"),
        dict(
            included=ids,
            excluded=excluded,
            tensor_shape=list(aligned.shape),
            role_definition="opening-formation spatial role, fixed through each play",
        ),
    )
