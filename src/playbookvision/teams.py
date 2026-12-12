"""Torso color/CLIP clustering with track-level voting and optional kit anchors."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from .common import Context, device, iter_frames, write_json, write_table
from .detect import torso_crop


def _clip_features(ctx: Context, tracks: pd.DataFrame) -> dict[int, np.ndarray]:
    import cv2
    import torch
    from PIL import Image
    from transformers import AutoProcessor, CLIPModel

    name = ctx.config["teams"]["embedding_model"]
    target = "cuda" if device(ctx.config) == "0" else device(ctx.config)
    model = CLIPModel.from_pretrained(name).to(target).eval()
    processor = AutoProcessor.from_pretrained(name)
    samples = tracks[tracks.kind == "player"].groupby("track_id").head(12)
    groups = {int(i): g for i, g in samples.groupby("frame")}
    result = {}
    for frame_id, frame in iter_frames(ctx):
        if frame_id not in groups:
            continue
        group, images, ids = groups[frame_id], [], []
        for row in group.itertuples():
            crop = torso_crop(frame, [row.x1, row.y1, row.x2, row.y2])
            if crop.size:
                images.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                ids.append(row.Index)
        if images:
            inputs = processor(images=images, return_tensors="pt").to(target)
            with torch.no_grad():
                features = model.get_image_features(**inputs)
                features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            result.update(zip(ids, features.cpu().numpy(), strict=False))
    return result


class TeamAssignmentUnavailable(ValueError):
    """Insufficient appearance evidence to separate two teams."""


def _unknown(ctx, table, reason):
    table = table.copy()
    table["team"] = np.where(table.kind == "ball", "ball", "unknown")
    table["team_confidence"] = 0.0
    write_table(ctx.path("teams.parquet"), table)
    write_json(
        ctx.path("teams.json"),
        {
            "names": ctx.config["teams"]["names"],
            "colors": ctx.config["teams"]["colors"],
            "assignment": {},
            "lab_centers": [],
            "track_vote_purity": {},
            "identity_source": "unavailable",
            "warning": reason,
        },
    )


def run(ctx: Context) -> None:
    import cv2

    cfg = ctx.config["teams"]
    table = pd.read_parquet(ctx.path("tracks.parquet"))
    players = table[(table.kind == "player") & table.observed].copy()
    if cfg["method"] == "clip":
        lookup = _clip_features(ctx, players)
        players = players.loc[sorted(lookup)]
        features = np.array([lookup[i] for i in players.index])
    else:
        features = players[["lab_l", "lab_a", "lab_b"]].to_numpy()
    counts = players.groupby("track_id").size()
    eligible = counts[counts >= cfg["min_track_samples"]].index
    keep = players.track_id.isin(eligible).to_numpy()
    if len(eligible) < 2 or len(features[keep]) < 2:
        raise TeamAssignmentUnavailable("Too few observed tracks to separate two teams reliably")
    if np.max(np.ptp(features[keep], axis=0)) < 1e-6:
        raise TeamAssignmentUnavailable("Jersey appearances are indistinguishable")
    fit = KMeans(n_clusters=2, n_init=10, random_state=0).fit(features[keep])
    if len(set(fit.labels_)) != 2:
        raise TeamAssignmentUnavailable("Jersey appearances are indistinguishable")
    players["cluster"] = fit.predict(features)
    color_centers = np.array(
        [
            players.loc[players.cluster == k, ["lab_l", "lab_a", "lab_b"]].mean().to_numpy()
            for k in range(2)
        ]
    )
    if cfg["jersey_colors"]:
        refs = np.array(
            [[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in cfg["jersey_colors"]], np.uint8
        )
        lab = cv2.cvtColor(refs.reshape(1, 2, 3), cv2.COLOR_RGB2LAB).reshape(2, 3).astype(float)
        clusters, teams = linear_sum_assignment(
            np.linalg.norm(color_centers[:, None] - lab[None], axis=2)
        )
        assignment = {int(c): cfg["names"][int(t)] for c, t in zip(clusters, teams, strict=False)}
    else:
        order = np.argsort(color_centers[:, 0])
        assignment = {int(c): cfg["names"][i] for i, c in enumerate(order)}
    votes, purity = {}, {}
    for track_id, group in players.groupby("track_id"):
        count = group.cluster.value_counts()
        votes[int(track_id)] = assignment[int(count.index[0])]
        purity[int(track_id)] = float(count.iloc[0] / count.sum())
    table["team"] = table.track_id.map(votes).fillna("unknown")
    table.loc[table.kind == "ball", "team"] = "ball"
    table["team_confidence"] = table.track_id.map(purity).fillna(0.0)
    write_table(ctx.path("teams.parquet"), table)
    write_json(
        ctx.path("teams.json"),
        dict(
            names=cfg["names"],
            colors=cfg["colors"],
            assignment=assignment,
            lab_centers=color_centers,
            track_vote_purity=purity,
            identity_source="jersey color references"
            if cfg["jersey_colors"]
            else "anonymous clusters, ordered dark to light",
        ),
    )


def run_safe(ctx: Context) -> None:
    """Keep partial CLI results when a known lack of team evidence prevents fitting."""
    try:
        run(ctx)
    except TeamAssignmentUnavailable as exc:
        _unknown(ctx, pd.read_parquet(ctx.path("tracks.parquet")), str(exc))
