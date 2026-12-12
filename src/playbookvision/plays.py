"""Role-wise DTW, density clustering, medoids, and explicitly heuristic actions."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from .common import Context, read_json, save_npz, write_json


def dtw_distance(a, b, window=8):
    """Euclidean multivariate DTW, matching tslearn's square-root accumulated cost."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not len(a) or not len(b):
        raise ValueError("DTW expects two nonempty (T, features) arrays")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("DTW trajectories must be finite")
    radius = max(int(window), abs(len(a) - len(b)))
    try:
        from tslearn.metrics import dtw

        return float(dtw(a, b, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius))
    except ImportError:
        # Exact dependency-light implementation also used by the synthetic test path.
        previous = np.full(len(b) + 1, np.inf)
        previous[0] = 0.0
        for i in range(1, len(a) + 1):
            current = np.full(len(b) + 1, np.inf)
            for j in range(max(1, i - radius), min(len(b), i + radius) + 1):
                current[j] = np.sum((a[i - 1] - b[j - 1]) ** 2) + min(
                    previous[j], current[j - 1], previous[j - 1]
                )
            previous = current
        return float(np.sqrt(previous[-1]))


def trajectory_distance(a, b, window=8):
    if np.shape(a)[:2] != (5, 2) or np.shape(b)[:2] != (5, 2):
        raise ValueError("Play distance expects (5, 2, T) role tensors")
    return sum(dtw_distance(a[r].T, b[r].T, window) for r in range(5))


def distance_matrix(trajectories, window=8):
    n = len(trajectories)
    result = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            result[i, j] = result[j, i] = trajectory_distance(
                trajectories[i], trajectories[j], window
            )
    return result


def cluster_distances(
    distances, method="hdbscan", min_cluster_size=3, min_samples=2, threshold=20.0
):
    distances = np.asarray(distances, float)
    if (
        distances.ndim != 2
        or distances.shape[0] != distances.shape[1]
        or not np.isfinite(distances).all()
        or np.any(distances < 0)
        or not np.allclose(distances, distances.T)
        or not np.allclose(np.diag(distances), 0)
    ):
        raise ValueError(
            "Expected a finite symmetric nonnegative distance matrix with zero diagonal"
        )
    n = len(distances)
    if n < max(2, min_cluster_size):
        return np.full(n, -1, dtype=int)
    if method == "hdbscan":
        import hdbscan

        return hdbscan.HDBSCAN(
            metric="precomputed",
            min_cluster_size=max(2, min_cluster_size),
            min_samples=min(min_samples, n - 1),
            allow_single_cluster=True,
        ).fit_predict(distances)
    if method != "agglomerative":
        raise ValueError(f"Unknown clustering method: {method}")
    labels = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="average", distance_threshold=threshold
    ).fit_predict(distances)
    for label, count in Counter(labels).items():
        if count < min_cluster_size:
            labels[labels == label] = -1
    return labels


def medoid_index(distances, members):
    members = np.asarray(members, int)
    if not len(members):
        raise ValueError("A medoid requires members")
    return int(members[np.argmin(np.asarray(distances)[np.ix_(members, members)].sum(1))])


def _events(mask, kind, role, minimum=2):
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int))
    return [
        dict(action=kind, role=int(role), start_sample=int(a), end_sample=int(b - 1))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=False)
        if b - a >= minimum
    ]


def detect_actions(tensor, ball=None, defenders=None, distance=4.0, length=94.0, width=50.0):
    """Proximity/motion tags; defender-dependent screens require visible defenders."""
    p = np.asarray(tensor, float)  # role, xy, time
    t = p.shape[-1]
    ball = np.full((2, t), np.nan) if ball is None else np.asarray(ball, float)
    defenders = np.empty((0, 2, t)) if defenders is None else np.asarray(defenders, float)
    speed = np.linalg.norm(np.diff(p, axis=2, prepend=p[:, :, :1]), axis=1)
    ball_distance = np.linalg.norm(p - ball[None], axis=1)
    valid_ball = np.isfinite(ball).all(0)
    handler = np.full(t, -1, dtype=int)
    handler[valid_ball] = np.argmin(ball_distance[:, valid_ball], axis=0)
    handler[np.nan_to_num(np.min(ball_distance, axis=0), nan=np.inf) > 7] = -1
    events = []
    for r in range(5):
        rim_distance = np.linalg.norm(p[r] - np.array([[length - 5.25], [width / 2]]), axis=0)
        cut = np.zeros(t, bool)
        span = max(3, t // 4)
        for k in range(span, t):
            if rim_distance[k - span] - rim_distance[k] >= 10 and rim_distance[k] < 12:
                cut[k - span : k + 1] = True
        events += _events(cut, "cut to rim", r)
        corner = (p[r, 0] > length - 15) & ((p[r, 1] < 6) | (p[r, 1] > width - 6))
        events += _events(corner, "corner spacing", r, max(2, t // 4))
        if len(defenders):
            defender_distance = np.linalg.norm(defenders - p[r][None], axis=1)
            near_defender = np.any(defender_distance < distance, axis=0)
            screen = np.zeros(t, bool)
            offball = np.zeros(t, bool)
            for k in range(t):
                if handler[k] >= 0 and handler[k] != r:
                    screen[k] = (
                        np.linalg.norm(p[r, :, k] - p[handler[k], :, k]) < distance
                        and near_defender[k]
                        and speed[r, k] < 0.9
                    )
                for other in range(5):
                    if other != r and other != handler[k]:
                        offball[k] |= (
                            np.linalg.norm(p[r, :, k] - p[other, :, k]) < distance
                            and speed[other, k] > 0.4
                            and speed[r, k] < 0.9
                            and near_defender[k]
                        )
            events += _events(screen, "ball screen", r)
            events += _events(offball, "off-ball screen", r)
    for k in range(1, t):
        a, b = handler[k - 1], handler[k]
        if a >= 0 and b >= 0 and a != b and np.linalg.norm(p[a, :, k] - p[b, :, k]) < distance:
            events.append(
                dict(
                    action="handoff",
                    role=int(a),
                    receiver_role=int(b),
                    start_sample=k - 1,
                    end_sample=k,
                )
            )
    return events


def heuristic_name(tensor, actions, length=94.0, width=50.0):
    tags = {event["action"] for event in actions}
    opening = tensor[:, :, : max(1, tensor.shape[-1] // 8)].mean(2)
    elbow = [
        np.any(np.linalg.norm(opening - [length - 19, width / 2 + side * 8], axis=1) < 7)
        for side in (-1, 1)
    ]
    if "ball screen" in tags and all(elbow):
        return "Horns PnR"
    if "ball screen" in tags and "off-ball screen" in tags:
        screens = [e for e in actions if e["action"] == "ball screen"]
        backs = [e for e in actions if e["action"] == "off-ball screen"]
        if any(
            a["role"] != b["role"]
            and abs(a["start_sample"] - b["start_sample"]) < tensor.shape[-1] // 4
            and tensor[b["role"], 0, b["start_sample"]] > tensor[a["role"], 0, a["start_sample"]]
            for a in screens
            for b in backs
        ):
            return "Spain PnR"
    if "off-ball screen" in tags and any(opening[:, 0] > length - 12):
        return "Floppy"
    if "cut to rim" in tags and np.all(
        np.linalg.norm(opening - [length - 5.25, width / 2], axis=1) > 20
    ):
        return "5-out drive"
    if "ball screen" in tags:
        return "Pick-and-roll"
    if "handoff" in tags:
        return "Handoff set"
    return "Motion set" if "cut to rim" in tags else "Spacing set"


def sample_context(tracking, pos, frames, offensive_ids):
    ball = np.full((2, len(frames)), np.nan)
    defense = tracking[
        (tracking.possession_id == pos["id"])
        & (tracking.kind == "player")
        & (tracking.team != pos["offense_team"])
        & (tracking.team != "unknown")
    ]
    defender_ids = defense.groupby("track_id").size().nlargest(5).index
    defenders = np.full((len(defender_ids), 2, len(frames)), np.nan)
    group = tracking[tracking.possession_id == pos["id"]]
    for i, frame in enumerate(frames):
        rows = group[(group.frame - frame).abs() <= 0.6]
        b = rows[(rows.kind == "ball") & rows.valid_position]
        if len(b):
            ball[:, i] = b.iloc[0][["normalized_x", "normalized_y"]].to_numpy(float)
        for j, track_id in enumerate(defender_ids):
            d = rows[(rows.track_id == track_id) & rows.valid_position]
            if len(d):
                defenders[j, :, i] = d.iloc[0][["normalized_x", "normalized_y"]].to_numpy(float)
    return ball, defenders


def run(ctx: Context):
    from .render import render_diagram

    cfg = ctx.config["plays"]
    data = np.load(ctx.path("roles.npz"), allow_pickle=False)
    tensors, ids = data["trajectories"], data["possession_ids"]
    possessions = {p["id"]: p for p in read_json(ctx.path("possessions.json"))}
    tracking = pd.read_parquet(ctx.path("possession_tracking.parquet"))
    distances = distance_matrix(tensors, cfg["dtw_window"])
    save_npz(ctx.path("playbook/distances.npz"), distances=distances, possession_ids=ids)
    clusters, labels = [], np.full(len(ids), -1, dtype=int)
    for team in ctx.config["teams"]["names"]:
        indices = np.array(
            [i for i, pid in enumerate(ids) if possessions[str(pid)]["offense_team"] == team],
            dtype=int,
        )
        if not len(indices):
            continue
        local = cluster_distances(
            distances[np.ix_(indices, indices)],
            cfg["method"],
            cfg["min_cluster_size"],
            cfg["min_samples"],
            cfg["agglomerative_threshold"],
        )
        for label in sorted(set(local) - {-1}):
            members = indices[local == label]
            cluster_id = len(clusters)
            labels[members] = cluster_id
            medoid = medoid_index(distances, members)
            action_counts, all_actions = Counter(), []
            medoid_ball = None
            for i in members:
                ball, defenders = sample_context(
                    tracking, possessions[str(ids[i])], data["frames"][i], data["track_ids"][i]
                )
                actions = detect_actions(
                    tensors[i],
                    ball,
                    defenders,
                    cfg["action_distance_ft"],
                    ctx.config["court"]["length"],
                    ctx.config["court"]["width"],
                )
                action_counts.update({e["action"] for e in actions})
                all_actions.append(dict(possession_id=str(ids[i]), events=actions))
                if i == medoid:
                    medoid_actions, medoid_ball = actions, ball
            folder = f"playbook/play_{cluster_id:03d}"
            name = heuristic_name(
                tensors[medoid],
                medoid_actions,
                ctx.config["court"]["length"],
                ctx.config["court"]["width"],
            )
            info = dict(
                id=cluster_id,
                name=name,
                name_is_heuristic=True,
                offense_team=team,
                count=len(members),
                member_possessions=[str(ids[i]) for i in members],
                prototype_possession=str(ids[medoid]),
                prototype=f"{folder}/prototype.npz",
                diagram=f"{folder}/diagram.mp4",
                action_frequency={k: v / len(members) for k, v in action_counts.most_common()},
            )
            save_npz(
                ctx.path(info["prototype"]),
                trajectories=tensors[medoid],
                frames=data["frames"][medoid],
                track_ids=data["track_ids"][medoid],
                ball=medoid_ball,
            )
            write_json(ctx.path(f"{folder}/members.json"), info)
            write_json(ctx.path(f"{folder}/actions.json"), all_actions)
            render_diagram(
                ctx, tensors[medoid], medoid_ball, medoid_actions, ctx.path(info["diagram"]), name
            )
            clusters.append(info)
    write_json(
        ctx.path("playbook/index.json"),
        dict(
            clusters=sorted(clusters, key=lambda c: -c["count"]),
            noise_possessions=[str(ids[i]) for i in np.flatnonzero(labels == -1)],
            method=cfg["method"],
            distance="sum of five role-wise Euclidean DTW distances",
            possession_count=len(ids),
            evidence_status=(
                f"insufficient data ({len(ids)} possessions)"
                if len(ids) < 20
                else "exploratory clusters; tactical validity unverified"
            ),
            insufficient_data=len(ids) < 20,
            notes=(
                "Action tags and play names are unvalidated geometric heuristics. "
                "The 20-possession reporting floor is a conservative display policy, "
                "not statistical proof of a real playbook. Clustering is a smoke test "
                "below that floor. Anonymous teams belong to this source video only."
            ),
        ),
    )
