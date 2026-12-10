"""Conservative offensive-half segmentation with ball cues, cuts, and optional OCR."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Context, iter_frames, write_json, write_table


def normalize_positions(points, attack_direction: int, length=94.0, width=50.0):
    """Rotate leftward possessions 180 degrees so offense always attacks right."""
    result = np.asarray(points, float).copy()
    if attack_direction == -1:
        result[..., 0] = length - result[..., 0]
        result[..., 1] = width - result[..., 1]
    return result


def infer_offense(frame, cfg, teams, length=94.0):
    players = frame[(frame.kind == "player") & frame.team.isin(teams)]
    means = {}
    for team, group in players.groupby("team"):
        if group.track_id.nunique() >= cfg["min_players"]:
            means[team] = float(group.x.mean())
    if not means:
        return None
    known = cfg.get("team_attacks_right", {})
    candidates = {}
    for team, x in means.items():
        direction = (1 if known[team] else -1) if team in known else (1 if x > length / 2 else -1)
        if direction * (x - length / 2) >= cfg["min_advance_ft"]:
            candidates[team] = direction
    ball = frame[frame.kind == "ball"]
    if not ball.empty and len(players):
        bx, by = ball.iloc[0][["x", "y"]].to_numpy(dtype=float)
        distances = np.hypot(players.x - bx, players.y - by)
        near = players.loc[distances.idxmin(), "team"]
        if distances.min() < 8 and near in candidates:
            return near, candidates[near]
    if len(candidates) == 1:
        return next(iter(candidates.items()))
    if len(candidates) == 2:
        names = list(candidates)
        if candidates[names[0]] == candidates[names[1]]:
            # Offense tends to be farther from the rim than the defending shell.
            direction = candidates[names[0]]
            ordered = sorted(names, key=lambda t: direction * means[t])
            if abs(means[ordered[0]] - means[ordered[1]]) >= 1.5:
                return ordered[0], direction
    return None


def segment_possessions(
    tracking: pd.DataFrame,
    fps: float,
    cfg: dict,
    teams=("Home", "Away"),
    length=94.0,
    cuts=(),
    resets=(),
):
    """Inclusive frame intervals; every emitted offense survives stable_frames."""
    if tracking.empty:
        return []
    table = tracking[tracking.valid_position] if "valid_position" in tracking else tracking
    boundaries = set(map(int, cuts)) | set(map(int, resets))
    stable = int(cfg["stable_frames"])
    minimum = max(1, int(np.ceil(cfg["min_seconds"] * fps)))
    result, active, pending, pending_start, pending_count = [], None, None, 0, 0
    last_frame, last_shot, unknown_start = None, None, None

    def finish(end, reason):
        nonlocal active
        if active is not None and end - active["start_frame"] + 1 >= minimum:
            result.append(dict(active, end_frame=int(end), end_reason=reason))
        active = None

    for frame, group in table.groupby("frame", sort=True):
        frame = int(frame)
        shot = int(group.shot_id.iloc[0]) if "shot_id" in group else 0
        if last_frame is not None and (
            frame != last_frame + 1 or shot != last_shot or frame in boundaries
        ):
            reason = (
                "camera_cut"
                if shot != last_shot or frame in set(cuts)
                else "shot_clock_reset"
                if frame in set(resets)
                else "tracking_gap"
            )
            finish(last_frame, reason)
            pending, pending_count, unknown_start = None, 0, None
        candidate = infer_offense(group, cfg, teams, length)
        if candidate is None:
            if unknown_start is None:
                unknown_start = frame
            pending, pending_count = None, 0
            if frame - unknown_start + 1 >= stable:
                finish(unknown_start - 1, "uncertain_offense")
        else:
            unknown_start = None
            if candidate != pending:
                pending, pending_start, pending_count = candidate, frame, 1
            else:
                pending_count += 1
            current = (
                None if active is None else (active["offense_team"], active["attack_direction"])
            )
            if pending_count >= stable and candidate != current:
                finish(
                    pending_start - 1,
                    "half_court_crossing"
                    if current and current[0] == candidate[0]
                    else "offense_change",
                )
                active = dict(
                    start_frame=pending_start,
                    crossing_frame=pending_start,
                    offense_team=candidate[0],
                    attack_direction=candidate[1],
                    shot_id=shot,
                )
        last_frame, last_shot = frame, shot
    if last_frame is not None:
        finish(last_frame if unknown_start is None else unknown_start - 1, "end_of_segment")
    for index, row in enumerate(result):
        row.update(
            id=f"possession_{index:04d}",
            duration_seconds=(row["end_frame"] - row["start_frame"] + 1) / fps,
            offense_source="sustained half-court geometry with optional ball proximity",
        )
    return result


def read_shot_clock(ctx: Context):
    cfg = ctx.config["possessions"]["ocr"]
    if not cfg["enabled"]:
        return [], []
    try:
        import easyocr
    except ImportError as e:
        raise RuntimeError(
            "OCR requested: install PlaybookVision with pip install -e '.[ocr]'"
        ) from e
    reader = easyocr.Reader(["en"], gpu=False)
    x, y, w, h = map(int, cfg["roi"])
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > ctx.width or y + h > ctx.height:
        raise ValueError("Shot-clock ROI lies outside source video")
    rows, resets, previous = [], [], None
    for frame_id, frame in iter_frames(ctx):
        if frame_id % cfg["stride"]:
            continue
        texts = reader.readtext(frame[y : y + h, x : x + w], detail=0, allowlist="0123456789.")
        values = []
        for text in texts:
            try:
                value = float(text)
                if 0 <= value <= 24:
                    values.append(value)
            except ValueError:
                continue
        value = values[0] if len(values) == 1 else None
        rows.append(dict(frame=frame_id, clock=value))
        if value is not None:
            if previous is not None and value - previous >= cfg["reset_jump"]:
                resets.append(frame_id)
            previous = value
    return rows, resets


def run(ctx: Context):
    table = pd.read_parquet(ctx.path("tracking.parquet"))
    frames = pd.read_parquet(ctx.path("frames.parquet"))
    clock, resets = read_shot_clock(ctx)
    write_json(ctx.path("shot_clock.json"), dict(samples=clock, resets=resets))
    possessions = segment_possessions(
        table,
        ctx.fps,
        ctx.config["possessions"],
        ctx.config["teams"]["names"],
        ctx.config["court"]["length"],
        cuts=frames.loc[frames.cut, "frame"].tolist(),
        resets=resets,
    )
    write_json(ctx.path("possessions.json"), possessions)
    normalized = table.copy()
    normalized["possession_id"] = ""
    normalized["normalized_x"], normalized["normalized_y"] = np.nan, np.nan
    for pos in possessions:
        mask = normalized.frame.between(pos["start_frame"], pos["end_frame"])
        normalized.loc[mask, "possession_id"] = pos["id"]
        normalized.loc[mask, ["normalized_x", "normalized_y"]] = normalize_positions(
            normalized.loc[mask, ["x", "y"]],
            pos["attack_direction"],
            ctx.config["court"]["length"],
            ctx.config["court"]["width"],
        )
    write_table(ctx.path("possession_tracking.parquet"), normalized)
