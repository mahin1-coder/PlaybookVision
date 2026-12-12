"""Histogram cuts and conservative main-court view classification."""

from __future__ import annotations

import numpy as np

from .common import Context, iter_frames, write_json, write_table


def court_masks(frame):
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Hardwood ranges; configurable view thresholds accommodate lighter floors.
    floor = cv2.inRange(hsv, (5, 22, 65), (38, 220, 255))
    white = cv2.inRange(hsv, (0, 0, 165), (179, 65, 255))
    near_floor = cv2.dilate(floor, np.ones((17, 17), np.uint8))
    return floor, cv2.bitwise_and(white, near_floor)


def frame_features(frame):
    import cv2

    small = cv2.resize(frame, (480, 270))
    floor, white = court_masks(small)
    edges = cv2.Canny(white, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 30, minLineLength=45, maxLineGap=15)
    line_length = (
        0.0 if lines is None else sum(np.linalg.norm(line[0, :2] - line[0, 2:]) for line in lines)
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist, float(np.mean(floor > 0)), float(line_length / floor.size)


def run(ctx: Context):
    import cv2

    cfg, rows, previous, shot = ctx.config["shots"], [], None, -1
    for i, frame in iter_frames(ctx):
        hist, ratio, lines = frame_features(frame)
        delta = (
            1.0 if previous is None else cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA)
        )
        cut = previous is None or delta > cfg["histogram_threshold"]
        shot += int(cut)
        rows.append(
            dict(
                frame=i,
                time=i / ctx.fps,
                shot_id=shot,
                cut=cut,
                histogram_difference=float(delta),
                court_ratio=ratio,
                line_ratio=lines,
                main_view=ratio >= cfg["min_court_ratio"] and lines >= cfg["min_line_ratio"],
            )
        )
        previous = hist
    table = write_table(ctx.path("frames.parquet"), rows)
    # Remove brief view-classification flashes, without filling close-ups or replay cuts.
    flag = table.main_view.to_numpy()
    boundaries = np.r_[
        0,
        np.flatnonzero(
            (flag[1:] != flag[:-1])
            | (table.shot_id.to_numpy()[1:] != table.shot_id.to_numpy()[:-1])
        )
        + 1,
        len(flag),
    ]
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=False):
        if end - start < cfg["min_main_frames"]:
            table.loc[start : end - 1, "main_view"] = False
    write_table(ctx.path("frames.parquet"), table)
    write_json(
        ctx.path("shots.json"),
        [
            dict(
                shot_id=int(s),
                start_frame=int(g.frame.min()),
                end_frame=int(g.frame.max()),
                main_frames=int(g.main_view.sum()),
            )
            for s, g in table.groupby("shot_id")
        ],
    )
    if not table.main_view.any():
        raise ValueError(
            "No main-court view found. Use a broadcast segment showing the court and players; view diagnostics were saved to frames.parquet."
        )
