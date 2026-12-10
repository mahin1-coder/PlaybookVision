"""Ground-plane projection and gap-aware Savitzky-Golay smoothing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .common import Context, contiguous_runs, write_table
from .court import project_points


def smooth_trajectory(values, window: int = 9, order: int = 2):
    values = np.asarray(values, float)
    window = min(window, len(values))
    window -= int(window % 2 == 0)
    if window <= order or window < 3:
        return values.copy()
    return savgol_filter(values, window_length=window, polyorder=order, axis=0, mode="interp")


def run(ctx: Context):
    table = pd.read_parquet(ctx.path("teams.parquet")).copy()
    homographies = pd.read_parquet(ctx.path("homographies.parquet")).set_index("frame")
    cfg, court = ctx.config["project"], ctx.config["court"]
    table["x"], table["y"], table["valid_position"] = np.nan, np.nan, False
    for frame, indices in table.groupby("frame").groups.items():
        if frame not in homographies.index or not homographies.loc[frame, "valid"]:
            continue
        group = table.loc[indices]
        points = np.column_stack(
            (
                (group.x1 + group.x2) / 2,
                np.where(group.kind == "ball", (group.y1 + group.y2) / 2, group.y2),
            )
        )
        world = project_points(points, homographies.loc[frame, "h"])
        margin = court["margin_ft"]
        valid = (
            np.isfinite(world).all(1)
            & (world[:, 0] >= -margin)
            & (world[:, 0] <= court["length"] + margin)
            & (world[:, 1] >= -margin)
            & (world[:, 1] <= court["width"] + margin)
        )
        table.loc[indices, ["x", "y"]] = world
        table.loc[indices, "valid_position"] = valid
    table = table.sort_values(["shot_id", "track_id", "frame"]).reset_index(drop=True)
    for _, group in table[table.valid_position].groupby(["shot_id", "track_id"]):
        for run in contiguous_runs(group.frame.to_numpy()):
            indices = group.index.to_numpy()[run]
            table.loc[indices, ["x", "y"]] = smooth_trajectory(
                table.loc[indices, ["x", "y"]], cfg["smooth_window"], cfg["smooth_order"]
            )
    table["time"] = table.frame / ctx.fps
    table["coordinate_units"] = "feet"
    table["position_source"] = np.where(
        table.kind == "ball", "ball_center_ground_plane", "bbox_feet"
    )
    write_table(ctx.path("tracking.parquet"), table.sort_values(["frame", "track_id"]))
