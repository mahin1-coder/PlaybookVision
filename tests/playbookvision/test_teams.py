from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from playbookvision.common import Context, write_table
from playbookvision.config import load_config
from playbookvision.teams import run


def test_team_votes_recover_reference_names_despite_bad_crops(tmp_path):
    config = load_config()
    config["teams"]["jersey_colors"] = config["teams"]["colors"]
    rgb = np.array([[[66, 165, 245], [239, 83, 80]]], np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0].astype(float)
    rows = []
    for track in range(4):
        for frame in range(10):
            # Two out of ten torso crops are occluded by the opposite jersey.
            cluster = (track % 2) if frame < 8 else 1 - (track % 2)
            color = lab[cluster]
            rows.append(
                dict(
                    frame=frame,
                    track_id=track,
                    kind="player",
                    observed=True,
                    lab_l=color[0],
                    lab_a=color[1],
                    lab_b=color[2],
                )
            )
    rows.append(
        dict(frame=0, track_id=99, kind="ball", observed=True, lab_l=0.0, lab_a=0.0, lab_b=0.0)
    )
    write_table(tmp_path / "tracks.parquet", rows)
    run(Context(Path("unused.mp4"), tmp_path, config, 30.0, 10, 640, 360))
    output = pd.read_parquet(tmp_path / "teams.parquet")
    for track in range(4):
        player = output[output.track_id == track]
        assert set(player.team) == {config["teams"]["names"][track % 2]}
        assert player.team_confidence.min() >= 0.8
    assert output[output.track_id == 99].team.iloc[0] == "ball"


def test_identical_jerseys_fail_with_actionable_error(tmp_path):
    config = load_config()
    rows = [
        dict(
            frame=f, track_id=t, kind="player", observed=True, lab_l=128.0, lab_a=128.0, lab_b=128.0
        )
        for t in range(2)
        for f in range(4)
    ]
    write_table(tmp_path / "tracks.parquet", rows)
    with pytest.raises(ValueError, match="indistinguishable"):
        run(Context(Path("unused.mp4"), tmp_path, config, 30.0, 4, 640, 360))
