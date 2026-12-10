import numpy as np
import pandas as pd

from playbookvision.possessions import normalize_positions, segment_possessions


def fixture(intervals):
    rows = []
    for start, end, offense, direction, shot in intervals:
        for frame in range(start, end + 1):
            for team in ("Home", "Away"):
                for role in range(5):
                    x = 70 if direction == 1 else 24
                    x += 3 * direction if team != offense else 0
                    rows.append(
                        dict(
                            frame=frame,
                            shot_id=shot,
                            track_id=(role if team == "Home" else role + 5),
                            team=team,
                            kind="player",
                            x=x + role * 0.3,
                            y=10 + role * 7,
                            valid_position=True,
                        )
                    )
    return pd.DataFrame(rows)


CFG = dict(
    stable_frames=3, min_seconds=0.2, min_players=3, min_advance_ft=2.0, team_attacks_right={}
)


def test_switches_and_cut_boundaries():
    table = fixture([(0, 9, "Home", 1, 0), (10, 19, "Away", -1, 0), (20, 29, "Away", -1, 1)])
    result = segment_possessions(table, 10, CFG, cuts=[0, 20])
    assert [(p["start_frame"], p["end_frame"], p["offense_team"]) for p in result] == [
        (0, 9, "Home"),
        (10, 19, "Away"),
        (20, 29, "Away"),
    ]
    assert result[1]["end_reason"] == "camera_cut"


def test_short_flashes_do_not_switch():
    table = fixture([(0, 9, "Home", 1, 0), (10, 10, "Away", -1, 0), (11, 20, "Home", 1, 0)])
    result = segment_possessions(table, 10, CFG)
    assert len(result) == 1
    assert result[0]["offense_team"] == "Home"


def test_tracking_gaps_and_clock_resets_split():
    table = fixture([(0, 9, "Home", 1, 0), (12, 25, "Home", 1, 0)])
    result = segment_possessions(table, 10, CFG, resets=[19])
    assert [(p["start_frame"], p["end_frame"]) for p in result] == [(0, 9), (12, 18), (19, 25)]


def test_normalization_rotates_left_attacks():
    assert np.allclose(normalize_positions([[5, 3]], -1), [[89, 47]])
    assert np.allclose(normalize_positions([[5, 3]], 1), [[5, 3]])


def test_empty_tracking():
    assert segment_possessions(pd.DataFrame(), 30, CFG) == []


def test_sustained_uncertainty_ends_confirmed_interval():
    table = fixture([(0, 19, "Home", 1, 0)])
    table.loc[table.frame >= 10, "x"] = 47.0
    result = segment_possessions(table, 10, CFG)
    assert len(result) == 1
    assert result[0]["end_frame"] == 9
    assert result[0]["end_reason"] == "uncertain_offense"


def test_visible_ball_breaks_formation_depth_ambiguity():
    table = fixture([(0, 9, "Home", 1, 0)])
    table.loc[table.team == "Home", "x"] = 82.0
    table.loc[table.team == "Away", "x"] = 78.0
    balls = pd.DataFrame(
        [
            dict(
                frame=f,
                shot_id=0,
                track_id=99,
                team="ball",
                kind="ball",
                x=82.0,
                y=10.0,
                valid_position=True,
            )
            for f in range(10)
        ]
    )
    result = segment_possessions(pd.concat([table, balls], ignore_index=True), 10, CFG)
    assert len(result) == 1
    assert result[0]["offense_team"] == "Home"
