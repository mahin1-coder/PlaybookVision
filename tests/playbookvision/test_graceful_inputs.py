import cv2
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from playbookvision.cli import app
from playbookvision.common import Context, read_json
from playbookvision.config import load_config
from playbookvision.teams import run_safe


def test_mov_without_court_exits_clearly_and_leaves_diagnostics(tmp_path):
    source = tmp_path / "crowd.mov"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.full((180, 320, 3), 15, np.uint8))
    writer.release()
    out = tmp_path / "run"
    result = CliRunner().invoke(app, ["run", str(source), "--out", str(out)])
    assert result.exit_code == 1
    assert "No main-court view found" in result.output
    assert (out / "frames.parquet").is_file()
    assert not (out / ".pbv.lock").exists()


def test_indistinguishable_jerseys_abstain_without_losing_image_tracks(tmp_path):
    cfg = load_config()
    ctx = Context(tmp_path / "video.mp4", tmp_path, cfg, 25, 4, 320, 180)
    rows = [
        {
            "frame": f,
            "track_id": i,
            "kind": "player",
            "observed": True,
            "lab_l": 100.0,
            "lab_a": 120.0,
            "lab_b": 130.0,
        }
        for f in range(4)
        for i in [1, 2]
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "tracks.parquet", index=False)
    run_safe(ctx)
    teams = pd.read_parquet(tmp_path / "teams.parquet")
    assert len(teams) == 8 and set(teams.team) == {"unknown"}
    assert (teams.team_confidence == 0).all()
    assert read_json(tmp_path / "teams.json")["identity_source"] == "unavailable"
