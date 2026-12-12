import cv2
import numpy as np
import pandas as pd

from playbookvision import calibration_auto, detect, project, track
from playbookvision.common import Context
from playbookvision.config import load_config


def test_projection_pole_inside_court_is_rejected():
    h = np.linalg.inv(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -47.0]]))
    image = np.zeros((180, 320, 3), np.uint8)
    assert calibration_auto.geometry_evidence(image, h)["reason"] == "inverse_horizon_inside_court"


def test_published_grid_has_correct_extent_without_basket_points():
    grid = calibration_auto.field_grid()
    assert grid.shape == (91, 2)
    assert np.allclose(grid.min(0), [0, 0])
    assert np.allclose(grid.max(0), [94, 50])
    assert len(np.unique(grid[:, 1])) == 7


def test_image_tracking_survives_unavailable_homography(tmp_path):
    video = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 180))
    wood = cv2.cvtColor(np.uint8([[[20, 100, 180]]]), cv2.COLOR_HSV2BGR)[0, 0]
    for _ in range(4):
        frame = np.full((180, 320, 3), wood, dtype=np.uint8)
        cv2.rectangle(frame, (60, 60), (75, 130), (245, 165, 66), -1)
        cv2.rectangle(frame, (200, 60), (215, 130), (80, 83, 239), -1)
        writer.write(frame)
    writer.release()
    cfg = load_config()
    cfg["detect"]["backend"] = "synthetic"
    out = tmp_path / "run"
    out.mkdir()
    ctx = Context(video, out, cfg, 12.0, 4, 320, 180)
    pd.DataFrame({"frame": range(4), "shot_id": 0, "main_view": True}).to_parquet(
        out / "frames.parquet", index=False
    )
    pd.DataFrame({"frame": range(4), "valid": False, "h": [None] * 4}).to_parquet(
        out / "homographies.parquet", index=False
    )
    detect.run(ctx)
    detections = pd.read_parquet(out / "detections.parquet")
    assert len(detections[detections.kind == "player"]) == 8
    assert detections[["court_x", "court_y"]].isna().all().all()
    track.run(ctx)
    tracks = pd.read_parquet(out / "tracks.parquet")
    assert len(tracks) >= 2
    tracks["team"] = "unknown"
    tracks.to_parquet(out / "teams.parquet", index=False)
    project.run(ctx)
    positions = pd.read_parquet(out / "tracking.parquet")
    assert len(positions) == len(tracks)
    assert not positions.valid_position.any()
    assert positions[["x", "y"]].isna().all().all()
