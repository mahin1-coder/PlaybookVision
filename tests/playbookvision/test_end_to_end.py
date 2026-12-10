"""A real MP4 -> cached CLI pipeline test; no detection/registration injection."""

import cv2
import numpy as np
import pandas as pd

from playbookvision.common import read_json
from playbookvision.evaluate import evaluate_synthetic_coordinates
from playbookvision.pipeline import run_pipeline
from playbookvision.synthetic import generate_fixture


def test_synthetic_video_recovers_ground_truth_and_renders(tmp_path):
    video, config = generate_fixture(tmp_path / "data", fps=8, seconds=4, width=640, height=360)
    out = tmp_path / "run"
    run_pipeline(video, out, config)
    tracking = pd.read_parquet(out / "tracking.parquet")
    truth = pd.read_parquet(tmp_path / "data/ground_truth.parquet")
    metrics = evaluate_synthetic_coordinates(tracking, truth)
    assert metrics["coverage"] >= 0.85, metrics
    assert metrics["p95_error_ft"] < 2.5, metrics
    assert metrics["fraction_within_tolerance"] >= 0.95, metrics
    assert metrics["ball_coverage"] >= 0.9, metrics
    assert metrics["ball_mean_error_ft"] < 2.5, metrics
    assert tracking[tracking.kind == "player"].groupby("frame").size().max() <= 10
    assert len(read_json(out / "possessions.json")) == 3
    assert np.load(out / "roles.npz")["trajectories"].shape == (3, 5, 2, 32)
    clusters = read_json(out / "playbook/index.json")["clusters"]
    assert clusters and clusters[0]["count"] == 3
    capture = cv2.VideoCapture(str(out / "demo.mp4"))
    try:
        assert capture.isOpened()
        assert (int(capture.get(3)), int(capture.get(4))) == (640, 360)
        assert capture.get(7) > len(truth.frame.unique())
    finally:
        capture.release()
    before = (out / ".cache/render.json").read_text()
    run_pipeline(video, out, config)
    assert (out / ".cache/render.json").read_text() == before
