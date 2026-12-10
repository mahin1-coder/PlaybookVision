import cv2
import numpy as np
import pandas as pd

from playbookvision.pipeline import run_pipeline


def test_cache_checks_artifact_contents_and_force(tmp_path):
    source = tmp_path / "court.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    for _ in range(12):
        frame = np.full((180, 320, 3), (110, 170, 210), np.uint8)
        cv2.line(frame, (30, 145), (280, 35), (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    out = tmp_path / "run"
    run_pipeline(source, out, until="shots")
    manifest = out / ".cache/shots.json"
    original = manifest.read_text()
    run_pipeline(source, out, until="shots")
    assert manifest.read_text() == original
    (out / "frames.parquet").write_bytes(b"corrupted")
    run_pipeline(source, out, until="shots")
    assert len(pd.read_parquet(out / "frames.parquet")) == 12
    rebuilt = manifest.read_text()
    assert rebuilt != original
    run_pipeline(source, out, until="shots", force=True)
    assert manifest.read_text() != rebuilt
    manifest.write_text("{invalid json")
    run_pipeline(source, out, until="shots")
    assert len(pd.read_parquet(out / "frames.parquet")) == 12
    assert not (out / ".pbv.lock").exists()


def test_cli_stage_force_flag(tmp_path):
    from typer.testing import CliRunner

    from playbookvision.cli import app

    source = tmp_path / "court.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    for _ in range(12):
        frame = np.full((180, 320, 3), (110, 170, 210), np.uint8)
        cv2.line(frame, (30, 145), (280, 35), (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    result = CliRunner().invoke(
        app, ["shots", str(source), "--out", str(tmp_path / "run"), "--force"]
    )
    assert result.exit_code == 0, result.output
