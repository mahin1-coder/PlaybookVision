"""Video, JSON, and atomic artifact helpers shared by stages."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Context:
    video: Path
    out: Path
    config: dict
    fps: float
    frame_count: int
    width: int
    height: int

    def path(self, name: str) -> Path:
        return self.out / name


def video_info(path: Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        info = dict(
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if info["fps"] <= 0 or min(info[k] for k in ("width", "height", "frame_count")) <= 0:
            raise ValueError(f"Invalid video metadata: {info}")
        return info
    finally:
        cap.release()


def iter_frames(ctx: Context):
    import cv2

    cap = cv2.VideoCapture(str(ctx.video))
    limit = min(ctx.frame_count, ctx.config["video"]["max_frames"] or ctx.frame_count)
    try:
        for i in range(limit):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Video decode failed at frame {i}; expected {limit} frames")
            yield i, frame
    finally:
        cap.release()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=lambda x: (
                x.item()
                if isinstance(x, np.generic)
                else x.tolist()
                if isinstance(x, np.ndarray)
                else str(x)
            ),
        )
    )
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text())


def write_table(path: Path, records, columns=None) -> pd.DataFrame:
    table = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records, columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    table.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return table


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def device(config: dict) -> str:
    requested = str(config["video"]["device"])
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def contiguous_runs(frames: np.ndarray, max_gap: int = 1) -> list[np.ndarray]:
    if not len(frames):
        return []
    return list(np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) > max_gap) + 1))
