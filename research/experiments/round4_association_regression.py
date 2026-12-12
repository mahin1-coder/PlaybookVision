"""Low-confidence observations must bridge moving players without creating new IDs."""

import numpy as np
import pandas as pd

from playbookvision.common import Context
from playbookvision.config import load_config
from playbookvision.track import run


def test_secondary_association_bridges_a_moving_low_score_player(tmp_path):
    cfg = load_config()
    ctx = Context(tmp_path / "video.mp4", tmp_path, cfg, 25, 14, 640, 360)
    rows = []
    for frame in range(14):
        # The player stops during the weak-observation interval. Prediction alone
        # cannot replace the actual low-score motion evidence.
        x = 20 + 6 * frame if frame <= 3 else 38 + max(0, frame - 10) * 3
        score = 0.15 if 3 <= frame <= 9 else 0.9
        rows.append(
            dict(
                frame=frame,
                shot_id=0,
                kind="player",
                confidence=score,
                x1=x,
                y1=40,
                x2=x + 30,
                y2=120,
                court_x=np.nan,
                court_y=np.nan,
                lab_l=100.0,
                lab_a=120.0,
                lab_b=130.0,
                referee_score=0.0,
            )
        )
    association = pd.DataFrame(rows)
    association.to_parquet(tmp_path / "association_detections.parquet", index=False)
    association[association.confidence >= 0.25].to_parquet(
        tmp_path / "detections.parquet", index=False
    )
    pd.DataFrame({"frame": range(14), "shot_id": 0, "main_view": True}).to_parquet(
        tmp_path / "frames.parquet", index=False
    )
    run(ctx)
    tracked = pd.read_parquet(tmp_path / "tracks.parquet")
    assert tracked.track_id.nunique() == 1
    assert set(tracked.frame) == set(range(14))
    assert tracked[tracked.frame.between(3, 9)].observed.all()
    assert (tracked[tracked.frame.between(3, 9)].confidence == 0.15).all()
