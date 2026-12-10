import cv2
import numpy as np
import pandas as pd

from playbookvision.config import load_config
from playbookvision.detect import dominant_color, referee_score, synthetic_boxes
from playbookvision.render import annotate_broadcast, bgr
from playbookvision.track import interpolate_short_gaps


def test_synthetic_detector_reads_components_without_ground_truth():
    config = load_config()
    image = np.zeros((180, 240, 3), np.uint8)
    for i, color in enumerate(config["teams"]["colors"]):
        cv2.rectangle(image, (30 + i * 60, 60), (46 + i * 60, 90), bgr(color), -1)
    cv2.circle(image, (180, 90), 4, (25, 145, 255), -1)
    boxes = synthetic_boxes(image, config)
    assert sum(kind == "player" for _, _, kind in boxes) == 2
    assert sum(kind == "ball" for _, _, kind in boxes) == 1


def test_solid_jersey_is_not_a_referee_and_has_stable_color():
    crop = np.full((50, 30, 3), (245, 165, 66), np.uint8)
    expected = cv2.cvtColor(crop[:1, :1], cv2.COLOR_BGR2LAB)[0, 0]
    assert np.allclose(dominant_color(crop), expected)
    assert referee_score(crop) < 0.1


def test_short_gap_fill_respects_valid_frames_and_shots():
    base = dict(
        kind="player",
        track_id=1,
        observed=True,
        confidence=0.9,
        x1=0.0,
        y1=0.0,
        x2=10.0,
        y2=20.0,
        court_x=20.0,
        court_y=25.0,
        lab_l=100.0,
        lab_a=120.0,
        lab_b=130.0,
    )
    table = pd.DataFrame(
        [
            dict(base, frame=0, shot_id=0),
            dict(base, frame=4, shot_id=0),
            dict(base, frame=10, shot_id=1),
        ]
    )
    result = interpolate_short_gaps(table, 3, valid_frames={0, 1, 2, 4, 10})
    assert result.frame.tolist() == [0, 1, 2, 4, 10]
    assert not result.loc[result.frame.isin([1, 2]), "observed"].any()
    assert not result.frame.between(5, 9).any()


def test_overlay_uses_box_color_and_preserves_image_shape():
    image = np.zeros((100, 160, 3), np.uint8)
    rows = pd.DataFrame(
        [dict(x1=20, y1=30, x2=50, y2=80, kind="player", team="Home", track_id=5, observed=True)]
    )
    output = annotate_broadcast(image, rows, {"Home": (255, 0, 0)})
    assert output.shape == image.shape
    assert output[50, 20, 0] > 200
    assert not image.any()
