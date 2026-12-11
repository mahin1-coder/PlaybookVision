import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "sportsmot_evaluation", Path(__file__).resolve().parents[2] / "scripts/evaluate_sportsmot.py"
)
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def test_boxes_duplicate_and_empty_predictions():
    gt = np.array([[0, 0, 10, 10], [30, 0, 40, 10]])
    prediction = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [30, 0, 40, 10]])
    assert evaluation.detection_counts(gt, prediction) == (2, 1, 0)
    assert evaluation.detection_counts(gt, np.empty((0, 4))) == (0, 0, 2)
    assert np.array_equal(evaluation.box_iou(gt, gt), np.eye(2))


def test_threshold_matching_prioritizes_valid_match_count(monkeypatch):
    # A pure maximum-summed-IoU assignment yields one valid match here instead of two.
    monkeypatch.setattr(evaluation, "box_iou", lambda a, b: np.array([[0.9, 0.6], [0.6, 0.49]]))
    assert evaluation.detection_counts(np.zeros((2, 4)), np.zeros((2, 4))) == (2, 0, 0)


@pytest.mark.parametrize("swap", [False, True])
def test_official_trackeval_perfect_and_identity_swap(tmp_path, swap):
    backend = os.environ.get("PBV_TRACKEVAL_PATH")
    if not backend:
        pytest.skip("Set PBV_TRACKEVAL_PATH to the official pinned TrackEval checkout")
    gt = tmp_path / "gt/train/fixture/gt/gt.txt"
    gt.parent.mkdir(parents=True)
    pred = tmp_path / "pred/pbv/data/train/fixture.txt"
    pred.parent.mkdir(parents=True)
    gt_rows = []
    pred_rows = []
    for frame in range(1, 5):
        for identity, x in [(1, 0), (2, 30)]:
            predicted = 3 - identity if swap and frame >= 3 else identity
            gt_rows.append(f"{frame},{identity},{x},0,10,10,1,1,1\n")
            pred_rows.append(f"{frame},{predicted},{x},0,10,10,1,-1,-1,-1\n")
    gt.write_text("".join(gt_rows))
    pred.write_text("".join(pred_rows))
    metrics, _, _ = evaluation.official_metrics(
        tmp_path / "gt", tmp_path / "pred", {"train/fixture": 4}, tmp_path / "results", backend
    )
    if swap:
        assert metrics["ID_switches"] == 2
        assert metrics["MOTA"] == pytest.approx(75)
        assert metrics["IDF1"] == pytest.approx(50)
        assert metrics["HOTA"] == pytest.approx(100 / np.sqrt(3))
    else:
        assert metrics == {"HOTA": 100.0, "MOTA": 100.0, "IDF1": 100.0, "ID_switches": 0}
