import numpy as np
import pytest

from playbookvision.court import (
    HomographySmoother,
    court_keypoints,
    estimate_homography,
    normalize_homography,
    project_points,
    reprojection_error,
)


def test_perspective_roundtrip_with_outlier():
    rng = np.random.default_rng(42)
    image = rng.uniform([50, 50], [1200, 700], (30, 2))
    expected = np.array([[0.09, 0.005, -3], [0.002, 0.07, 1], [0.0001, 0.0002, 1]])
    world = project_points(image, expected)
    world[-1] += [20, 15]
    h, mask, error = estimate_homography(image, world, 0.5)
    assert not mask[-1]
    assert error < 1e-3
    assert np.allclose(project_points(image[:-1], h), world[:-1], atol=1e-3)
    assert np.allclose(project_points(project_points(image, h), np.linalg.inv(h)), image)


@pytest.mark.parametrize("points", [[[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 0], [0, 1]]])
def test_degenerate_correspondences_rejected(points):
    with pytest.raises(ValueError):
        estimate_homography(points, points)


def test_invalid_homography_and_horizon():
    with pytest.raises(ValueError):
        normalize_homography(np.zeros((3, 3)))
    result = project_points([[0, 0]], [[1, 0, 0], [0, 1, 0], [1, 0, 0]])
    assert np.isnan(result).all()


def test_smoothing_rejects_temporal_lag():
    smoother = HomographySmoother(0.1)
    smoother.update(np.eye(3))
    translated = np.array([[1, 0, 20], [0, 1, 0], [0, 0, 1]])
    source = np.array([[0, 0], [100, 0], [0, 100], [100, 100]])
    target = project_points(source, translated)
    result = smoother.update(translated, source, target, max_error=0.5)
    assert reprojection_error(result, source, target) < 0.5
    smoother.reset()
    assert smoother.matrix is None


def test_landmark_template_dimensions():
    assert len(court_keypoints()) == 27
    assert court_keypoints()["right_rim"] == (88.75, 25.0)
    assert court_keypoints(188, 100)["far_right"] == (188.0, 100.0)


def test_orb_ransac_propagates_camera_translation():
    import cv2

    from playbookvision.court import propagate_orb

    rng = np.random.default_rng(5)
    previous = rng.integers(0, 256, (300, 500), dtype=np.uint8)
    transform = np.array([[1.0, 0, 12.0], [0, 1, 7.0]])
    current = cv2.warpAffine(previous, transform, (500, 300))
    result = propagate_orb(previous, current, np.eye(3))
    assert result is not None
    h, _, _, error = result
    assert error < 1.0
    assert np.allclose(project_points([[112.0, 107.0]], h), [[100.0, 100.0]], atol=0.6)


def test_unseeded_classical_registration_recovers_synthetic_court(tmp_path):
    import cv2

    from playbookvision.config import load_config
    from playbookvision.court import classical_registration
    from playbookvision.synthetic import generate_fixture

    source, _ = generate_fixture(tmp_path / "court", repeats=1, fps=6, seconds=2)
    cap = cv2.VideoCapture(str(source))
    try:
        ok, frame = cap.read()
        assert ok
    finally:
        cap.release()
    result = classical_registration(frame, load_config()["court"])
    assert result is not None
    corners = project_points([[85, 475], [205, 95], [800, 95], [925, 475]], result[0])
    assert np.max(np.linalg.norm(corners - [[0, 0], [0, 50], [94, 50], [94, 0]], axis=1)) < 1.0


def test_savgol_preserves_straight_motion_and_short_tracks():
    from playbookvision.project import smooth_trajectory

    path = np.column_stack((np.arange(20), np.arange(20) * 0.5))
    assert np.allclose(smooth_trajectory(path), path)
    assert np.allclose(smooth_trajectory(path[:2]), path[:2])
