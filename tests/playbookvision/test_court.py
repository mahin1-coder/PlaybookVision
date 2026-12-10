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
