import numpy as np

from playbookvision.plays import (
    cluster_distances,
    detect_actions,
    distance_matrix,
    dtw_distance,
    medoid_index,
)


def test_dtw_handles_time_warp():
    a = np.column_stack((np.linspace(0, 1, 40), np.zeros(40)))
    b = np.column_stack((np.linspace(0, 1, 40) ** 1.3, np.zeros(40)))
    assert dtw_distance(a, a) == 0
    assert dtw_distance(a, b) < 0.2


def test_two_families_cluster_and_choose_member_medoid():
    rng = np.random.default_rng(4)
    base = np.repeat(
        np.array([[55, 25], [72, 15], [72, 35], [87, 4], [87, 46]], float)[:, :, None], 16, 2
    )
    first = np.array([base + rng.normal(0, 0.02, base.shape) for _ in range(3)])
    second = first.copy()
    second[:, 0, 1] += np.linspace(0, 18, 16)
    matrix = distance_matrix(np.concatenate([first, second]), 4)
    labels = cluster_distances(matrix, method="agglomerative", min_cluster_size=3, threshold=5)
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    assert medoid_index(matrix, [0, 1, 2]) in (0, 1, 2)
    assert np.allclose(matrix, matrix.T)


def test_no_fake_screens_without_ball_or_defenders():
    tensor = np.repeat(
        np.array([[70, 25], [72, 25], [72, 35], [87, 4], [87, 46]])[:, :, None], 20, 2
    )
    actions = detect_actions(tensor)
    assert not any("screen" in e["action"] for e in actions)


def test_hdbscan_small_input_is_noise():
    assert (cluster_distances(np.zeros((2, 2)), min_cluster_size=3) == -1).all()
