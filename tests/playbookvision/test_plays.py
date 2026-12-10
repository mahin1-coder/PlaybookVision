import numpy as np

from playbookvision.plays import (
    cluster_distances,
    detect_actions,
    distance_matrix,
    dtw_distance,
    heuristic_name,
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


def test_hdbscan_separates_two_repeated_families():
    distances = np.full((6, 6), 50.0)
    distances[:3, :3] = 1.0
    distances[3:, 3:] = 1.0
    np.fill_diagonal(distances, 0.0)
    labels = cluster_distances(distances)
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    assert -1 not in labels


def test_screen_requires_handler_proximity_and_adjacent_defender():
    formation = np.array([[70, 25], [72, 25], [73, 36], [87, 4], [87, 46]], float)
    tensor = np.repeat(formation[:, :, None], 20, 2)
    ball = np.repeat(np.array([[70.0], [25.0]]), 20, axis=1)
    defenders = np.repeat(np.array([[[72.0], [27.0]]]), 20, axis=2)
    actions = detect_actions(tensor, ball, defenders)
    assert any(e["action"] == "ball screen" and e["role"] == 1 for e in actions)
    assert not any(e["action"] == "ball screen" for e in detect_actions(tensor, ball))


def test_close_handler_change_is_a_handoff():
    formation = np.array([[70, 25], [72, 25], [73, 36], [87, 4], [87, 46]], float)
    tensor = np.repeat(formation[:, :, None], 20, 2)
    ball = np.repeat(np.array([[70.0], [25.0]]), 20, axis=1)
    ball[0, 10:] = 72.0
    actions = detect_actions(tensor, ball)
    assert any(e["action"] == "handoff" and e["receiver_role"] == 1 for e in actions)


def test_horns_name_requires_both_elbows_and_screen_tag():
    formation = np.array([[65, 25], [75, 17], [75, 33], [87, 4], [87, 46]], float)
    tensor = np.repeat(formation[:, :, None], 20, 2)
    actions = [dict(action="ball screen", role=1, start_sample=3, end_sample=7)]
    assert heuristic_name(tensor, actions) == "Horns PnR"
    assert heuristic_name(tensor, []) != "Horns PnR"
