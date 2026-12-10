import numpy as np

from playbookvision.roles import align_trajectories


def test_permuted_players_align_to_same_roles():
    rng = np.random.default_rng(3)
    formation = np.array([[55, 25], [72, 15], [72, 35], [87, 4], [87, 46]], float)
    base = np.repeat(formation[:, :, None], 24, axis=2)
    base[0, 0] += np.linspace(0, 10, 24)
    tensors = np.array(
        [base[rng.permutation(5)] + rng.normal(0, 0.03, base.shape) for _ in range(12)]
    )
    aligned, centers, assignments = align_trajectories(tensors)
    assert aligned.shape == (12, 5, 2, 24)
    assert np.max(np.std(aligned, axis=0)) < 0.1
    assert all(len(set(a)) == 5 for a in assignments)


def test_roles_follow_player_through_crossing():
    points = np.array([[55, 25], [72, 15], [72, 35], [87, 4], [87, 46]], float)
    tensor = np.repeat(points[:, :, None], 20, 2)
    tensor[0, 0] = np.linspace(55, 92, 20)
    aligned, _, assignment = align_trajectories(tensor[None])
    role = np.flatnonzero(assignment[0] == 0)[0]
    assert np.allclose(aligned[0, role], tensor[0])
