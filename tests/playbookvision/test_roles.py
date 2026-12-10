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


def test_role_tensor_rejects_long_occlusion_instead_of_inventing_motion():
    import pandas as pd

    from playbookvision.roles import resample_possession

    rows = [
        dict(
            frame=f,
            track_id=p,
            team="Home",
            kind="player",
            valid_position=True,
            normalized_x=60.0 + p * 5,
            normalized_y=5.0 + p * 8,
        )
        for p in range(5)
        for f in range(30)
        if not (p == 0 and 10 <= f <= 20)
    ]
    pos = dict(start_frame=0, end_frame=29, offense_team="Home")
    config = dict(seconds=8.0, samples=32, min_coverage=0.5)
    data, reason = resample_possession(pd.DataFrame(rows), pos, config, fps=10)
    assert data is None
    assert reason == "long_track_gap"
