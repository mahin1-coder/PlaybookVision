"""Reproduce fixture coordinate, held-out reprojection, and identity metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
import typer

from playbookvision.common import read_json, write_json
from playbookvision.court import court_keypoints, project_points
from playbookvision.evaluate import (
    count_id_switches,
    evaluate_homographies,
    evaluate_synthetic_coordinates,
)


def main(data: Path = Path("data"), run_dir: Path = Path("runs/end-to-end")) -> None:
    """Use independent generated ground truth only AFTER pipeline inference."""
    if not read_json(data / "synthetic.json").get("synthetic"):
        raise typer.BadParameter("This evaluator is only for the generated synthetic fixture")
    predicted = pd.read_parquet(run_dir / "tracking.parquet")
    truth = pd.read_parquet(data / "ground_truth.parquet")
    expected = pd.read_parquet(data / "ground_truth_homographies.parquet")
    anchors = {r["frame"] for r in read_json(data / "calibration.json")["frames"]}
    canonical = court_keypoints()
    labels = []
    for row in expected.iloc[::12].itertuples():
        if row.frame in anchors:
            continue
        image = project_points(
            list(canonical.values()), np.linalg.inv(np.array(row.h).reshape(3, 3))
        )
        labels.append(
            dict(frame=row.frame, points=dict(zip(canonical, image.tolist(), strict=True)))
        )
    write_json(run_dir / "heldout_synthetic_landmarks.json", dict(synthetic=True, frames=labels))
    players = truth[truth.kind == "player"]
    per_shot = []
    for shot, group in players.groupby("shot_id"):
        frames = set(group.frame)
        result = count_id_switches(predicted[predicted.frame.isin(frames)], group)
        per_shot.append(dict(shot_id=int(shot), **result))
    report = dict(
        synthetic=True,
        coordinates=evaluate_synthetic_coordinates(predicted, truth),
        homography=evaluate_homographies(
            pd.read_parquet(run_dir / "homographies.parquet"), dict(frames=labels)
        ),
        identity=dict(
            within_shot_switches=sum(r["id_switches"] for r in per_shot),
            per_shot=per_shot,
            including_camera_cuts=count_id_switches(predicted, players),
            note="IDs intentionally reset at camera cuts; within-shot and full-clip switches are reported separately.",
        ),
    )
    write_json(run_dir / "evaluation.json", report)
    print(f"Synthetic evaluation: {run_dir / 'evaluation.json'}")
    print(
        f"Coverage {report['coordinates']['coverage']:.1%}; p95 {report['coordinates']['p95_error_ft']:.3f} ft; "
        f"within-shot ID switches {report['identity']['within_shot_switches']}"
    )


if __name__ == "__main__":
    typer.run(main)
