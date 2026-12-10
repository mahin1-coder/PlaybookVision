"""Known-ground-truth video fixtures and full, non-injected pipeline smoke runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .common import write_json, write_table
from .config import load_config
from .court import court_keypoints, court_line_mask, estimate_homography, project_points
from .render import bgr, video_writer


def generate_fixture(
    directory: Path,
    repeats: int = 3,
    fps: float = 12.0,
    seconds: float = 6.0,
    width: int = 1920,
    height: int = 1080,
) -> tuple[Path, Path]:
    """Draw a court, ten players, ball, pans, and cuts. Never read GT during inference."""
    import cv2

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source, config_path = directory / "sample.mp4", directory / "synthetic.yaml"
    if source.exists():
        raise ValueError(f"Refusing to overwrite existing data: {source}")
    if repeats < 1 or fps <= 0 or seconds < 2:
        raise ValueError("Need repeats >= 1, fps > 0, and seconds >= 2")
    cfg = load_config()
    cfg["detect"]["backend"] = "synthetic"
    cfg["teams"]["jersey_colors"] = list(cfg["teams"]["colors"])
    cfg["possessions"].update(stable_frames=3, min_seconds=2.0)
    cfg["roles"].update(samples=32, min_coverage=0.65)
    cfg["render"].update(width=width, height=height, diagram_seconds=3.0, title_seconds=0.6)
    cfg["plays"].update(min_cluster_size=3, agglomerative_threshold=25.0)
    image_points = np.array([[85, 475], [205, 95], [800, 95], [925, 475]], float)
    court_points = np.array([[0, 0], [0, 50], [94, 50], [94, 0]], float)
    h, _, _ = estimate_homography(image_points, court_points)
    inverse = np.linalg.inv(h)
    white = cv2.warpPerspective(court_line_mask(), inverse @ np.diag([1 / 8, 1 / 8, 1]), (960, 540))
    background = np.full((540, 960, 3), (113, 172, 207), np.uint8)
    rng = np.random.default_rng(12)
    for _ in range(350):
        x, y = rng.integers([100, 100], [900, 470])
        cv2.line(background, (x, y), (x + 5, y + 2), (100, 155, 192), 1)
    background[white > 80] = (235, 240, 244)
    cv2.putText(background, "PBV", (455, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (65, 75, 90), 2)
    count, gap = round(seconds * fps), max(4, round(0.7 * fps))
    total = count * repeats + gap * (repeats - 1)
    opening = np.array([[60.0, 25.0], [73.0, 14.0], [73.0, 36.0], [87.0, 4.0], [87.0, 46.0]])
    colors = [bgr(c) for c in cfg["teams"]["colors"]]
    truth, matrices, anchors = [], [], []
    canonical = court_keypoints()
    with video_writer(source, fps, (960, 540)) as writer:
        for frame_id in range(total):
            local, shot = frame_id % (count + gap), frame_id // (count + gap)
            if local >= count:
                image = np.zeros((540, 960, 3), np.uint8)
                cv2.putText(
                    image,
                    "SYNTHETIC CAMERA CUT",
                    (260, 275),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (200, 200, 200),
                    2,
                )
                writer.write(image)
                continue
            phase = local / max(1, count - 1)
            shift = 3 * np.sin(phase * 2 * np.pi)
            translation = np.array([[1.0, 0, shift], [0, 1, 0], [0, 0, 1]])
            world_to_image = translation @ inverse
            image_to_world = h @ np.linalg.inv(translation)
            image = cv2.warpAffine(
                background, translation[:2], (960, 540), borderMode=cv2.BORDER_REPLICATE
            )
            if local == 0:
                anchors.append(
                    dict(
                        frame=frame_id,
                        points=dict(
                            zip(
                                canonical,
                                project_points(list(canonical.values()), world_to_image).tolist(),
                                strict=True,
                            )
                        ),
                    )
                )
            offense = opening.copy()
            offense[0] += [15 * phase, 2 * np.sin(phase * np.pi)]
            offense[1] += [-4 * np.sin(phase * np.pi), 3 * np.sin(phase * np.pi)]
            defense = offense + [4, 1.5]
            for team_index, positions in enumerate((offense, defense)):
                for role, (x, y) in enumerate(positions):
                    px, py = project_points([[x, y]], world_to_image)[0]
                    box = [px - 8, py - 30, px + 8, py]
                    cv2.rectangle(
                        image,
                        (round(box[0]), round(box[1])),
                        (round(box[2]), round(box[3])),
                        colors[team_index],
                        -1,
                    )
                    truth.append(
                        dict(
                            frame=frame_id,
                            shot_id=shot,
                            gt_id=f"player_{team_index}_{role}",
                            kind="player",
                            team=cfg["teams"]["names"][team_index],
                            x=x,
                            y=y,
                            x1=box[0],
                            y1=box[1],
                            x2=box[2],
                            y2=box[3],
                        )
                    )
            ball_world = offense[0] + [1.4, 1.0]
            bx, by = project_points([ball_world], world_to_image)[0]
            cv2.circle(image, (round(bx), round(by)), 4, (25, 145, 255), -1)
            truth.append(
                dict(
                    frame=frame_id,
                    shot_id=shot,
                    gt_id="ball",
                    kind="ball",
                    team="ball",
                    x=ball_world[0],
                    y=ball_world[1],
                    x1=bx - 4,
                    y1=by - 4,
                    x2=bx + 4,
                    y2=by + 4,
                )
            )
            cv2.putText(
                image,
                "SYNTHETIC VIDEO / PIXEL-BASED DETECTION",
                (30, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (35, 45, 60),
                2,
            )
            writer.write(image)
            matrices.append(dict(frame=frame_id, h=image_to_world.ravel().tolist()))
    write_table(directory / "ground_truth.parquet", truth)
    write_table(directory / "ground_truth_homographies.parquet", matrices)
    write_json(directory / "calibration.json", dict(video=str(source), frames=anchors))
    cfg["court"]["calibration"] = "calibration.json"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_json(
        directory / "synthetic.json",
        dict(
            synthetic=True,
            source=str(source),
            fps=fps,
            repeats=repeats,
            frames=total,
            description="Drawn blobs, known geometry; inference never reads ground truth.",
        ),
    )
    return source, config_path


def create_synthetic_run(out: Path, width=1920, height=1080, data_dir: Path = Path("data")):
    """Execute every real stage, selecting a pixel-only detector for colored blobs."""
    from .evaluate import evaluate_synthetic_coordinates
    from .pipeline import run_pipeline

    source, config = Path(data_dir) / "sample.mp4", Path(data_dir) / "synthetic.yaml"
    if not source.exists():
        source, config = generate_fixture(data_dir, width=width, height=height)
    elif not config.exists() or not (Path(data_dir) / "synthetic.json").exists():
        raise ValueError("Existing data/sample.mp4 is real or unrecognized; use pbv run directly")
    ctx = run_pipeline(source, out, config=config)
    report = evaluate_synthetic_coordinates(
        pd.read_parquet(ctx.path("tracking.parquet")),
        pd.read_parquet(Path(data_dir) / "ground_truth.parquet"),
    )
    write_json(ctx.path("synthetic_evaluation.json"), report)
    return ctx
