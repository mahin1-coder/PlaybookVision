"""pbv run and independently cached, dependency-aware stage commands."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from .pipeline import STAGES, run_pipeline

app = typer.Typer(
    no_args_is_help=True,
    help="Track basketball broadcast MP4/MOV video and estimate court trajectories.",
)


def _execute(video, out, config, force, stage, device, target=False):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        ctx = run_pipeline(
            video, out, config, stage, force, only_force_target=target, device_override=device
        )
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        typer.echo(f"PlaybookVision: {exc}", err=True)
        raise typer.Exit(1) from exc
    status_path = ctx.path("court_status.json")
    if status_path.exists():
        from .common import read_json

        status = read_json(status_path)
        if not status.get("projection_available", False):
            typer.echo(
                "Court calibration unavailable: image-space tracking is retained; "
                "2D positions and possession hypotheses are unavailable. "
                "See court_status.json.",
                err=True,
            )
    typer.echo(f"Completed {stage}: {ctx.out}")


@app.command()
def run(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    out: Annotated[Path, typer.Option(help="Run directory")] = Path("runs/default"),
    config: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    force: Annotated[bool, typer.Option(help="Rebuild all stages")] = False,
    device: Annotated[
        str | None, typer.Option(help="auto, cpu, mps, or CUDA index such as 0")
    ] = None,
):
    """Run all stages and produce tracking.parquet, playbook/, and demo.mp4."""
    _execute(video, out, config, force, "render", device)


def _stage_command(stage):
    def command(
        video: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option()] = Path("runs/default"),
        config: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
        force: Annotated[bool, typer.Option(help="Rebuild this stage")] = False,
        device: Annotated[str | None, typer.Option()] = None,
    ):
        _execute(video, out, config, force, stage, device, target=True)

    command.__doc__ = f"Run {stage}; build or reuse its prerequisites. --force rebuilds {stage}."
    return command


for _stage in STAGES:
    app.command(name=_stage)(_stage_command(_stage))


@app.command()
def label(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    out: Annotated[Path, typer.Option()] = Path("calibration.json"),
    frames: Annotated[str, typer.Option(help="Comma-separated source frame numbers")] = "0",
    count: Annotated[
        int | None, typer.Option(min=1, help="Sample this many evenly spaced frames")
    ] = None,
    dataset: Annotated[Path | None, typer.Option(help="Also export a YOLO pose dataset")] = None,
):
    """Click named court landmarks. S saves, N skips, Backspace undoes, Q exits."""
    from .labeling import label_video

    try:
        if count is not None:
            import numpy as np

            from .common import video_info

            total = video_info(video)["frame_count"]
            selected = np.unique(np.linspace(0, total - 1, min(count, total)).astype(int)).tolist()
        else:
            selected = [int(i.strip()) for i in frames.split(",")]
        label_video(video, out, selected, dataset)
    except (ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command()
def evaluate(
    run_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    landmarks: Annotated[Path | None, typer.Option(exists=True)] = None,
    identities: Annotated[Path | None, typer.Option(exists=True)] = None,
    out: Annotated[Path | None, typer.Option()] = None,
    iou: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.5,
):
    """Evaluate held-out landmarks and/or CSV identities; write evaluation.json."""
    from .evaluate import evaluate_run

    if landmarks is None and identities is None:
        raise typer.BadParameter("Provide --landmarks and/or --identities")
    evaluate_run(run_dir, landmarks, identities, out or run_dir / "evaluation.json", iou)
    typer.echo(str(out or run_dir / "evaluation.json"))
