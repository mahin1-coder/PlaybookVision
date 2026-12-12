"""Dependency-ordered stages with content-verified atomic completion manifests."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

from .common import Context, read_json, video_info, write_json
from .config import load_config

STAGES = (
    "shots",
    "court",
    "detect",
    "track",
    "teams",
    "project",
    "possessions",
    "roles",
    "plays",
    "render",
)
OUTPUTS = {
    "shots": ["frames.parquet", "shots.json"],
    "court": ["homographies.parquet", "court_status.json", "court_anchors.json"],
    "detect": ["detections.parquet"],
    "track": ["tracks.parquet"],
    "teams": ["teams.parquet", "teams.json"],
    "project": ["tracking.parquet"],
    "possessions": ["possessions.json", "possession_tracking.parquet", "shot_clock.json"],
    "roles": ["roles.npz", "roles.json"],
    "plays": ["playbook/index.json", "playbook/distances.npz"],
    "render": ["demo.mp4"],
}
log = logging.getLogger("playbookvision")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stage_outputs(ctx, stage):
    outputs = list(OUTPUTS[stage])
    if stage == "plays":
        for cluster in read_json(ctx.path("playbook/index.json"))["clusters"]:
            outputs += [
                cluster["prototype"],
                cluster["diagram"],
                f"playbook/play_{cluster['id']:03d}/members.json",
                f"playbook/play_{cluster['id']:03d}/actions.json",
            ]
    return outputs


def run_pipeline(
    video: Path,
    out: Path,
    config: Path | None = None,
    until="render",
    force=False,
    only_force_target=False,
    device_override=None,
):
    video, out = Path(video).resolve(), Path(out).resolve()
    if until not in STAGES:
        raise ValueError(f"Unknown stage {until}")
    cfg = load_config(config)
    if device_override:
        cfg["video"]["device"] = device_override
    if not video.is_file():
        raise ValueError(f"Video does not exist: {video}")
    if video == out / "demo.mp4":
        raise ValueError(
            "Input video cannot be the output demo.mp4; choose a different run directory"
        )
    out.mkdir(parents=True, exist_ok=True)
    # Avoid two writers corrupting a shared cache; release the lock even on errors.
    lock = out / ".pbv.lock"
    try:
        fd = os.open(
            lock,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
    except FileExistsError as e:
        raise RuntimeError(
            f"Run directory is locked: {lock}. Remove it only if no PBV process is running."
        ) from e
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        info = video_info(video)
        ctx = Context(video=video, out=out, config=cfg, **info)
        source = {"path": str(video), "sha256": file_hash(video)}
        code = {
            str(p.relative_to(Path(__file__).parent)): file_hash(p)
            for p in Path(__file__).parent.rglob("*.py")
        }
        assets = {}
        for section, key in [
            ("court", "calibration"),
            ("court", "model"),
            ("detect", "model"),
            ("detect", "ball_model"),
        ]:
            path = cfg[section][key]
            # Bare built-in YOLO identifiers are downloaded lazily. Their appearance
            # in CWD after the first inference must not invalidate an otherwise
            # identical run. Explicit local paths are always content fingerprinted.
            if path and Path(path).is_absolute() and Path(path).is_file():
                assets[f"{section}.{key}"] = file_hash(path)
        write_json(
            out / "run.json",
            dict(
                video=source,
                video_info=info,
                config=cfg,
                synthetic=cfg["detect"]["backend"] == "synthetic",
            ),
        )
        previous = []
        for stage in STAGES[: STAGES.index(until) + 1]:
            signature = _digest(
                dict(
                    source=source,
                    config=cfg,
                    code=code,
                    assets=assets,
                    upstream=previous,
                    stage=stage,
                )
            )
            manifest_path = ctx.path(f".cache/{stage}.json")
            redo = force and (not only_force_target or stage == until)
            try:
                manifest = read_json(manifest_path) if manifest_path.exists() else None
            except (json.JSONDecodeError, OSError):
                manifest = None
            if (
                manifest
                and isinstance(manifest, dict)
                and isinstance(manifest.get("outputs"), dict)
                and set(OUTPUTS[stage]).issubset(manifest["outputs"])
                and not redo
                and manifest.get("signature") == signature
                and all(
                    ctx.path(name).is_file() and file_hash(ctx.path(name)) == digest
                    for name, digest in manifest["outputs"].items()
                )
            ):
                log.info("%s: cached", stage)
            else:
                log.info("%s: running", stage)
                manifest_path.unlink(missing_ok=True)
                module = import_module(f"playbookvision.{stage}")
                (module.run_safe if stage == "teams" else module.run)(ctx)
                outputs = {name: file_hash(ctx.path(name)) for name in stage_outputs(ctx, stage)}
                manifest = dict(
                    signature=signature,
                    outputs=outputs,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                )
                write_json(manifest_path, manifest)
            previous.append(_digest(manifest))
        return ctx
    finally:
        lock.unlink(missing_ok=True)
