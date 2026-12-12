"""Validated, serializable configuration; paths are relative to the YAML file."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import yaml

DEFAULTS = {
    "video": {"max_frames": None, "device": "auto"},
    "court": {
        "length": 94.0,
        "width": 50.0,
        "method": "auto",
        "model": None,
        "calibration": None,
        "propagation": "orb",
        "ema_alpha": 0.4,
        "max_error_ft": 2.5,
        "min_inlier_ratio": 0.6,
        "max_hold_frames": 8,
        "margin_ft": 3.0,
        "keypoint_confidence": 0.4,
        "auto_stride_seconds": 1.0,
        "auto_max_age_seconds": 2.0,
        "auto_min_landmarks": 12,
        "auto_line_support": 0.6,
    },
    "shots": {
        "histogram_threshold": 0.55,
        "min_court_ratio": 0.13,
        "min_line_ratio": 0.0006,
        "min_main_frames": 8,
    },
    "detect": {
        "backend": "yolo",
        "model": "pbv-player-v1.pt",
        "ball_model": "yolo11n.pt",
        "player_class": 0,
        "ball_class": 32,
        "confidence": 0.25,
        "ball_confidence": 0.12,
        "image_size": 640,
        "referee_threshold": 0.65,
    },
    "track": {
        "activation_threshold": 0.25,
        "lost_buffer": 30,
        "match_threshold": 0.8,
        "reid_gap_frames": 20,
        "reid_distance_ft": 5.0,
        "reid_color_distance": 28.0,
        "max_players": 10,
        "ball_association_padding_px": 8.0,
        "interpolate_gap_frames": 8,
    },
    "teams": {
        "names": ["Team A", "Team B"],
        "colors": ["#42a5f5", "#ef5350"],
        "jersey_colors": None,
        "method": "color",
        "embedding_model": "openai/clip-vit-base-patch32",
        "min_track_samples": 3,
    },
    "project": {"smooth_window": 9, "smooth_order": 2},
    "possessions": {
        "stable_frames": 15,
        "min_seconds": 3.0,
        "min_players": 3,
        "min_advance_ft": 2.0,
        "team_attacks_right": {},
        "ocr": {"enabled": False, "roi": None, "stride": 10, "reset_jump": 7},
    },
    "roles": {
        "samples": 64,
        "seconds": 8.0,
        "min_coverage": 0.7,
        "max_iterations": 50,
        "tolerance": 0.001,
    },
    "plays": {
        "method": "hdbscan",
        "min_cluster_size": 3,
        "min_samples": 2,
        "agglomerative_threshold": 20.0,
        "dtw_window": 8,
        "action_distance_ft": 4.0,
    },
    "render": {
        "width": 1920,
        "height": 1080,
        "fps": None,
        "trail_seconds": 1.5,
        "montage_top": 4,
        "diagram_seconds": 5.0,
        "title_seconds": 1.5,
        "codec": "mp4v",
    },
}


def _merge(target: dict, update: dict, prefix: str = "") -> None:
    for key, value in update.items():
        if key not in target:
            raise ValueError(f"Unknown config key: {prefix}{key}")
        if isinstance(target[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{prefix}{key} must be a mapping")
            if target[key]:
                _merge(target[key], value, f"{prefix}{key}.")
            else:
                target[key] = value
        else:
            target[key] = value


def load_config(path: Path | None = None) -> dict:
    cfg = deepcopy(DEFAULTS)
    if path:
        update = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(update, dict):
            raise ValueError("Config must be a YAML mapping")
        _merge(cfg, update)
        for section, key in [
            ("court", "model"),
            ("court", "calibration"),
            ("detect", "model"),
            ("detect", "ball_model"),
        ]:
            value = cfg[section][key]
            if value:
                local = Path(path).resolve().parent / value
                builtin = value == "pbv-player-v1.pt" or re.fullmatch(
                    r"yolo(?:v)?(?:8|11)[nslmx](?:-pose)?\.pt", str(value)
                )
                if section == "court" or local.is_file() or not builtin:
                    cfg[section][key] = str(local.resolve())
    if len(cfg["teams"]["names"]) != 2 or len(set(cfg["teams"]["names"])) != 2:
        raise ValueError("Exactly two distinct team names are required")
    for key in ("colors", "jersey_colors"):
        values = cfg["teams"][key]
        if values is not None and (
            len(values) != 2
            or any(
                not isinstance(c, str)
                or len(c) != 7
                or c[0] != "#"
                or any(v not in "0123456789abcdefABCDEF" for v in c[1:])
                for c in values
            )
        ):
            raise ValueError(f"teams.{key} must contain two #RRGGBB colors")
    for section, key, choices in [
        ("detect", "backend", ["yolo", "synthetic"]),
        ("court", "method", ["auto", "classical", "pose"]),
        ("court", "propagation", ["orb", "flow"]),
        ("teams", "method", ["color", "clip"]),
        ("plays", "method", ["hdbscan", "agglomerative"]),
    ]:
        if cfg[section][key] not in choices:
            raise ValueError(f"{section}.{key} must be one of {choices}")
    if cfg["court"]["length"] <= 0 or cfg["court"]["width"] <= 0:
        raise ValueError("Court dimensions must be positive")
    if not 0 < cfg["court"]["ema_alpha"] <= 1:
        raise ValueError("court.ema_alpha must be in (0, 1]")
    if not 1 <= cfg["track"]["max_players"] <= 10:
        raise ValueError("track.max_players must be between 1 and 10")
    if cfg["roles"]["samples"] < 2 or cfg["roles"]["seconds"] <= 0:
        raise ValueError("roles.samples >= 2 and roles.seconds > 0 are required")
    if cfg["possessions"]["stable_frames"] < 1 or not 1 <= cfg["possessions"]["min_players"] <= 5:
        raise ValueError("Invalid possession stability or player count")
    if cfg["render"]["width"] % 2 or cfg["render"]["height"] % 2:
        raise ValueError("Video output dimensions must be even")
    if cfg["render"]["width"] < 640 or cfg["render"]["height"] < 360:
        raise ValueError("Video output must be at least 640x360")
    if cfg["video"]["max_frames"] is not None and (
        not isinstance(cfg["video"]["max_frames"], int) or cfg["video"]["max_frames"] <= 0
    ):
        raise ValueError("video.max_frames must be a positive integer or null")
    for section, keys in {
        "court": [
            "max_error_ft",
            "auto_stride_seconds",
            "auto_max_age_seconds",
            "auto_min_landmarks",
        ],
        "shots": ["min_main_frames"],
        "detect": ["image_size"],
        "teams": ["min_track_samples"],
        "possessions": ["min_seconds"],
        "roles": ["max_iterations"],
        "plays": ["min_samples", "agglomerative_threshold"],
        "render": ["diagram_seconds", "title_seconds"],
    }.items():
        for key in keys:
            if cfg[section][key] <= 0:
                raise ValueError(f"{section}.{key} must be positive")
    if cfg["plays"]["min_cluster_size"] < 2:
        raise ValueError("plays.min_cluster_size must be at least 2")
    if cfg["plays"]["dtw_window"] < 0 or cfg["possessions"]["ocr"]["stride"] < 1:
        raise ValueError("DTW window must be nonnegative; OCR stride must be positive")
    if cfg["render"]["fps"] is not None and cfg["render"]["fps"] <= 0:
        raise ValueError("render.fps must be positive or null")
    if not 0 < cfg["court"]["auto_line_support"] <= 1:
        raise ValueError("court.auto_line_support must be in (0, 1]")
    if cfg["court"]["auto_min_landmarks"] < 4:
        raise ValueError("court.auto_min_landmarks must be at least 4")
    if not 0 < cfg["roles"]["min_coverage"] <= 1:
        raise ValueError("roles.min_coverage must be in (0, 1]")
    directions = cfg["possessions"]["team_attacks_right"]
    if any(
        team not in cfg["teams"]["names"] or not isinstance(value, bool)
        for team, value in directions.items()
    ):
        raise ValueError("team_attacks_right must map configured team names to true/false")
    if cfg["possessions"]["ocr"]["enabled"] and not cfg["possessions"]["ocr"]["roi"]:
        raise ValueError("Shot-clock OCR requires possessions.ocr.roi")
    return cfg
