"""Default-config MP4/MOV, CPU, negative-video and cache-reuse integration checks.

The positive input is a short DEV excerpt, not an independent accuracy benchmark.
Use --run once, then summarize twice from saved outputs for report confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2


def info(path):
    cap = cv2.VideoCapture(str(path))
    result = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    ok, _ = cap.read()
    cap.release()
    result["decodes"] = ok
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True, help="A DEV basketball clip")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--pbv", type=Path, default=Path(".venv-pbv/bin/pbv"))
    p.add_argument("--package-root", type=Path, help="Optional extracted wheel import directory")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key, tail in {
        "YOLO_CONFIG_DIR": "tools/ultralytics",
        "MPLCONFIGDIR": "tools/matplotlib",
        "TORCH_HOME": "tools/torch",
        "NUMBA_CACHE_DIR": "tools/numba",
        "PBV_MODEL_DIR": "models",
    }.items():
        env[key] = str(a.data_root / tail)
    if a.package_root:
        env["PYTHONPATH"] = str(a.package_root.resolve())
    if a.run:
        if shutil.disk_usage(Path.home()).free < 8_000_000_000:
            raise SystemExit("Mac below the 8 GB floor")
        commands = [
            [
                a.ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(a.video),
                "-t",
                "5",
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-an",
                str(a.out / "real-dev.mp4"),
            ],
            [
                a.ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(a.out / "real-dev.mp4"),
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-an",
                str(a.out / "real-dev.mov"),
            ],
            [
                a.ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=640x360:r=25:d=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                str(a.out / "no-court.mov"),
            ],
        ]
        for command in commands:
            subprocess.run(command, check=True, env=env)
        rows = []
        for name, source, args, expected in [
            ("cpu-mp4", "real-dev.mp4", ["--device", "cpu"], 0),
            ("auto-mov", "real-dev.mov", [], 0),
            ("no-court", "no-court.mov", [], 1),
        ]:
            if shutil.disk_usage(Path.home()).free < 8_000_000_000:
                raise SystemExit("Mac below the 8 GB floor; no new case started")
            command = [
                str(a.pbv.resolve()),
                "run",
                str(a.out / source),
                "--out",
                str(a.out / name),
                *args,
            ]
            with (a.out / (name + ".log")).open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            rows.append(
                {
                    "case": name,
                    "command": command,
                    "input": str(a.out / source),
                    "returncode": result.returncode,
                    "expected_returncode": expected,
                    "source_sha256": hashlib.sha256((a.out / source).read_bytes()).hexdigest(),
                }
            )
        # A second identical real invocation must reuse every cached stage.
        with (a.out / "cache-reuse.log").open("w") as log:
            result = subprocess.run(
                rows[0]["command"], stdout=log, stderr=subprocess.STDOUT, env=env
            )
        (a.out / "commands.json").write_text(
            json.dumps(
                {
                    "cases": rows,
                    "cache_returncode": result.returncode,
                    "package_root": str(a.package_root) if a.package_root else None,
                },
                indent=2,
            )
            + "\n"
        )
    saved = json.loads((a.out / "commands.json").read_text())
    rows = []
    for row in saved["cases"]:
        root = a.out / row["case"]
        log = (a.out / (row["case"] + ".log")).read_text()
        output = {
            "case": row["case"],
            "input": row["input"],
            "input_metadata": info(Path(row["input"])),
            "returncode": row["returncode"],
            "expected_returncode": row["expected_returncode"],
            "no_per_video_config": not any(v == "--config" for v in row["command"]),
            "passed": row["returncode"] == row["expected_returncode"],
        }
        if row["expected_returncode"] == 0:
            outputs = [
                "tracking.parquet",
                "possessions.json",
                "roles.npz",
                "playbook/index.json",
                "demo.mp4",
            ]
            output["artifacts_present"] = all((root / f).is_file() for f in outputs)
            output["demo"] = info(root / "demo.mp4") if (root / "demo.mp4").is_file() else None
            output["passed"] &= output["artifacts_present"]
            output["calibration_abstention_message"] = "Court calibration unavailable" in log
        else:
            output["clear_message"] = "No main-court view found" in log
            output["diagnostics_present"] = (root / "frames.parquet").is_file()
            output["passed"] &= output["clear_message"] and output["diagnostics_present"]
        rows.append(output)
    cached = (a.out / "cache-reuse.log").read_text()
    cache_ok = saved["cache_returncode"] == 0 and all(
        f"{stage}: cached" in cached
        for stage in [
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
        ]
    )
    result = {
        "scope": "Interface/CPU/container-format check on one short DEV excerpt and a synthetic negative, not a new-game accuracy benchmark.",
        "cases": rows,
        "all_passed": all(r["passed"] for r in rows) and cache_ok,
        "all_stages_reused_on_identical_run": cache_ok,
        "CUDA": "not hardware-tested",
        "large_evidence": str(a.out),
    }
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["all_passed"] else 1)


if __name__ == "__main__":
    main()
