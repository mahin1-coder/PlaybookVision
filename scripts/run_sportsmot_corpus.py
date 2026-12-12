"""Run the actual PBV CLI against a fixed corpus, retaining failed sequences in results."""

import argparse
import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("--data", type=pathlib.Path, required=True)
p.add_argument("--out", type=pathlib.Path, required=True)
p.add_argument("--source", type=pathlib.Path)
p.add_argument("--partition", choices=["DEV", "EVAL", "ALL"], default="ALL")
scope = p.add_mutually_exclusive_group()
scope.add_argument("--gt-only", action="store_true")
scope.add_argument(
    "--unscored-only",
    action="store_true",
    help="Official-test clips without public GT; no tracking accuracy claims",
)
p.add_argument("--until", default="render")
p.add_argument("--workers", type=int, default=1)
p.add_argument("--device")
p.add_argument(
    "--config",
    type=pathlib.Path,
    help="One global experiment configuration for the complete cohort",
)
p.add_argument("--after-corpus", type=pathlib.Path, help="Wait for a previous corpus status file")
p.add_argument(
    "--after-count", type=int, default=0, help="Required completed rows in --after-corpus"
)
a = p.parse_args()
if a.after_corpus and a.after_count <= 0:
    p.error("--after-corpus requires a positive --after-count")
last_wait = None
while a.after_corpus:
    if shutil.disk_usage(pathlib.Path.home()).free < 8_000_000_000:
        raise SystemExit("Mac below 8 GB floor; queued experiment not started")
    try:
        prior = json.loads(a.after_corpus.read_text()) if a.after_corpus.exists() else []
    except (json.JSONDecodeError, FileNotFoundError):
        prior = []
    finished = sum(r.get("status") in ["complete", "failed"] for r in prior)
    if finished >= a.after_count:
        break
    if finished != last_wait:
        print("Waiting for prior corpus", finished, "/", a.after_count, flush=True)
        last_wait = finished
    time.sleep(15)
split = json.loads((a.data / "game-split.json").read_text())
rows = [
    r
    for r in split["sequences"]
    if (a.partition == "ALL" or r["partition"] == a.partition)
    and (not a.gt_only or r["gt_expected"])
    and (not a.unscored_only or not r["gt_expected"])
]
a.out.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env["PBV_MODEL_DIR"] = str(a.data.parent / "models")
if a.source:
    env["PYTHONPATH"] = str(a.source / "src")
for key, value in {
    "YOLO_CONFIG_DIR": "tools/ultralytics",
    "MPLCONFIGDIR": "tools/matplotlib",
    "TORCH_HOME": "tools/torch",
    "NUMBA_CACHE_DIR": "tools/numba",
}.items():
    env[key] = str(a.data.parent / value)


def run(row):
    if shutil.disk_usage(pathlib.Path.home()).free < 8_000_000_000:
        return {**row, "status": "stopped_low_disk"}
    video = a.data / "mp4" / (row["name"] + ".mp4")
    out = a.out / row["name"]
    out.mkdir(exist_ok=True)
    if not video.exists():
        return {**row, "status": "input_not_yet_available"}
    cmd = [
        str(pathlib.Path(".venv-pbv/bin/pbv").resolve()),
        "run" if a.until == "render" else a.until,
        str(video),
        "--out",
        str(out),
    ]
    started = time.monotonic()
    if a.device:
        cmd += ["--device", a.device]
    if a.config:
        cmd += ["--config", str(a.config.resolve())]
    with (out / "corpus-command.log").open("w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    result = {
        **row,
        "command": cmd,
        "returncode": r.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "complete" if r.returncode == 0 else "failed",
        "out": str(out),
    }
    save_status(out / "corpus-status.json", result)
    return result


def save_status(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
    for r in ex.map(run, rows):
        results.append(r)
        save_status(a.out / "corpus-status.json", results)
        print(len(results), "/", len(rows), r["partition"], r["name"], r["status"], flush=True)
