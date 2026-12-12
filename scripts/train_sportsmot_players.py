"""Train an on-court player detector using published DEV GT only.

Internal validation is separated by game, never by adjacent frame. EVAL is neither
read for training nor used for model/threshold selection. Frames and labels remain
external; no keypoint labels are invented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import yaml


def prepare(data, out):
    split = json.loads((data / "game-split.json").read_text())
    meta = {r["name"]: r for r in json.loads((data / "basketball-metadata.json").read_text())}
    rows = [r for r in split["sequences"] if r["partition"] == "DEV" and r["gt_expected"]]
    games = sorted({r["game"] for r in rows})
    random.Random(42).shuffle(games)
    val = {games[-1]}
    records = []
    clipped = invalid = 0
    for row in rows:
        assert row["partition"] == "DEV"
        partition = "val" if row["game"] in val else "train"
        stride = 25 if partition == "val" else 10
        m = meta[row["name"]]
        info = m["seqinfo"]
        width, height = int(info["imwidth"]), int(info["imheight"])
        n = int(info["seqlength"])
        gtfile = data / row["mirror_split"] / row["name"] / "gt/gt.txt"
        gt_sha = hashlib.sha256(gtfile.read_bytes()).hexdigest()
        gt = np.loadtxt(gtfile, delimiter=",", ndmin=2)
        gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
        images = out / "images" / partition
        labels = out / "labels" / partition
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for frame in range(0, n, stride):
            source = (
                data
                / row["mirror_split"]
                / row["name"]
                / info["imdir"]
                / (f"{frame + 1:06d}" + info["imext"])
            )
            stem = row["name"] + f"_f{frame:06d}"
            dest = images / (stem + ".jpg")
            text = []
            for r in gt[gt[:, 0] == frame + 1]:
                raw = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]], float)
                box = np.clip(raw, [0, 0, 0, 0], [width, height, width, height])
                clipped += int(not np.allclose(raw, box))
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:
                    invalid += 1
                    continue
                text.append(
                    f"0 {(x1 + x2) / 2 / width:.9f} {(y1 + y2) / 2 / height:.9f} {(x2 - x1) / width:.9f} {(y2 - y1) / height:.9f}\n"
                )
            # Genuine GT frames with zero valid on-court boxes remain labeled negatives.
            image_bytes = source.read_bytes()
            image_sha = hashlib.sha256(image_bytes).hexdigest()
            if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != image_sha:
                dest.write_bytes(image_bytes)
            (labels / (stem + ".txt")).write_text("".join(text))
            records.append(
                {
                    "sequence": row["name"],
                    "game": row["game"],
                    "global_partition": "DEV",
                    "internal_partition": partition,
                    "source_frame_zero_based": frame,
                    "boxes": len(text),
                    "image": str(dest),
                    "image_sha256": image_sha,
                    "gt_sha256": gt_sha,
                }
            )
    config = {
        "path": str(out.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "names": {0: "player"},
    }
    for partition in ["train", "val"]:
        (out / f"{partition}.txt").write_text(
            "".join(r["image"] + "\n" for r in records if r["internal_partition"] == partition)
        )
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    summary = {
        "global_partition": "DEV_ONLY",
        "seed": 42,
        "training_games": sorted(set(games) - val),
        "validation_games": sorted(val),
        "EVAL_training_frames": 0,
        "training_stride": 10,
        "validation_stride": 25,
        "training_images": sum(r["internal_partition"] == "train" for r in records),
        "validation_images": sum(r["internal_partition"] == "val" for r in records),
        "boxes": sum(r["boxes"] for r in records),
        "clipped_gt_boxes": clipped,
        "invalid_gt_boxes": invalid,
        "records": records,
    }
    (out / "dataset-manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--wait-for-dev",
        type=Path,
        help="Wait for the frozen DEV cohort to finish before allocating training memory",
    )
    a = p.parse_args()
    a.dataset.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(Path.home()).free < 8_000_000_000:
        raise SystemExit("Host below the 8 GB floor; no new work started")
    summary = prepare(a.data, a.dataset)
    small = {k: v for k, v in summary.items() if k != "records"}
    small["dataset_manifest_sha256"] = hashlib.sha256(
        (a.dataset / "dataset-manifest.json").read_bytes()
    ).hexdigest()
    (a.out / "dataset-summary.json").write_text(json.dumps(small, indent=2) + "\n")
    print(json.dumps(small, indent=2), flush=True)
    if a.prepare_only:
        return
    if a.wait_for_dev:
        expected = {
            r["name"]
            for r in json.loads((a.data / "game-split.json").read_text())["sequences"]
            if r["partition"] == "DEV" and r["gt_expected"]
        }
        last = -1
        while True:
            status = json.loads(a.wait_for_dev.read_text()) if a.wait_for_dev.exists() else []
            completed = {r["name"] for r in status}
            if expected <= completed:
                break
            if len(completed) != last:
                print("Waiting for frozen DEV jobs", len(completed), "/", len(expected), flush=True)
                last = len(completed)
            time.sleep(15)
        if shutil.disk_usage(Path.home()).free < 8_000_000_000:
            raise SystemExit("Host below the 8 GB floor; training not started")
    from ultralytics import YOLO

    model = YOLO(a.weights)
    last_check = [0.0]

    def check_space(trainer):
        if time.monotonic() - last_check[0] < 5:
            return
        last_check[0] = time.monotonic()
        if shutil.disk_usage(Path.home()).free < 8_000_000_000:
            raise RuntimeError("Host below 8 GB floor; stopped before a new training batch")

    model.add_callback("on_train_batch_start", check_space)
    # Fixed before EVAL. Use the native, memory-bounded small detector recipe.
    settings = {
        "data": str(a.dataset / "data.yaml"),
        "epochs": 20,
        "patience": 5,
        "imgsz": 640,
        "batch": 2,
        "device": a.device,
        "workers": 0,
        "cache": False,
        "seed": 42,
        "deterministic": True,
        "amp": False,
        "project": str(a.out),
        "name": "dev-only",
        "exist_ok": False,
        "save": True,
        "plots": True,
    }
    (a.out / "training-settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    model.train(**settings)
    print("Training finished; select best.pt by internal DEV-game validation only", flush=True)


if __name__ == "__main__":
    main()
