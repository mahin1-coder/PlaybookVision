"""DEV-only input-resolution comparison, at the unchanged 0.25 score threshold."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from evaluate_sportsmot import detection_counts

from playbookvision.calibration_auto import floor_polygon
from playbookvision.court import project_points
from playbookvision.detect import referee_score, torso_crop


def score(observations):
    result = []
    for size in [640, 1280]:
        tp = fp = fn = 0
        for row in observations:
            counts = detection_counts(row["gt_xyxy"], row["predictions"][str(size)])
            tp += counts[0]
            fp += counts[1]
            fn += counts[2]
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        result.append(
            {
                "image_size": size,
                "sampled_DEV_frames": len(observations),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": precision,
                "recall": recall,
                "F1": 2 * precision * recall / max(1e-12, precision + recall),
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--court-runs", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--after-corpus", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument(
        "--after-pid", type=int, help="Wait for one already-running model process to finish"
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        while a.after_pid:
            try:
                os.kill(a.after_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(10)
        if a.after_corpus:
            while True:
                if shutil.disk_usage(Path.home()).free < 8_000_000_000:
                    raise SystemExit("Mac below 8 GB floor")
                status = json.loads(a.after_corpus.read_text()) if a.after_corpus.exists() else []
                if len(status) >= 15 and all(r["status"] in ["complete", "failed"] for r in status):
                    break
                time.sleep(15)
        from ultralytics import YOLO

        model = YOLO(a.weights)
        split = json.loads((a.data / "game-split.json").read_text())
        lookup = {r["name"]: r for r in split["sequences"]}
        names = [
            "v_2j7kLB-vEEk_c001",
            "v_4LXTUim5anY_c002",
            "v_4r8QL_wglzQ_c001",
            "v_BgwzTUxJaeU_c008",
        ]
        rng = np.random.default_rng(42)
        observations = []
        for name in names:
            row = lookup[name]
            assert row["partition"] == "DEV"
            gt = np.loadtxt(
                a.data / row["mirror_split"] / name / "gt/gt.txt", delimiter=",", ndmin=2
            )
            gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
            hom = pd.read_parquet(a.court_runs / name / "homographies.parquet").set_index("frame")
            cap = cv2.VideoCapture(str(a.data / "mp4" / (name + ".mp4")))
            for frame in sorted(
                rng.choice(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 25, replace=False)
            ):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, image = cap.read()
                assert ok
                current = gt[gt[:, 0] == frame + 1, 2:6].copy()
                current[:, 2:] += current[:, :2]
                h = (
                    np.asarray(hom.loc[frame, "h"]).reshape(3, 3)
                    if hom.loc[frame, "valid"]
                    else None
                )
                poly = floor_polygon(image) if h is None else None
                predictions = {}
                for size in [640, 1280]:
                    result = model.predict(
                        image, imgsz=size, conf=0.25, classes=[0], device="mps", verbose=False
                    )[0]
                    boxes = []
                    for box in result.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = box
                        point = [float((x1 + x2) / 2), float(y2)]
                        if h is not None:
                            x, y = project_points([point], h)[0]
                            if not np.isfinite([x, y]).all() or not (
                                -3 <= x <= 97 and -3 <= y <= 53
                            ):
                                continue
                        elif poly is not None and cv2.pointPolygonTest(
                            poly.astype(np.float32), tuple(point), True
                        ) < -0.1 * (y2 - y1):
                            continue
                        if referee_score(torso_crop(image, box)) >= 0.65:
                            continue
                        boxes.append(box.tolist())
                    predictions[str(size)] = boxes
                observations.append(
                    {
                        "sequence": name,
                        "partition": "DEV",
                        "frame": int(frame),
                        "gt_xyxy": current.tolist(),
                        "predictions": predictions,
                    }
                )
            cap.release()
        (a.out / "observations.json").write_text(json.dumps(observations) + "\n")
    observations = json.loads((a.out / "observations.json").read_text())
    assert all(r["partition"] == "DEV" for r in observations)
    values = score(observations)
    chosen = max(values, key=lambda r: (r["F1"], -r["image_size"]))["image_size"]
    report = {
        "partition": "DEV",
        "seed": 42,
        "weight_sha256": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        "selection": "Higher DEV F1 across 25 seeded frames in each of four fixed DEV-game clips; ties prefer native training resolution. Confidence fixed at 0.25. This is a resolution diagnostic, not full-cohort evaluation.",
        "values": values,
        "selected_image_size": chosen,
    }
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
