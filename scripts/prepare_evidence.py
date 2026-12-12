"""Fixed, blind shot and GT-player crop sampling; preserve explicit visual labels.

SportsMOT has no team labels. Reviewer labels are jersey appearance only, never
court keypoints. All GT-backed EVAL clips are sampled before looking at predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from evaluate_sportsmot import box_iou
from scipy.optimize import linear_sum_assignment


def metadata(data, partition):
    split = json.loads((data / "game-split.json").read_text())
    meta = {r["name"]: r for r in json.loads((data / "basketball-metadata.json").read_text())}
    return [
        (r, meta[r["name"]])
        for r in split["sequences"]
        if r["partition"] == partition and r["gt_expected"]
    ]


def read_frame(data, name, frame):
    cap = cv2.VideoCapture(str(data / "mp4" / f"{name}.mp4"))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, im = cap.read()
        if not ok:
            raise RuntimeError((name, frame))
        return im
    finally:
        cap.release()


def prepare(a):
    rows = metadata(a.data, a.partition)
    frames = []
    gtrows = []
    for row, m in rows:
        for f in range(int(m["seqinfo"]["seqlength"])):
            frames.append((row["name"], f))
        gt = np.loadtxt(
            a.data / row["mirror_split"] / row["name"] / "gt/gt.txt", delimiter=",", ndmin=2
        )
        for r in gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]:
            gtrows.append((row["name"], r))
    rng = np.random.default_rng(42)
    shots = []
    sheet = np.full((5 * 205, 4 * 320, 3), 24, np.uint8)
    prior = (
        json.loads((a.out / "shot_labels.json").read_text())
        if (a.out / "shot_labels.json").exists()
        else []
    )
    for i, k in enumerate(rng.choice(len(frames), 20, replace=False)):
        name, f = frames[k]
        im = read_frame(a.data, name, f)
        x = i % 4 * 320
        y = i // 4 * 205
        sheet[y : y + 180, x : x + 320] = cv2.resize(im, (320, 180))
        cv2.putText(
            sheet,
            f"{i:02d} {name[2:8]} f{f}",
            (x + 5, y + 198),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
        )
        label = next((r for r in prior if r["sequence"] == name and r["frame"] == f), {})
        shots.append(
            {
                "index": i,
                "sequence": name,
                "frame": f,
                "visual_main_view": label.get("visual_main_view"),
                "notes": label.get("notes", ""),
            }
        )
    cv2.imwrite(str(a.out / "shot_sheet_20.jpg"), sheet)
    (a.out / "shot_labels.json").write_text(json.dumps(shots, indent=2) + "\n")
    prior = (
        json.loads((a.out / "team_labels.json").read_text())
        if (a.out / "team_labels.json").exists()
        else []
    )
    crops = []
    for page in range(2):
        sheet = np.full((5 * 250, 5 * 180, 3), 24, np.uint8)
        if page == 0:
            selected = rng.choice(len(gtrows), 50, replace=False)
        for slot, k in enumerate(selected[page * 25 : (page + 1) * 25]):
            i = page * 25 + slot
            name, r = gtrows[k]
            f = int(r[0]) - 1
            im = read_frame(a.data, name, f)
            x1, y1, w, h = r[2:6]
            height, width = im.shape[:2]
            x1, y1, x2, y2 = map(
                int, [max(0, x1), max(0, y1), min(width, x1 + w), min(height, y1 + h)]
            )
            crop = im[y1:y2, x1:x2]
            factor = min(170 / max(1, crop.shape[1]), 212 / max(1, crop.shape[0]))
            resized = cv2.resize(
                crop, (max(1, round(crop.shape[1] * factor)), max(1, round(crop.shape[0] * factor)))
            )
            x = slot % 5 * 180
            y = slot // 5 * 250
            dx = x + (180 - resized.shape[1]) // 2
            sheet[y : y + resized.shape[0], dx : dx + resized.shape[1]] = resized
            cv2.putText(
                sheet,
                f"{i:02d} {name[2:8]}",
                (x + 5, y + 228),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                sheet,
                f"f{f} GT {int(r[1])}",
                (x + 5, y + 245),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            dest = a.out / f"crop_{i:02d}.png"
            cv2.imwrite(str(dest), crop)
            label = next(
                (
                    v
                    for v in prior
                    if v["sequence"] == name and v["frame"] == f and v["gt_id"] == int(r[1])
                ),
                {},
            )
            crops.append(
                {
                    "index": i,
                    "sequence": name,
                    "frame": f,
                    "gt_id": int(r[1]),
                    "box_xyxy": [float(r[2]), float(r[3]), float(r[2] + r[4]), float(r[3] + r[5])],
                    "image": str(dest),
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "jersey_group": label.get("jersey_group"),
                    "notes": label.get("notes", ""),
                }
            )
        cv2.imwrite(str(a.out / f"team_crops_{page + 1}.jpg"), sheet)
    (a.out / "team_labels.json").write_text(json.dumps(crops, indent=2) + "\n")
    (a.out / "sampling.json").write_text(
        json.dumps(
            {
                "partition": a.partition,
                "seed": 42,
                "shot_frame_population": len(frames),
                "player_box_population": len(gtrows),
                "shot_samples": 20,
                "team_samples": 50,
                "method": "Uniform without replacement over every GT-backed source frame and then every GT player box; predictions not used to select.",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "shot_sheet": str(a.out / "shot_sheet_20.jpg"),
                "team_sheets": [str(a.out / f"team_crops_{i}.jpg") for i in [1, 2]],
            }
        )
    )


def score(a):
    shots = json.loads((a.out / "shot_labels.json").read_text())
    crops = json.loads((a.out / "team_labels.json").read_text())
    checks = []
    shot_checks = []
    for r in shots:
        frame_path = a.runs / r["sequence"] / "frames.parquet"
        t = pd.read_parquet(frame_path).set_index("frame") if frame_path.exists() else None
        pred = (
            bool(t.loc[r["frame"], "main_view"])
            if t is not None and r["frame"] in t.index
            else None
        )
        shot_checks.append(
            {
                **r,
                "predicted_main_view": pred,
                "correct": pred == r["visual_main_view"]
                if r["visual_main_view"] is not None
                else None,
            }
        )
    teams = {}
    tables = {}
    gt_paths = {
        r["name"]: a.data / r["mirror_split"] / r["name"] / "gt/gt.txt"
        for r, _ in metadata(a.data, a.partition)
    }
    ground_truth = {}
    for r in crops:
        name = r["sequence"]
        if name not in tables:
            table_path = a.runs / name / "teams.parquet"
            team_path = a.runs / name / "teams.json"
            tables[name] = (
                pd.read_parquet(table_path)
                if table_path.exists()
                else pd.DataFrame(
                    columns=["frame", "kind", "x1", "y1", "x2", "y2", "track_id", "team"]
                )
            )
            teams[name] = (
                json.loads(team_path.read_text())
                if team_path.exists()
                else {"names": ["Home", "Away"], "identity_source": "missing artifact"}
            )
        t = tables[name]
        p = t[(t.frame == r["frame"]) & (t.kind == "player")]
        if name not in ground_truth:
            g = np.loadtxt(gt_paths[name], delimiter=",", ndmin=2)
            ground_truth[name] = g[(g[:, 6] != 0) & (g[:, 7] == 1)]
        gt = ground_truth[name]
        gt = gt[gt[:, 0] == r["frame"] + 1]
        boxes = gt[:, 2:6].copy()
        boxes[:, 2:] += boxes[:, :2]
        ious = box_iou(boxes, p[["x1", "y1", "x2", "y2"]].to_numpy(float))
        best = None
        matched_iou = None
        if ious.size:
            left, right = linear_sum_assignment(-((ious >= 0.5) * 1000 + ious))
            for x, y in zip(left, right, strict=True):
                if int(gt[x, 1]) == r["gt_id"] and ious[x, y] >= 0.5:
                    best, matched_iou = int(y), float(ious[x, y])
                    break
        matched = best is not None
        pred = p.iloc[best].team if matched else None
        # Baseline anonymous identities explicitly order clusters dark to light.
        expected = (
            teams[name]["names"][0 if r["jersey_group"] == "dark" else 1]
            if r["jersey_group"] in ["dark", "light"]
            else None
        )
        checks.append(
            {
                **r,
                "matched_track_id": int(p.iloc[best].track_id) if matched else None,
                "matched_iou": matched_iou,
                "prediction": pred,
                "expected_anonymous_team": expected,
                "correct": pred == expected if expected is not None else None,
            }
        )
    labeled = [r for r in checks if r["correct"] is not None]
    matched = [r for r in labeled if r["matched_track_id"] is not None]
    known = [r for r in shot_checks if r["correct"] is not None]
    report = {
        "partition": a.partition,
        "runs": str(a.runs),
        "shot_labeled": len(known),
        "shot_correct": sum(r["correct"] for r in known),
        "shot_misclassifications": [r for r in known if not r["correct"]],
        "team_labeled": len(labeled),
        "team_correct_including_unmatched_as_wrong": sum(r["correct"] for r in labeled),
        "team_accuracy_including_unmatched_as_wrong": sum(r["correct"] for r in labeled)
        / len(labeled)
        if labeled
        else None,
        "team_total_sampled": len(crops),
        "team_unratable": len(crops) - len(labeled),
        "team_accuracy_all_samples_unratable_as_wrong": sum(r["correct"] for r in labeled)
        / len(crops)
        if crops
        else None,
        "team_matched_tracks": len(matched),
        "team_conditional_accuracy_on_matched": sum(r["correct"] for r in matched) / len(matched)
        if matched
        else None,
        "team_warning": "Visual light/dark uniform labels, anonymous-team mapping fixed by baseline dark-to-light rule; 50-box sample is not full-dataset team GT. Unmatched GT samples count as incorrect for end-to-end accuracy.",
        "team_checks": checks,
        "shot_checks": shot_checks,
    }
    path = a.out / (a.runs.name + "-visual-score.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ["team_checks", "shot_checks", "shot_misclassifications"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partition", choices=["DEV", "EVAL"], default="EVAL")
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    score(a) if a.score else prepare(a)
