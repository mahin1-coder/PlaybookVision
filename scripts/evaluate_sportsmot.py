"""Evaluate actual PBV artifacts on every GT frame using official TrackEval.

Missing outputs are empty predictions, never silently removed sequences.
Court fitting residuals are internal diagnostics, not independent ground truth.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def box_iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.maximum(0, hi - lo), axis=2)
    area_a = np.prod(np.maximum(0, a[:, 2:] - a[:, :2]), axis=1)
    area_b = np.prod(np.maximum(0, b[:, 2:] - b[:, :2]), axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-12)


def detection_counts(gt, pred, threshold=0.5):
    iou = box_iou(gt, pred)
    if not iou.size:
        return 0, len(pred), len(gt)
    # Maximize valid match count first, then IoU; a low-IoU edge cannot displace a valid match.
    rows, cols = linear_sum_assignment(-((iou >= threshold) * 1000 + iou))
    tp = int(np.sum(iou[rows, cols] >= threshold))
    return tp, len(pred) - tp, len(gt) - tp


def load_trackeval(path=None):
    if path:
        sys.path.insert(0, str(pathlib.Path(path).resolve()))
    # The pinned upstream 2022 evaluator uses deprecated NumPy dtype aliases.
    # These restore identical built-in dtypes, without modifying any metric formula.
    for key, value in [("float", float), ("int", int), ("bool", bool), ("str", str)]:
        if key not in np.__dict__:
            setattr(np, key, value)
    import trackeval

    return trackeval


def official_metrics(data_root, pred_root, sequence_info, output, trackeval_path=None):
    te = load_trackeval(trackeval_path)
    dataset = te.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(data_root),
            "TRACKERS_FOLDER": str(pred_root),
            "OUTPUT_FOLDER": str(output),
            "TRACKERS_TO_EVAL": ["pbv"],
            "SEQ_INFO": dict(sequence_info),
            "SKIP_SPLIT_FOL": True,
            "PRINT_CONFIG": False,
            "BENCHMARK": "MOT17",
            "SPLIT_TO_EVAL": "train",
            "DO_PREPROC": True,
        }
    )
    evaluator = te.Evaluator(
        {
            "USE_PARALLEL": False,
            "PRINT_CONFIG": False,
            "PRINT_RESULTS": False,
            "TIME_PROGRESS": False,
            "DISPLAY_LESS_PROGRESS": True,
            "OUTPUT_SUMMARY": True,
            "OUTPUT_DETAILED": True,
            "PLOT_CURVES": False,
        }
    )
    metrics = [
        te.metrics.HOTA(),
        te.metrics.CLEAR({"PRINT_CONFIG": False}),
        te.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    result, messages = evaluator.evaluate([dataset], metrics)
    value = result[dataset.get_name()]["pbv"]["COMBINED_SEQ"]["pedestrian"]
    return (
        {
            "HOTA": float(np.mean(value["HOTA"]["HOTA"]) * 100),
            "MOTA": float(value["CLEAR"]["MOTA"] * 100),
            "IDF1": float(value["Identity"]["IDF1"] * 100),
            "ID_switches": int(value["CLEAR"]["IDSW"]),
        },
        result,
        messages,
    )


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    raise TypeError(type(value).__name__)


def evaluate(data, runs, out, partition, trackeval_path=None, names=None):
    data = pathlib.Path(data)
    runs = pathlib.Path(runs)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((data / "game-split.json").read_text())
    metadata = {r["name"]: r for r in json.loads((data / "basketball-metadata.json").read_text())}
    selected = [r for r in split["sequences"] if r["partition"] == partition and r["gt_expected"]]
    if names:
        if partition != "DEV":
            raise ValueError(
                "Named development subsets are allowed only on DEV; score all EVAL sequences"
            )
        available = {r["name"] for r in selected}
        if not set(names) <= available:
            raise ValueError("Unknown or non-DEV sequence in development subset")
        selected = [r for r in selected if r["name"] in names]
    pred_root = out / "trackeval_predictions"
    sequence_info = {}
    records = []
    total_tp = total_fp = total_fn = total_frames = total_pred = 0
    residuals = []
    main_frames = accepted_frames = 0
    for row in selected:
        name = row["name"]
        meta = metadata[name]
        nframes = int(meta["seqinfo"]["seqlength"])
        gtfile = data / row["mirror_split"] / name / "gt/gt.txt"
        gt = np.loadtxt(gtfile, delimiter=",", ndmin=2)
        assert gt.shape[1] >= 8
        valid = (gt[:, 6] != 0) & (gt[:, 7] == 1)
        gt = gt[valid]
        assert np.all((gt[:, 0] >= 1) & (gt[:, 0] <= nframes))
        run = runs / name
        det_path = run / "detections.parquet"
        tracks_path = run / "tracks.parquet"
        det = (
            pd.read_parquet(det_path)
            if det_path.exists()
            else pd.DataFrame(columns=["frame", "kind", "x1", "y1", "x2", "y2"])
        )
        tracks = (
            pd.read_parquet(tracks_path)
            if tracks_path.exists()
            else pd.DataFrame(
                columns=["frame", "kind", "x1", "y1", "x2", "y2", "track_id", "confidence"]
            )
        )
        det = det[det.kind == "player"]
        tracks = tracks[tracks.kind == "player"]
        det_groups = {
            int(k): v[["x1", "y1", "x2", "y2"]].to_numpy(float) for k, v in det.groupby("frame")
        }
        gt_groups = {int(k) - 1: v for k, v in pd.DataFrame(gt).groupby(0)}
        tp = fp = fn = 0
        for frame in range(nframes):
            rows_gt = gt_groups.get(frame)
            boxes = np.empty((0, 4)) if rows_gt is None else rows_gt[[2, 3, 4, 5]].to_numpy(float)
            if len(boxes):
                boxes[:, 2:] += boxes[:, :2]
            counts = detection_counts(boxes, det_groups.get(frame, np.empty((0, 4))))
            tp += counts[0]
            fp += counts[1]
            fn += counts[2]
        sequence = row["mirror_split"] + "/" + name
        sequence_info[sequence] = nframes
        mot = pred_root / "pbv/data" / row["mirror_split"] / (name + ".txt")
        mot.parent.mkdir(parents=True, exist_ok=True)
        with mot.open("w") as f:
            for r in tracks.sort_values(["frame", "track_id"]).itertuples():
                assert 0 <= r.frame < nframes
                f.write(
                    f"{int(r.frame) + 1},{int(r.track_id)},{r.x1:.6f},{r.y1:.6f},{r.x2 - r.x1:.6f},{r.y2 - r.y1:.6f},{r.confidence:.6f},-1,-1,-1\n"
                )
        framefile = run / "frames.parquet"
        homfile = run / "homographies.parquet"
        nmain = naccepted = 0
        pole_count = 0
        if framefile.exists():
            frame_table = pd.read_parquet(framefile)
            nmain = int(frame_table.main_view.sum())
            main_frames += nmain
            if homfile.exists():
                hom = pd.read_parquet(homfile).merge(
                    frame_table[["frame", "main_view"]], on="frame", validate="one_to_one"
                )
                accepted = hom[hom.valid & hom.main_view]
                naccepted = len(accepted)
                accepted_frames += naccepted
                residuals += accepted.error_ft.dropna().tolist()
                for h in accepted.h:
                    inverse = np.linalg.inv(np.asarray(h).reshape(3, 3))
                    corners = np.array([[0, 0, 1], [94, 0, 1], [94, 50, 1], [0, 50, 1]])
                    denominator = corners @ inverse[2]
                    pole_count += int(denominator.min() < 0 < denominator.max())
        status = (
            json.loads((run / "corpus-status.json").read_text())
            if (run / "corpus-status.json").exists()
            else {"status": "not_recorded"}
        )
        record = {
            **row,
            "frames": nframes,
            "gt_boxes": len(gt),
            "detected_player_boxes": len(det),
            "tracked_player_boxes": len(tracks),
            "tp_iou_05": tp,
            "fp_iou_05": fp,
            "fn_iou_05": fn,
            "main_view_frames": nmain,
            "accepted_main_frames": naccepted,
            "accepted_with_inverse_horizon_inside_court": pole_count,
            "missing_detection_artifact": not det_path.exists(),
            "missing_track_artifact": not tracks_path.exists(),
            "pipeline_status": status["status"],
        }
        records.append(record)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_frames += nframes
        total_pred += len(det)
    tracking, raw, messages = official_metrics(
        data, pred_root, sequence_info, out / "trackeval", trackeval_path
    )
    te = load_trackeval(trackeval_path)
    raw_sequences = raw[next(iter(raw))]["pbv"]
    by_game = []
    for game in sorted({r["game"] for r in records}):
        group = [r for r in records if r["game"] == game]
        keys = [r["mirror_split"] + "/" + r["name"] for r in group]
        values = {key: raw_sequences[key]["pedestrian"] for key in keys}
        h = te.metrics.HOTA().combine_sequences({k: v["HOTA"] for k, v in values.items()})
        c = te.metrics.CLEAR({"PRINT_CONFIG": False}).combine_sequences(
            {k: v["CLEAR"] for k, v in values.items()}
        )
        identity = te.metrics.Identity({"PRINT_CONFIG": False}).combine_sequences(
            {k: v["Identity"] for k, v in values.items()}
        )
        tp = sum(r["tp_iou_05"] for r in group)
        fp = sum(r["fp_iou_05"] for r in group)
        fn = sum(r["fn_iou_05"] for r in group)
        main = sum(r["main_view_frames"] for r in group)
        by_game.append(
            {
                "game": game,
                "sequences": len(group),
                "frames": sum(r["frames"] for r in group),
                "detection_precision_iou_05": tp / (tp + fp) if tp + fp else None,
                "detection_recall_iou_05": tp / (tp + fn) if tp + fn else None,
                "accepted_homography_percent_of_main": 100
                * sum(r["accepted_main_frames"] for r in group)
                / main
                if main
                else None,
                "tracking": {
                    "HOTA": float(np.mean(h["HOTA"]) * 100),
                    "MOTA": float(c["MOTA"] * 100),
                    "IDF1": float(identity["IDF1"] * 100),
                    "ID_switches": int(c["IDSW"]),
                },
            }
        )
    report = {
        "partition": partition,
        "cohort": "all GT-backed sequences in fixed game split; every GT frame scored",
        "sequences": len(records),
        "games": len({r["game"] for r in records}),
        "frames": total_frames,
        "ground_truth_player_boxes": total_tp + total_fn,
        "player_detections": total_pred,
        "detection_precision_iou_05": total_tp / (total_tp + total_fp)
        if total_tp + total_fp
        else None,
        "detection_recall_iou_05": total_tp / (total_tp + total_fn)
        if total_tp + total_fn
        else None,
        "true_positives": total_tp,
        "unmatched_detections": total_fp,
        "false_negatives": total_fn,
        "average_player_detections_per_source_frame": total_pred / total_frames,
        "main_view_percent": 100 * main_frames / total_frames,
        "accepted_homography_percent_of_main": 100 * accepted_frames / main_frames
        if main_frames
        else None,
        "median_internal_fit_residual_ft": float(np.median(residuals)) if residuals else None,
        "internal_residual_warning": "Not independently labeled court-coordinate accuracy; propagation residuals reuse previously inferred geometry.",
        "accepted_with_inverse_horizon_inside_court": sum(
            r["accepted_with_inverse_horizon_inside_court"] for r in records
        ),
        "tracking": tracking,
        "per_sequence": records,
        "per_game": by_game,
        "development_subset": sorted(names) if names else None,
        "trackeval_source": str(trackeval_path),
        "prediction_scope": "tracks.parquet player rows, including explicitly interpolated short gaps; frame indexes converted 0-based to MOT 1-based",
        "unmatched_warning": "GT-unmatched predictions proxy referee/off-court false positives; also include duplicates and localization errors.",
    }
    (out / "metrics.json").write_text(
        json.dumps(report, indent=2, default=serial, allow_nan=False) + "\n"
    )
    (out / "trackeval_raw.json").write_text(json.dumps(raw, indent=2, default=serial) + "\n")
    (out / "trackeval_messages.json").write_text(
        json.dumps(messages, indent=2, default=serial) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "per_sequence"}, indent=2, default=serial
        )
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=pathlib.Path, required=True)
    p.add_argument("--runs", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--partition", choices=["DEV", "EVAL"], required=True)
    p.add_argument("--trackeval", type=pathlib.Path, required=True)
    p.add_argument(
        "--sequence", action="append", help="DEV-only diagnostic subset; never filter EVAL"
    )
    a = p.parse_args()
    evaluate(a.data, a.runs, a.out, a.partition, a.trackeval, a.sequence)


if __name__ == "__main__":
    main()
