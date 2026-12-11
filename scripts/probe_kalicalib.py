"""DEV-only feasibility probe for the published, train-only KaliCalib model.

Does not make model predictions into labels or report internal residuals as accuracy.
The original network and CeCILL license must be present at --source.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def grid():
    y = 1500.0
    points = []
    for j in range(7):
        points.extend([[i * 2800 / 12, y] for i in range(13)])
        y -= 175 + 30 * j
    return np.array(points, np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location(
        "kalicalib_resnet", args.source / "kalicalib/model_resnet.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.makeModel()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    print("Weight structure", type(state), list(state)[:5], flush=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    if "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(args.device).eval()
    torch.set_num_threads(4)
    records = []
    images = []
    args.out.mkdir(parents=True, exist_ok=True)
    # One fixed clip from each GT-backed DEV game, selected before any EVAL model inspection.
    for name in [
        "v_2j7kLB-vEEk_c001",
        "v_4LXTUim5anY_c002",
        "v_4r8QL_wglzQ_c001",
        "v_BgwzTUxJaeU_c008",
    ]:
        path = args.data / "mp4" / f"{name}.mp4"
        if not path.exists():
            records.append({"sequence": name, "error": "missing input"})
            continue
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in np.unique(np.array([0, n // 3, 2 * n // 3])):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            if not ok:
                raise RuntimeError((name, int(f)))
            small = (
                cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (960, 540)).astype(np.float32) / 255
            )
            x = torch.from_numpy(
                ((small - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
                .transpose(2, 0, 1)
                .astype(np.float32)
            )[None].to(args.device)
            start = time.monotonic()
            with torch.inference_mode():
                out = model(x)[0].cpu().numpy()
            ids = out.argmax(axis=0)
            source = []
            target = []
            confidence = []
            for k, pt in enumerate(grid()):
                yy, xx = np.where(ids == k)
                if len(xx) >= 3:
                    source.append(pt)
                    target.append([xx.mean() * 4, yy.mean() * 4])
                    confidence.append(float(out[k, yy, xx].mean()))
            h, inliers = (
                (None, None)
                if len(source) < 4
                else cv2.findHomography(
                    np.float32(source), np.float32(target), cv2.RANSAC, 10, maxIters=2000
                )
            )
            record = {
                "sequence": name,
                "frame": int(f),
                "keypoints": len(source),
                "inliers": int(inliers.sum()) if inliers is not None else 0,
                "seconds": time.monotonic() - start,
                "field_to_image_960": h.tolist() if h is not None else None,
                "confidence": confidence,
            }
            overlay = cv2.resize(im, (960, 540))
            for pt in target:
                cv2.circle(overlay, tuple(np.int32(pt)), 3, (0, 80, 255), -1)
            if h is not None:
                from playbookvision.court import court_line_mask

                mask = court_line_mask(94, 50)
                transform = h @ np.diag([2800 / 94 / 8, 1500 / 50 / 8, 1])
                warp = cv2.warpPerspective(mask, transform, (960, 540))
                m = warp > 0
                overlay[m] = (0.25 * overlay[m] + 0.75 * np.array([60, 255, 60])).astype(np.uint8)
            cv2.rectangle(overlay, (0, 0), (960, 35), (20, 20, 20), -1)
            cv2.putText(
                overlay,
                f"DEV {name} frame {f} | {record['keypoints']} model landmarks / {record['inliers']} inliers",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            dest = args.out / f"{name}_{f:06d}.jpg"
            cv2.imwrite(str(dest), overlay)
            record["overlay"] = str(dest)
            records.append(record)
            images.append(cv2.resize(overlay, (640, 360)))
            print(name, f, record["keypoints"], record["inliers"], flush=True)
        cap.release()
    if images:
        cv2.imwrite(
            str(args.out / "contact.jpg"),
            np.concatenate(
                [np.concatenate(images[i : i + 3], axis=1) for i in range(0, len(images), 3)],
                axis=0,
            ),
        )
    report = {
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "source_commit": "3b3f52b59e8e38e155ba7e9c681281d44748c173",
        "partition": "DEV",
        "records": records,
    }
    (args.out / "probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
