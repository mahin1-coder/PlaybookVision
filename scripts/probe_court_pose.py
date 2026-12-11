"""Probe a documented 33-landmark model on four fixed DEV clips only."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from playbookvision.court import court_line_mask

p = argparse.ArgumentParser()
p.add_argument("--model", type=Path, required=True)
p.add_argument("--schema", type=Path, required=True)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--device", default="cpu")
a = p.parse_args()
a.out.mkdir(exist_ok=True, parents=True)
spec = importlib.util.spec_from_file_location("court_schema", a.schema)
module = importlib.util.module_from_spec(spec)
sys.modules["court_schema"] = module
spec.loader.exec_module(module)
cfg = module.CourtConfiguration(module.League.NBA)
world = np.array(cfg.vertices, np.float32)
world[:, 0] *= 94 / cfg.court_length
world[:, 1] *= 50 / cfg.court_width
model = YOLO(a.model)
print("Schema", model.model.yaml.get("kpt_shape"), flush=True)
records = []
images = []
for name in [
    "v_2j7kLB-vEEk_c001",
    "v_4LXTUim5anY_c002",
    "v_4r8QL_wglzQ_c001",
    "v_BgwzTUxJaeU_c008",
]:
    cap = cv2.VideoCapture(str(a.data / "mp4" / f"{name}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for f in [0, n // 3, 2 * n // 3]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if not ok:
            raise RuntimeError((name, f))
        result = model.predict(im, device=a.device, imgsz=640, conf=0.25, verbose=False)[0]
        overlay = im.copy()
        record = {"sequence": name, "frame": int(f), "homography": None, "visible": 0, "inliers": 0}
        if result.keypoints is not None and len(result.keypoints):
            xy = result.keypoints.xy[0].cpu().numpy()
            confidence = result.keypoints.conf[0].cpu().numpy()
            assert len(xy) == len(world) == 33
            keep = (confidence >= 0.5) & (xy[:, 0] > 0) & (xy[:, 1] > 0)
            keep[[6, 26]] = False
            src = xy[keep]
            dst = world[keep]
            record["visible"] = int(keep.sum())
            for k in np.flatnonzero(keep):
                cv2.circle(overlay, tuple(np.int32(xy[k])), 4, (0, 80, 255), -1)
                cv2.putText(
                    overlay,
                    str(k),
                    tuple(np.int32(xy[k] + [5, -5])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 0, 255),
                    1,
                )
            if len(src) >= 4:
                inverse, inlier = cv2.findHomography(dst, src, cv2.RANSAC, 8, maxIters=2000)
                record["inliers"] = int(inlier.sum()) if inlier is not None else 0
                if inverse is not None:
                    h = np.linalg.inv(inverse)
                    h /= h[2, 2]
                    record["homography"] = h.tolist()
                    record["keypoints"] = src.tolist()
                    record["world"] = dst.tolist()
                    record["inlier_mask"] = inlier.ravel().tolist()
                    warp = cv2.warpPerspective(
                        court_line_mask(94, 50),
                        inverse @ np.diag([1 / 8, 1 / 8, 1]),
                        (im.shape[1], im.shape[0]),
                    )
                    mask = warp > 0
                    overlay[mask] = (0.25 * overlay[mask] + 0.75 * np.array([60, 255, 60])).astype(
                        np.uint8
                    )
        cv2.rectangle(overlay, (0, 0), (im.shape[1], 40), (20, 20, 20), -1)
        cv2.putText(
            overlay,
            f"DEV {name} frame {f} | {record['visible']} model landmarks / {record['inliers']} inliers",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
        )
        path = a.out / f"{name}_{f:06d}.jpg"
        cv2.imwrite(str(path), overlay)
        record["overlay"] = str(path)
        records.append(record)
        images.append(cv2.resize(overlay, (640, 360)))
        print(name, f, record["visible"], record["inliers"], flush=True)
    cap.release()
cv2.imwrite(
    str(a.out / "contact.jpg"),
    np.concatenate(
        [np.concatenate(images[i : i + 3], axis=1) for i in range(0, len(images), 3)], axis=0
    ),
)
(a.out / "probe.json").write_text(
    json.dumps(
        {
            "partition": "DEV",
            "weights_sha256": hashlib.sha256(a.model.read_bytes()).hexdigest(),
            "schema_source": "roboflow/sports@415751384e34f1cb7089a00909e0d7932fe73a75",
            "records": records,
        },
        indent=2,
    )
    + "\n"
)
