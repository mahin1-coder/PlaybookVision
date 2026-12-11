"""DEV-only runtime selection; no detector threshold tuning."""

import json
import pathlib
import time

import cv2
import torch
from ultralytics import YOLO

out = pathlib.Path("/Volumes/Untitled/playbookvision-data/runs/real-01")
cap = cv2.VideoCapture("/Volumes/Untitled/playbookvision-data/sportsmot/mp4/v_2j7kLB-vEEk_c001.mp4")
ok, frame = cap.read()
cap.release()
assert ok
result = []
for device in ["cpu", "mps"]:
    model = YOLO("/Volumes/Untitled/playbookvision-data/models/yolo11n.pt")
    model.predict(frame, imgsz=1280, classes=[0, 32], conf=0.12, device=device, verbose=False)
    for repeat in range(2):
        started = time.monotonic()
        counts = []
        for _ in range(4):
            pred = model.predict(
                frame, imgsz=1280, classes=[0, 32], conf=0.12, device=device, verbose=False
            )[0]
            counts.append(len(pred.boxes))
        if device == "mps":
            torch.mps.synchronize()
        result.append(
            {
                "device": device,
                "repeat": repeat,
                "seconds_per_frame": (time.monotonic() - started) / 4,
                "raw_detection_counts": counts,
            }
        )
(out / "inference-benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
