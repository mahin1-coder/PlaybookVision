"""Fixed preview heuristic + contact sheets; sport decisions require visual review."""

import json
import math
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot/source-discovery")
rows = json.loads((ROOT / "previews-complete.json").read_text())
output = []
for i, r in enumerate(rows):
    image = cv2.imread(r.get("preview_path", ""))
    if image is None:
        output.append({**r, "index": i, "image_valid": False})
        continue
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    floor = cv2.inRange(hsv, np.array([5, 22, 65]), np.array([38, 220, 255]))
    white = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([179, 75, 255]))
    edges = cv2.Canny(white, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=80, maxLineGap=15)
    output.append(
        {
            **r,
            "index": i,
            "image_valid": True,
            "floor_ratio": float(np.mean(floor > 0)),
            "white_line_ratio": float(np.mean(edges > 0)),
            "line_count": 0 if lines is None else len(lines),
            "heuristic_indoor_court": bool(np.mean(floor > 0) >= 0.13 and lines is not None),
        }
    )
(ROOT / "preview-features.json").write_text(json.dumps(output, indent=2) + "\n")
for start in range(0, len(rows), 20):
    sheet = np.full((5 * 220, 4 * 320, 3), 25, np.uint8)
    for n, r in enumerate(output[start : start + 20]):
        x = n % 4 * 320
        y = n // 4 * 220
        im = cv2.imread(r.get("preview_path", ""))
        if im is not None:
            sheet[y : y + 180, x : x + 320] = cv2.resize(im, (320, 180))
        label = f"{r['index']:03d} {r['name'][2:]}"
        cv2.putText(
            sheet,
            label,
            (x + 5, y + 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if im is not None:
            label = f"floor={r['floor_ratio']:.2f} lines={r['line_count']} {r['mirror_split']}"
            cv2.putText(
                sheet,
                label,
                (x + 5, y + 212),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (170, 210, 255),
                1,
                cv2.LINE_AA,
            )
    cv2.imwrite(
        str(ROOT / f"classification_{start // 20:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
print("sheets", math.ceil(len(rows) / 20), "valid", sum(r["image_valid"] for r in output))
