"""Make a deterministic review sheet without changing any source images."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--images", type=Path, required=True)
p.add_argument("--pattern", default="court_overlay_*.png")
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
paths = sorted(a.images.glob(a.pattern))
if not paths:
    raise SystemExit("No matching images")
width, height = 440, 248
sheet = np.full((math.ceil(len(paths) / 4) * height, 4 * width, 3), 24, np.uint8)
for i, path in enumerate(paths):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(path)
    sheet[(i // 4) * height : (i // 4 + 1) * height, (i % 4) * width : (i % 4 + 1) * width] = (
        cv2.resize(image, (width, height))
    )
a.out.parent.mkdir(parents=True, exist_ok=True)
assert cv2.imwrite(str(a.out), sheet)
a.out.with_suffix(".json").write_text(
    json.dumps({"images": [str(p) for p in paths], "sheet": str(a.out)}, indent=2) + "\n"
)
print(a.out)
