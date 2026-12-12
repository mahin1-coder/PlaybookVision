"""Add predictions to copies of the already labeled, fixed blind crop sheets."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--visual", type=Path, required=True)
p.add_argument("--score", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
checks = json.loads(a.score.read_text())["team_checks"]
for page in range(2):
    original = cv2.imread(str(a.visual / f"team_crops_{page + 1}.jpg"))
    sheet = np.full((5 * 300, 5 * 180, 3), 24, np.uint8)
    for slot, row in enumerate(checks[page * 25 : (page + 1) * 25]):
        x, y = slot % 5 * 180, slot // 5 * 300
        sy = slot // 5 * 250
        sheet[y : y + 250, x : x + 180] = original[sy : sy + 250, x : x + 180]
        state = "UNRATED" if row["correct"] is None else ("CORRECT" if row["correct"] else "WRONG")
        color = (
            (150, 150, 150)
            if row["correct"] is None
            else ((90, 210, 90) if row["correct"] else (80, 80, 240))
        )
        pred = row["prediction"] if row["prediction"] is not None else "unmatched"
        expected = row["expected_anonymous_team"] or "unratable"
        cv2.putText(
            sheet,
            f"Pred: {pred}",
            (x + 4, y + 268),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            f"{expected} | {state}",
            (x + 4, y + 289),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            color,
            1,
            cv2.LINE_AA,
        )
    assert cv2.imwrite(str(a.out / f"team_audit_{page + 1}.png"), sheet)
print(a.out)
