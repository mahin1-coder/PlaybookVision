"""Persist explicit visual review decisions; never infer a sport from GT or EVAL metrics."""

import collections
import csv
import json
import pathlib
import random

ROOT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot")
SRC = ROOT / "source-discovery"
rows = json.loads((SRC / "preview-features.json").read_text())


def expand(ranges):
    return {i for lo, hi in ranges for i in range(lo, hi + 1)}


basketball = expand(
    [
        (0, 3),
        (14, 24),
        (45, 50),
        (59, 64),
        (70, 72),
        (90, 92),
        (122, 122),
        (150, 176),
        (195, 205),
        (212, 219),
    ]
)
volleyball = expand(
    [
        (4, 7),
        (25, 34),
        (40, 40),
        (51, 56),
        (58, 58),
        (65, 69),
        (81, 83),
        (138, 149),
        (177, 194),
        (208, 211),
        (220, 235),
    ]
)
assert not basketball & volleyball and len(rows) == 240
reasons = {
    "basketball": "Basketball court geometry (key, arcs or center circle), basketball uniforms and play; hoop/backboard where visible.",
    "volleyball": "Rectangular volleyball court, service/receiving or blocking formations, and net where visible; volleyball broadcast identifiers where present.",
    "football": "Visible grass football pitch, field markings and football formations.",
}
for r in rows:
    i = r["index"]
    r["sport"] = (
        "basketball" if i in basketball else "volleyball" if i in volleyball else "football"
    )
    r["game"] = r["name"].rsplit("_c", 1)[0]
    r["classification_basis"] = reasons[r["sport"]]
    r["reviewed_sheet"] = str(SRC / f"classification_{i // 20:02d}.jpg")
    r["review"] = (
        "Agent visually inspected every tile; fixed color/line heuristic is a proposal only, not a sport label."
    )
(SRC / "classification.json").write_text(json.dumps(rows, indent=2) + "\n")
with (SRC / "classification.csv").open("w") as f:
    keys = [
        "index",
        "mirror_split",
        "name",
        "game",
        "sport",
        "floor_ratio",
        "white_line_ratio",
        "line_count",
        "heuristic_indoor_court",
        "preview_path",
        "sha256",
        "classification_basis",
        "reviewed_sheet",
    ]
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
selected = [r for r in rows if r["sport"] == "basketball"]
(ROOT / "basketball.txt").write_text("".join(r["name"] + "\n" for r in selected))
games = sorted({r["game"] for r in selected})
rng = random.Random(42)
rng.shuffle(games)
dev = set(games[: round(0.6 * len(games))])
split = [
    {
        "name": r["name"],
        "game": r["game"],
        "mirror_split": r["mirror_split"],
        "partition": "DEV" if r["game"] in dev else "EVAL",
        "gt_expected": r["mirror_split"] != "test",
    }
    for r in selected
]
(ROOT / "game-split.json").write_text(
    json.dumps(
        {
            "seed": 42,
            "method": "sorted unique video IDs shuffled with Python random.Random(42); first round(0.6*n) games DEV; remaining EVAL",
            "sequences": split,
        },
        indent=2,
    )
    + "\n"
)
spot = []
rng = random.Random(20261211)
for sport, n in [("basketball", 4), ("volleyball", 3), ("football", 3)]:
    spot += rng.sample([r for r in rows if r["sport"] == sport], n)
(SRC / "spot-check-10.json").write_text(json.dumps(spot, indent=2) + "\n")
print("sports", dict(collections.Counter(r["sport"] for r in rows)))
print("basketball games", len(games), "DEV", len(dev), "EVAL", len(games) - len(dev))
print("sequences", dict(collections.Counter((r["partition"], r["gt_expected"]) for r in split)))
print("spot_checks", [(r["index"], r["sport"], r["name"]) for r in spot])
