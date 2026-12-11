import collections
import json
import pathlib

ROOT = pathlib.Path("/Volumes/Untitled/playbookvision-data/sportsmot")
SRC = ROOT / "source-discovery"
rows = json.loads((SRC / "classification.json").read_text())
split = json.loads((ROOT / "game-split.json").read_text())
spots = json.loads((SRC / "spot-check-10.json").read_text())
meta = json.loads((ROOT / "basketball-metadata.json").read_text())
groups = {}
for r in split["sequences"]:
    groups.setdefault(r["game"], set()).add(r["partition"])
assert all(len(s) == 1 for s in groups.values())
assert all(x.get("classification_confirmed") for x in spots)
report = {
    "classified_sequences": len(rows),
    "sport_counts": dict(collections.Counter(r["sport"] for r in rows)),
    "basketball_games": len(groups),
    "partition_games": dict(collections.Counter(next(iter(s)) for s in groups.values())),
    "partition_sequences": dict(collections.Counter(r["partition"] for r in split["sequences"])),
    "gt_backed_partition_sequences": dict(
        collections.Counter(r["partition"] for r in split["sequences"] if r["gt_expected"])
    ),
    "basketball_frames": sum(int(r["seqinfo"]["seqlength"]) for r in meta),
    "available_gt_sequences": sum(not r["gt_missing"] for r in meta),
    "missing_gt_sequences": sum(r["gt_missing"] for r in meta),
    "full_resolution_spot_checks": len(spots),
    "spot_check_mismatches": sum(not r["classification_confirmed"] for r in spots),
    "game_overlap": sum(len(s) > 1 for s in groups.values()),
}
print(json.dumps(report, indent=2))
(ROOT / "source-audit.json").write_text(json.dumps(report, indent=2) + "\n")
