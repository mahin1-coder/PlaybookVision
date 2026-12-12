"""Persist every visual sport decision in DECISIONS.md, without footage or GT boxes."""

import argparse
import collections
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--decisions", type=Path, required=True)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
source = a.data / "source-discovery"
rows = json.loads((source / "classification.json").read_text())
spots = json.loads((source / "spot-check-10.json").read_text())
assert len(rows) == 240 and len(spots) == 10 and all(r["classification_confirmed"] for r in spots)
lines = [
    "## Complete sport-categorization decisions",
    "",
    "Pinned metadata and first frames were obtained from the permitted public mirrors after the official public GitHub tree and README supplied no basketball sequence list. A fixed court-color / white-line heuristic proposed indoor-court candidates. Direct first-frame visual review decided the sport: every tile in all contact sheets was inspected; seeded full-resolution checks covered all three categories. The heuristic alone cannot distinguish basketball from volleyball. No player GT or EVAL performance was used to select a sport.",
    "",
    "Basketball: court key/arcs/center geometry, basketball formations, hoop/backboard where visible. Volleyball: net, volleyball markings/formations and broadcast context. Football: grass pitch, markings and football formations. Each row below is an explicit visual decision. Only basketball receives full sequences; other sports retain categorization previews only.",
    "",
    "| Index | Sequence | Mirror split | Visual sport | Full sequence acquired |",
    "|---:|---|---|---|---|",
]
for r in sorted(rows, key=lambda r: r["index"]):
    lines.append(
        f"| {r['index']} | `{r['name']}` | {r['mirror_split']} | {r['sport']} | {'yes' if r['sport'] == 'basketball' else 'no'} |"
    )
text = "\n".join(lines) + "\n"
begin = "<!-- SPORT_DECISIONS_START -->"
end = "<!-- SPORT_DECISIONS_END -->"
prior = a.decisions.read_text()
section = begin + "\n" + text + end
if begin in prior:
    prior = prior[: prior.index(begin)] + section + prior[prior.index(end) + len(end) :]
else:
    prior += "\n" + section + "\n"
a.decisions.write_text(prior)
report = {
    "decisions": len(rows),
    "sport_counts": dict(collections.Counter(r["sport"] for r in rows)),
    "full_resolution_checks": len(spots),
    "disagreements": sum(not r["classification_confirmed"] for r in spots),
    "decision_table_sha256": hashlib.sha256(text.encode()).hexdigest(),
}
a.report.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
