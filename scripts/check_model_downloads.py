"""Check that all default models can be acquired without manually placing weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from playbookvision.calibration_auto import weights_path
from playbookvision.common import Context
from playbookvision.config import load_config

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--cache", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--court-only", action="store_true")
a = p.parse_args()
os.environ["PBV_MODEL_DIR"] = str(a.cache)
ctx = Context(Path("unused.mp4"), a.out.parent, load_config(), 25.0, 1, 1280, 720)
report = {}
checks = [("court", lambda: weights_path(ctx))]
if not a.court_only:
    from playbookvision.models import player_model_path

    checks.extend(
        [
            ("player", lambda: Path(player_model_path(ctx, ctx.config["detect"]["model"]))),
            ("ball", lambda: Path(player_model_path(ctx, ctx.config["detect"]["ball_model"]))),
        ]
    )
for name, fn in checks:
    try:
        path = fn()
        report[name] = {
            "success": True,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    except (OSError, RuntimeError) as exc:
        report[name] = {"success": False, "error_type": type(exc).__name__, "error": str(exc)}
a.out.parent.mkdir(exist_ok=True, parents=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
raise SystemExit(0 if all(r["success"] for r in report.values()) else 1)
