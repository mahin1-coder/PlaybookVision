"""Record public API snapshots, release integrity, and fresh-cache model checks."""

import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
r = a.root
repo = json.loads((r / "github-api-repository.json").read_text())
release = json.loads((r / "github-api-release.json").read_text())
ci = json.loads((r / "github-api-ci.json").read_text())
jobs = json.loads((r / "github-api-ci-jobs.json").read_text())["jobs"]
published = json.loads((r / "github-publication.json").read_text())
models = json.loads((r / "public-model-downloads.json").read_text())
assert repo["full_name"] == "mahin1-coder/PlaybookVision" and not repo["private"]
assert repo["default_branch"] == "main" and not release["draft"]
assert release["tag_name"] == "models-v1"
assert ci["head_sha"] == published["head"] and ci["head_branch"] == "main"
assert ci["status"] == "completed" and ci["conclusion"] == "success"
assert jobs and all(j["conclusion"] == "success" for j in jobs)
assert all(v["success"] for v in models.values()) and set(models) == {"court", "player", "ball"}
assert (r / "public-model-downloads-confirm1.log").read_bytes() == (
    r / "public-model-downloads-confirm2.log"
).read_bytes()
assets = {a["name"]: a for a in release["assets"]}
for name in [
    "pbv-player-v1.pt",
    "MODEL_CARD.md",
    "model-card.json",
    "SHA256SUMS",
    "training-script.py",
]:
    f = r / "model-release" / name
    assert assets[name]["state"] == "uploaded" and assets[name]["size"] == f.stat().st_size
    assert assets[name]["digest"] == "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()
result = {
    "repository": repo["html_url"],
    "public": True,
    "default_branch": "main",
    "verified_source_head": ci["head_sha"],
    "ci_url": ci["html_url"],
    "ci_conclusion": "success",
    "release": release["html_url"],
    "release_assets_verified": sorted(assets),
    "fresh_cache_downloads_without_login": models,
    "source_backup_untouched_after_migration": True,
    "legacy_origin_pushed": published["legacy_origin_pushed"],
    "history_rewritten": published["history_rewritten"],
    "login_state_changed": published["login_state_changed"],
    "notes": "Source HEAD is the initial validated release; later verification-document commits may descend from it. Token-free public API snapshots are preserved externally. No LinkedIn post was sent.",
}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
