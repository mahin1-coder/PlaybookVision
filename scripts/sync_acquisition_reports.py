"""Copy small, verified acquisition reports into the source repository."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("runs/real-01"))
a = p.parse_args()
audit = json.loads((a.data / "acquisition-audit.json").read_text())
manifest = (a.data / "SHA256SUMS").read_bytes()
assert not audit["hash_mismatches"]
assert hashlib.sha256(manifest).hexdigest() == audit["sha256_manifest"]
assert (a.data / "SHA256SUMS.confirm-1").read_bytes() == (
    a.data / "SHA256SUMS.confirm-2"
).read_bytes()
source = a.data.parent / "runs/real-01"
a.out.mkdir(parents=True, exist_ok=True)
for name in ["INPUT.md", "SPLIT.md"]:
    shutil.copyfile(source / name, a.out / name)
text = f"""# SportsMOT source checks — acquisition complete

The earlier login/source blocker is resolved. The official public repository was inspected first. It lacks the requested basketball list, so the explicitly authorized visual fallback was used. Hellfire98 supplied metadata and some previews but missing CDN objects returned HTTP 404; the previously authorized Lekim89 public mirror supplied the full basketball data without a login.

The source audit and all per-sequence sport decisions are preserved in `{a.data / "source-discovery"}` and DECISIONS.md. Only basketball sequences were fully downloaded; other sports have classification previews only. No YouTube source was used.

Two complete hash passes agree: {audit["verified_files"]} verified files, {audit["sequences"]} basketball sequences, {audit["basketball_frames"]} original frames, {audit["mp4s"]} MP4 conversions, {audit["gt_sequences"]} clips with public player GT, {audit["total_bytes"]} bytes. No hash mismatches. Manifest SHA-256: `{audit["sha256_manifest"]}`.

See INPUT.md for source revision, license, citation, dimensions, frame rate, duration and per-video SHA-256; SPLIT.md for the fixed game split. Dataset content, annotations and videos are excluded from Git. Earlier failures are retained in Git history and the external source-discovery logs.
"""
(a.out / "SOURCE_CHECKS.md").write_text(text)
print(
    json.dumps(
        {
            name: hashlib.sha256((a.out / name).read_bytes()).hexdigest()
            for name in ["INPUT.md", "SPLIT.md", "SOURCE_CHECKS.md"]
        },
        sort_keys=True,
    )
)
