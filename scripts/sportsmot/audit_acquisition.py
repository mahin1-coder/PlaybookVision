"""Wait for basketball acquisition, hash twice, and generate reproducible input/split reports."""

import argparse
import hashlib
import json
import pathlib
import shutil
import time

p = argparse.ArgumentParser()
p.add_argument("--root", type=pathlib.Path, required=True)
p.add_argument("--wait", action="store_true")
args = p.parse_args()
root = args.root
report = root.parent / "runs/real-01"
source = root / "source-discovery"
meta = json.loads((root / "basketball-metadata.json").read_text())
expected_frames = sum(int(r["seqinfo"]["seqlength"]) for r in meta)


def records():
    result = {}
    for line in (root / "download-manifest.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
            result[r["relative_path"]] = r
        except json.JSONDecodeError:
            pass  # Atomic manifest line may still be in flight while waiting.
    return result


while True:
    if shutil.disk_usage("/Users/m.mahin").free < 8_000_000_000:
        raise SystemExit("Mac below 8 GB floor; audit stopped")
    rows = records()
    frames = sum(r["kind"] == "frame" for r in rows.values())
    mp4s = (
        json.loads((root / "mp4-manifest.json").read_text())
        if (root / "mp4-manifest.json").exists()
        else []
    )
    if frames == expected_frames and len(mp4s) == len(meta):
        break
    if not args.wait:
        raise SystemExit(
            f"Incomplete: {frames}/{expected_frames} frames, {len(mp4s)}/{len(meta)} MP4s"
        )
    (root / "audit-wait.json").write_text(
        json.dumps(
            {
                "frames": frames,
                "expected_frames": expected_frames,
                "mp4s": len(mp4s),
                "expected_mp4s": len(meta),
            }
        )
        + "\n"
    )
    time.sleep(30)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


items = {r["relative_path"]: r for r in rows.values()}
for r in mp4s:
    items[str(pathlib.Path(r["path"]).relative_to(root))] = {**r, "kind": "mp4"}
results = []
for run in [1, 2]:
    total = 0
    errors = []
    lines = []
    for i, (rel, r) in enumerate(sorted(items.items()), 1):
        path = root / rel
        if path.stat().st_size != r["bytes"] or sha(path) != r["sha256"]:
            errors.append(rel)
        total += path.stat().st_size
        lines.append(r["sha256"] + "  " + rel + "\n")
        if i % 2000 == 0:
            print("hash pass", run, "verified", i, "of", len(items), flush=True)
    manifest = "".join(lines)
    (root / f"SHA256SUMS.confirm-{run}").write_text(manifest)
    result = {
        "verified_files": len(items),
        "basketball_frames": expected_frames,
        "sequences": len(meta),
        "mp4s": len(mp4s),
        "gt_sequences": sum(not r["gt_missing"] for r in meta),
        "total_bytes": total,
        "raw_frames_bytes": sum(r["bytes"] for r in rows.values() if r["kind"] == "frame"),
        "gt_and_seqinfo_bytes": sum(r["bytes"] for r in rows.values() if r["kind"] != "frame"),
        "mp4_bytes": sum(r["bytes"] for r in mp4s),
        "sha256_manifest": hashlib.sha256(manifest.encode()).hexdigest(),
        "hash_mismatches": errors,
    }
    (root / f"acquisition-audit-confirm-{run}.json").write_text(json.dumps(result, indent=2) + "\n")
    results.append(result)
    if errors:
        raise SystemExit("Hash verification failed")
assert results[0] == results[1]
shutil.copyfile(root / "SHA256SUMS.confirm-2", root / "SHA256SUMS")
r = results[-1]
(root / "acquisition-audit.json").write_text(json.dumps(r, indent=2) + "\n")
split = json.loads((root / "game-split.json").read_text())
audit = json.loads((root / "source-audit.json").read_text())
parts = {s["name"]: s for s in split["sequences"]}
md = [
    "# Input provenance",
    "",
    "Status: basketball acquisition and two independent SHA-256 verification passes complete. This report makes no pipeline-performance claim.",
    "",
    "Authoritative metadata: https://github.com/MCG-NJU/SportsMOT . The official public tree lacks the requested splits_txt/basketball.txt; README examples describe a generic train split. Used the user-authorized visual sport-classification fallback.",
    "",
    "Mirror: https://huggingface.co/datasets/Lekim89/sportsmot , pinned revision 2993b47d4369fa70ea70afc8bc63b5964e556a81. Hellfire98/sportsmot supplied metadata and some classification previews but many CDN image objects returned 404. Full sequence provenance is in download-manifest.jsonl.",
    "",
    f"Basketball: {r['sequences']} sequences / {r['basketball_frames']} frames; {r['gt_sequences']} GT-backed sequences. Official test GT is unavailable for the other sequences. Total dataset plus generated MP4 bytes: {r['total_bytes']}. Original frames retained.",
    "",
    f"SHA-256 manifest: `{root / 'SHA256SUMS'}`. Manifest SHA-256: `{r['sha256_manifest']}`. Both verification passes matched; hash mismatches: {len(r['hash_mismatches'])}.",
    "",
    f"Visual sport records: `{source / 'classification.csv'}`. All {audit['classified_sequences']} first-frame previews inspected in contact sheets; {audit['full_resolution_spot_checks']} seeded full-resolution checks, {audit['spot_check_mismatches']} disagreements. These checks assess sport categorization only.",
    "",
    "License: SportsMOT, Creative Commons Attribution-NonCommercial 4.0 International (https://creativecommons.org/licenses/by-nc/4.0/). Official repository terms additionally prohibit distributing the dataset without prior written permission. Keep original frames and annotations out of the public code repository.",
    "",
    "Citation: Yutao Cui, Chenkai Zeng, Xiaoyu Zhao, Yichun Yang, Gangshan Wu, and Limin Wang. “SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes.” ICCV 2023. https://arxiv.org/abs/2304.05170 .",
    "",
    "MP4 conversion: imageio-ffmpeg 0.8.2, libx264, CRF 18, yuv420p; frame rate from seqinfo.ini. Frame counts and opening decode verified by converter. MP4 SHA-256 values are included in the verified manifest.",
    "",
    "| Sequence | Split | GT | Frames | FPS | Resolution | Duration (s) | MP4 SHA-256 |",
    "|---|---|---|---:|---:|---|---:|---|",
]
for v in sorted(mp4s, key=lambda x: x["name"]):
    s = parts[v["name"]]
    md.append(
        f"| {v['name']} | {s['partition']} | {'available' if s['gt_expected'] else 'unavailable'} | {v['frames']} | {v['fps']:g} | {v['width']}x{v['height']} | {v['duration_seconds']:.2f} | {v['sha256']} |"
    )
report.mkdir(parents=True, exist_ok=True)
(report / "INPUT.md").write_text("\n".join(md) + "\n")
lines = [
    "# Game-level split",
    "",
    f"Seed: {split['seed']}. {split['method']}.",
    "",
    f"DEV: {audit['partition_games']['DEV']} games / {audit['partition_sequences']['DEV']} clips. EVAL: {audit['partition_games']['EVAL']} games / {audit['partition_sequences']['EVAL']} clips. Game overlap: {audit['game_overlap']}. GT-backed clips: DEV {audit['gt_backed_partition_sequences']['DEV']}, EVAL {audit['gt_backed_partition_sequences']['EVAL']}.",
    "",
    "Tune only on DEV. Report GT-backed EVAL separately from unscored official-test sequences. Viewing first frames for sport categorization is not court-performance tuning.",
    "",
    "| Video ID (game group) | Partition | Clips | GT availability |",
    "|---|---|---:|---|",
]
for game in sorted({s["game"] for s in parts.values()}):
    group = [s for s in parts.values() if s["game"] == game]
    lines.append(
        f"| {game} | {group[0]['partition']} | {len(group)} | {'available' if group[0]['gt_expected'] else 'unavailable'} |"
    )
(report / "SPLIT.md").write_text("\n".join(lines) + "\n")
print("ACQUISITION VERIFIED", json.dumps(r), flush=True)
