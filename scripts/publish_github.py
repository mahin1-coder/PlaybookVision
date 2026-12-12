"""Publish the validated, clean codex branch to the new repository, never the legacy origin.

Uses the already signed-in owner account via a temporary environment variable.
No token is printed, saved, embedded in a Git URL, or used to change login state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", default="mahin1-coder")
    p.add_argument("--name", default="PlaybookVision")
    p.add_argument("--test-log", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--publish", action="store_true", help="Perform the explicitly requested GitHub publication"
    )
    a = p.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    assert branch == "codex/playbookvision"
    assert not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(), (
        "Commit finished work before publishing"
    )
    subprocess.run(["git", "fsck", "--full"], check=True, capture_output=True)
    tests = a.test_log.read_text()
    assert re.search(r"\d+ passed", tests) and "FAILED " not in tests
    gate = json.loads(a.gate.read_text())
    assert gate["numeric_gate_passed"]
    audit = json.loads(a.audit.read_text())
    assert audit["head"] == head and not audit["findings"]
    for name, digest in audit["source_files_sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, (
            f"Changed after audit: {name}"
        )
    expected = [
        "pbv-player-v1.pt",
        "MODEL_CARD.md",
        "model-card.json",
        "SHA256SUMS",
        "training-script.py",
    ]
    assert all((a.assets / f).is_file() for f in expected)
    card = json.loads((a.assets / "model-card.json").read_text())
    assert (
        hashlib.sha256((a.assets / "pbv-player-v1.pt").read_bytes()).hexdigest() == card["sha256"]
    )
    env = os.environ.copy()
    env["GH_HOST"] = "github.com"
    env["GH_PROMPT_DISABLED"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    for key in ["GIT_TRACE", "GIT_TRACE_CURL", "GIT_CURL_VERBOSE", "GH_DEBUG"]:
        env.pop(key, None)
    env["GH_TOKEN"] = subprocess.check_output(
        ["gh", "auth", "token", "--hostname", "github.com", "--user", a.owner], text=True, env=env
    ).strip()

    def run(command, check=True):
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if check and result.returncode:
            raise RuntimeError(
                f"Command failed ({command[0]} {command[1]}): {result.stderr.strip()}"
            )
        return result

    assert run(["gh", "api", "user", "--jq", ".login"]).stdout.strip() == a.owner
    repo = f"{a.owner}/{a.name}"
    existing = run(["gh", "api", f"repos/{repo}"], check=False)
    if existing.returncode and "404" not in existing.stderr:
        raise RuntimeError(existing.stderr)
    if not a.publish:
        print(json.dumps({"ready": True, "head": head, "target": repo, "writes_performed": False}))
        return
    if existing.returncode:
        run(
            [
                "gh",
                "repo",
                "create",
                repo,
                "--public",
                "--description",
                "Basketball broadcast tracking and court-projection research pipeline.",
            ]
        )
    else:
        assert not json.loads(existing.stdout)["private"], (
            "Refusing to change an existing private repository visibility"
        )
    url = f"https://github.com/{repo}.git"
    run(["git", "remote", "set-url", "--push", "origin", "DISABLED-legacy-CAV-camera"])
    remotes = run(["git", "remote"]).stdout.splitlines()
    if "publish" in remotes:
        assert run(["git", "remote", "get-url", "publish"]).stdout.strip() == url
    else:
        run(["git", "remote", "add", "publish", url])
    # Normal fast-forward push only. Git refuses unrelated/divergent remote history.
    run(
        [
            "git",
            "-c",
            "credential.helper=",
            "-c",
            "credential.helper=!gh auth git-credential",
            "push",
            "--set-upstream",
            "publish",
            "HEAD:refs/heads/main",
        ]
    )
    run(["git", "config", "remote.pushDefault", "publish"])
    run(["git", "config", "remote.publish.push", "refs/heads/codex/playbookvision:refs/heads/main"])
    run(["gh", "repo", "edit", repo, "--default-branch", "main"])
    release = run(
        ["gh", "release", "view", "models-v1", "--repo", repo, "--json", "url"], check=False
    )
    if release.returncode:
        run(
            [
                "gh",
                "release",
                "create",
                "models-v1",
                "--repo",
                repo,
                "--target",
                head,
                "--title",
                "Research player detector v1",
                "--notes-file",
                str(a.notes),
                *[str(a.assets / f) for f in expected],
            ]
        )
    # Existing immutable assets are never overwritten. The separate fresh-cache
    # download check must confirm their pinned checksums after this step.
    remote = run(["git", "ls-remote", url, "refs/heads/main"]).stdout.split()[0]
    assert remote == head
    result = {
        "repository_url": f"https://github.com/{repo}",
        "head": head,
        "remote_head_matches": True,
        "default_branch": "main",
        "release_url": f"https://github.com/{repo}/releases/tag/models-v1",
        "model_sha256": card["sha256"],
        "legacy_origin_pushed": False,
        "history_rewritten": False,
        "login_state_changed": False,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
