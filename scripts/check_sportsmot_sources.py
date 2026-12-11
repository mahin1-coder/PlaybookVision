"""Check the requested SportsMOT sources without downloading unclassified footage."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import requests

PUBLIC_SOURCES = ("Hellfire98/sportsmot", "Lekim89/sportsmot")
OFFICIAL_SOURCE = "MCG-NJU/SportsMOT"
CATEGORY_PATH = "splits_txt/basketball.txt"
SEQUENCE = re.compile(r"v_[A-Za-z0-9_-]+_c\d+")


def existing_hf_token() -> str | None:
    """Read only an existing HF credential; never print it or create a login."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    home = Path(os.environ.get("HF_HOME", str(cache / "huggingface")))
    for path in (
        Path(os.environ.get("HF_TOKEN_PATH", str(home / "token"))),
        Path.home() / ".huggingface/token",
    ):
        if path.is_file() and path.read_text().strip():
            return path.read_text().strip()
    stored = home / "stored_tokens"
    if stored.is_file():
        parser = configparser.ConfigParser()
        parser.read(stored)
        for section in parser.sections():
            token = parser.get(section, "hf_token", fallback="").strip()
            if token:
                return token
    return None


def parse_basketball(text: str) -> list[str]:
    names = [line.strip() for line in text.splitlines() if line.strip()]
    if not names or any(SEQUENCE.fullmatch(name) is None for name in names):
        raise ValueError("Basketball split is empty or contains invalid sequence identifiers")
    if len(set(names)) != len(names):
        raise ValueError("Basketball split contains duplicate sequence identifiers")
    return names


def inspect_source(repo: str, token: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    evidence = []
    category = None
    urls = [
        f"https://huggingface.co/datasets/{repo}/resolve/main/{CATEGORY_PATH}",
        f"https://huggingface.co/api/datasets/{repo}/tree/main/splits_txt",
        f"https://huggingface.co/api/datasets/{repo}/tree/main",
    ]
    for index, url in enumerate(urls):
        try:
            response = requests.get(url, headers=headers, timeout=45)
            body = response.content
            entry = dict(
                url=url,
                http_status=response.status_code,
                response_sha256=hashlib.sha256(body).hexdigest(),
                response_bytes=len(body),
            )
            if not response.ok:
                entry["error"] = response.text[:400]
            elif index == 0:
                try:
                    category = parse_basketball(response.text)
                    entry["sequence_count"] = len(category)
                except ValueError as error:
                    entry["error"] = str(error)
            else:
                listing = response.json()
                entry["paths"] = [item["path"] for item in listing]
                entry["has_next_page"] = "next" in response.links
            evidence.append(entry)
            if category:
                break
        except (requests.RequestException, ValueError, KeyError) as error:
            evidence.append(dict(url=url, error=f"{type(error).__name__}: {error}"))
    return dict(
        repository=repo,
        authenticated=bool(token),
        usable_category_map=category is not None,
        basketball_sequences=category,
        evidence=evidence,
    )


def check_sources(token: str | None = None) -> dict:
    attempts = []
    for repo in PUBLIC_SOURCES:
        attempt = inspect_source(repo)
        attempts.append(attempt)
        if attempt["usable_category_map"]:
            return dict(selected_source=repo, attempts=attempts)
    if token:
        attempt = inspect_source(OFFICIAL_SOURCE, token)
        attempts.append(attempt)
        if attempt["usable_category_map"]:
            return dict(selected_source=OFFICIAL_SOURCE, attempts=attempts)
    else:
        attempts.append(
            dict(
                repository=OFFICIAL_SOURCE,
                skipped=True,
                reason="No existing Hugging Face login found; official gated source not requested",
            )
        )
    return dict(selected_source=None, attempts=attempts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if shutil.disk_usage(repo).free < 8_000_000_000:
        raise SystemExit("STOP: Mac has less than 8 GB free")
    token = existing_hf_token()
    result = check_sources(token)
    result.update(
        recorded_at=datetime.now(timezone.utc).isoformat(),
        existing_hf_login=bool(token),
        dataset_files_downloaded=0,
        dataset_bytes_downloaded=0,
        note="Availability check only. No frames/GT fetched before authoritative basketball selection.",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for attempt in result["attempts"]:
        print(
            attempt["repository"],
            attempt.get(
                "reason",
                "selected"
                if attempt.get("usable_category_map")
                else "required basketball map unavailable",
            ),
        )
        for entry in attempt.get("evidence", []):
            print(" ", entry.get("http_status", "ERROR"), entry["url"], entry.get("error", ""))
    print("Saved", args.out)
    return 0 if result["selected_source"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
