#!/usr/bin/env python3
"""Verify the Dialogue-200 release without network access or API calls."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = RELEASE_ROOT / "data" / "dialogues_200"
SECRET_PATTERNS = {
    "openai_key": re.compile(rb"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "github_token": re.compile(rb"(?:github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{20,})"),
    "aws_access_key": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "huggingface_token": re.compile(rb"hf_[A-Za-z0-9]{20,}"),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(message: str) -> None:
    raise AssertionError(message)


def main() -> int:
    manifest = json.loads((DATA_ROOT / "selection_manifest.json").read_text(encoding="utf-8"))
    expected = manifest["patients"]
    patient_dirs = sorted(path for path in (DATA_ROOT / "patients").glob("pt_*") if path.is_dir())
    if len(patient_dirs) != 200 or len(expected) != 200:
        fail(f"expected 200 patients, found directories={len(patient_dirs)}, manifest={len(expected)}")

    profile_rows = [
        json.loads(line)
        for line in (DATA_ROOT / "patient_profiles_200.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    profile_ids = {row["patient_id"] for row in profile_rows}
    directory_ids = {path.name for path in patient_dirs}
    manifest_ids = {row["patient_id"] for row in expected}
    if len(profile_rows) != 200 or profile_ids != directory_ids or directory_ids != manifest_ids:
        fail("profile, directory, and manifest patient IDs do not correspond one-to-one")

    total_visits = 0
    for row in expected:
        patient_dir = DATA_ROOT / "patients" / row["patient_id"]
        status = json.loads((patient_dir / "longitudinal_status.json").read_text(encoding="utf-8"))
        visit_files = sorted(patient_dir.glob("visit_*.final.json"))
        if status.get("status") != "complete":
            fail(f"patient is not complete: {row['patient_id']}")
        if len(visit_files) != row["visit_count"] or len(visit_files) != status["completed_visit_count"]:
            fail(f"visit count mismatch: {row['patient_id']}")
        for name, expected_hash in row["files_sha256"].items():
            actual_hash = sha256(patient_dir / name)
            if actual_hash != expected_hash:
                fail(f"hash mismatch: {row['patient_id']}/{name}")
        total_visits += len(visit_files)
    if total_visits != 926 or manifest["result"]["visit_count"] != 926:
        fail(f"expected 926 visits, found {total_visits}")

    profile_hash = sha256(DATA_ROOT / "patient_profiles_200.jsonl")
    if profile_hash != manifest["result"]["profile_file_sha256"]:
        fail("profile JSONL hash mismatch")

    secret_hits: list[str] = []
    oversized: list[str] = []
    max_file_bytes = 95 * 1024 * 1024
    for path in RELEASE_ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(RELEASE_ROOT).as_posix()
        if path.stat().st_size > max_file_bytes:
            oversized.append(relative)
        content = path.read_bytes()
        for name, pattern in SECRET_PATTERNS.items():
            if pattern.search(content):
                secret_hits.append(f"{relative}: {name}")
    if oversized:
        fail("files exceed 95 MiB: " + ", ".join(oversized))
    if secret_hits:
        fail("secret-like material detected: " + ", ".join(secret_hits))

    result = {
        "status": "PASS",
        "patients": len(patient_dirs),
        "visits": total_visits,
        "profiles": len(profile_rows),
        "secret_hits": 0,
        "files_over_95_mib": 0,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
