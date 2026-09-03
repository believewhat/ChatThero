#!/usr/bin/env python3
"""Build a deterministic patient-level sample from a finalized dialogue corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_profiles(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            patient_id = row.get("patient_id")
            if not isinstance(patient_id, str) or not patient_id:
                raise ValueError(f"missing patient_id in {path}:{line_number}")
            if patient_id in result:
                raise ValueError(f"duplicate profile patient_id: {patient_id}")
            result[patient_id] = row
    return result


def eligible_patients(corpus: Path) -> list[dict[str, Any]]:
    patient_root = corpus / "dialogues" / "patients"
    profiles = load_profiles(corpus / "profiles" / "patient_profiles.jsonl")
    eligible: list[dict[str, Any]] = []
    for directory in sorted(patient_root.glob("pt_*")):
        if not directory.is_dir():
            continue
        patient_id = directory.name
        status_path = directory / "longitudinal_status.json"
        if not status_path.is_file():
            raise ValueError(f"missing status: {patient_id}")
        status = read_json(status_path)
        visit_files = sorted(directory.glob("visit_*.final.json"))
        completed = int(status.get("completed_visit_count", -1))
        if status.get("status") != "complete" or completed != len(visit_files):
            raise ValueError(
                f"incomplete or inconsistent patient: {patient_id}; "
                f"status={status.get('status')!r}, completed={completed}, files={len(visit_files)}"
            )
        if patient_id not in profiles:
            raise ValueError(f"missing profile: {patient_id}")
        eligible.append(
            {
                "patient_id": patient_id,
                "difficulty": profiles[patient_id].get("difficulty"),
                "visit_count": len(visit_files),
                "directory": directory,
                "profile": profiles[patient_id],
            }
        )
    if len(eligible) != len(profiles):
        raise ValueError(
            f"dialogue/profile count mismatch: {len(eligible)} versus {len(profiles)}"
        )
    return eligible


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", default="20260903")
    args = parser.parse_args()

    corpus = args.corpus.resolve()
    output = args.output.resolve()
    eligible = eligible_patients(corpus)
    if args.count < 1 or args.count > len(eligible):
        raise ValueError(f"count must be between 1 and {len(eligible)}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output is not empty: {output}")

    ranked = []
    for row in eligible:
        patient_id = row["patient_id"]
        selection_hash = sha256_bytes(f"{args.seed}\0{patient_id}".encode("utf-8"))
        ranked.append((selection_hash, patient_id, row))
    ranked.sort(key=lambda item: (item[0], item[1]))
    selected = ranked[: args.count]

    patient_output = output / "patients"
    patient_output.mkdir(parents=True, exist_ok=True)
    profile_path = output / "patient_profiles_200.jsonl"
    manifest_rows: list[dict[str, Any]] = []
    with profile_path.open("w", encoding="utf-8", newline="\n") as profile_handle:
        for selection_rank, (selection_hash, patient_id, row) in enumerate(selected, 1):
            destination = patient_output / patient_id
            destination.mkdir(parents=True, exist_ok=False)
            source_files = [row["directory"] / "longitudinal_status.json"]
            source_files.extend(sorted(row["directory"].glob("visit_*.final.json")))
            hashes: dict[str, str] = {}
            for source_file in source_files:
                target = destination / source_file.name
                shutil.copy2(source_file, target)
                hashes[target.name] = sha256_file(target)
            profile_handle.write(
                json.dumps(row["profile"], ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            manifest_rows.append(
                {
                    "selection_rank": selection_rank,
                    "patient_id": patient_id,
                    "difficulty": row["difficulty"],
                    "visit_count": row["visit_count"],
                    "selection_hash": selection_hash,
                    "files_sha256": hashes,
                }
            )

    source_validation_path = corpus / "independent_validation.json"
    source_validation = (
        read_json(source_validation_path) if source_validation_path.is_file() else None
    )
    difficulty_counts: dict[str, int] = {}
    total_visits = 0
    for row in manifest_rows:
        difficulty = str(row["difficulty"])
        difficulty_counts[difficulty] = difficulty_counts.get(difficulty, 0) + 1
        total_visits += int(row["visit_count"])
    manifest = {
        "schema_version": "chatthero.patient_dialogue_sample.v1",
        "selection": {
            "unit": "complete_patient_longitudinal_dialogue",
            "method": "sort ascending by SHA-256(seed + NUL + patient_id), then take first N",
            "seed": args.seed,
            "requested_count": args.count,
            "eligible_count": len(eligible),
        },
        "source": {
            "corpus_directory_name": corpus.name,
            "source_patient_count": len(eligible),
            "independent_validation": source_validation,
        },
        "result": {
            "patient_count": len(manifest_rows),
            "visit_count": total_visits,
            "difficulty_counts": dict(sorted(difficulty_counts.items())),
            "profile_file": profile_path.name,
            "profile_file_sha256": sha256_file(profile_path),
        },
        "patients": manifest_rows,
    }
    (output / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["result"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
