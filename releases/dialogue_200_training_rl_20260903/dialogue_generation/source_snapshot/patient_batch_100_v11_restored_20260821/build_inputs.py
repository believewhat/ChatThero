from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FRESH_INPUT = ROOT / "work/patient_batch_100_gamma_v63_inputs_20260819_fresh"
OUTPUT = ROOT / "work/patient_batch_100_v11_restored_inputs_20260821"
SPECS = OUTPUT / "specs"
AUTHORITIES = OUTPUT / "patient_authorities"
MANIFEST = OUTPUT / "manifest.json"
AUTHORITY_BUILDER = (
    ROOT
    / "work/implementation/experiments/batch50_real_profile_manifest_v1/build_manifest.py"
)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_builder() -> Any:
    spec = importlib.util.spec_from_file_location("v11_restored_authority_builder", AUTHORITY_BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {AUTHORITY_BUILDER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def hard_visit_count(builder: Any, patient_id: str, spec_sha: str, raw_sha: str) -> int:
    digest = builder.draw("hard-visit-count/v1", patient_id, spec_sha, raw_sha)
    return 5 + (int.from_bytes(digest[:8], "big") % 2)


def main() -> None:
    builder = load_builder()
    plan_path = FRESH_INPUT / "generation_plan.jsonl"
    plans = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(plans) != 100 or len({row["patient_id"] for row in plans}) != 100:
        raise RuntimeError("fresh input must contain exactly 100 unique patients")

    rows: list[dict[str, Any]] = []
    for source in plans:
        patient_id = source["patient_id"]
        profile = source["profile"]
        spec_payload = {
            "spec_version": "patient-batch-100-v11-restored/1",
            "spec_id": source["episode_id"],
            "patient_id": patient_id,
            "profile": profile,
            "strategy_plan": source.get("strategy_plan", {}),
        }
        spec_payload["spec_digest"] = "sha256:" + hashlib.sha256(
            canonical(spec_payload).encode("utf-8")
        ).hexdigest()
        spec_path = SPECS / patient_id / "spec.json"
        write_json(spec_path, spec_payload)
        spec_sha = hashlib.sha256(spec_path.read_bytes()).hexdigest()
        source_digest = str(profile.get("source_grounded", {}).get("source_profile_digest", ""))
        if not source_digest.startswith("sha256:") or len(source_digest) != 71:
            raise RuntimeError(f"{patient_id}: source profile digest missing")
        raw_sha = source_digest.removeprefix("sha256:")
        difficulty = profile.get("difficulty")
        if difficulty not in {"easy", "medium", "hard"}:
            raise RuntimeError(f"{patient_id}: invalid difficulty")
        visit_count = 3 if difficulty == "easy" else 4 if difficulty == "medium" else hard_visit_count(
            builder, patient_id, spec_sha, raw_sha
        )
        rows.append(
            {
                "patient_id": patient_id,
                "spec_path": spec_path,
                "spec": spec_payload,
                "spec_source": "fresh100_generation_plan_20260819",
                "spec_sha": spec_sha,
                "raw_sha": raw_sha,
                "axes": dict(profile["axes"]),
                "axis_provenance": dict(profile.get("axis_provenance") or {}),
                "difficulty": difficulty,
                "visit_count": visit_count,
            }
        )

    builder.add_energy_and_engagement(rows)
    approved = {row["patient_id"] for row in rows}
    decisions = {
        patient_id: {
            "reason": "fresh100_source-grounded_profile_selected_20260819",
            "source_profile_digest": next(
                row["spec"]["profile"]["source_grounded"]["source_profile_digest"]
                for row in rows
                if row["patient_id"] == patient_id
            ),
        }
        for patient_id in approved
    }
    builder_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest().upper()
    manifest_rows: list[dict[str, Any]] = []
    for row in rows:
        authority = builder.build_authority(row, approved, decisions, builder_sha)
        authority_path = AUTHORITIES / f"{row['patient_id']}.json"
        write_json(authority_path, authority)
        manifest_rows.append(
            {
                "patient_id": row["patient_id"],
                "profile_id": row["patient_id"],
                "difficulty": row["difficulty"],
                "target_visits": row["visit_count"],
                "authority_path": str(authority_path),
            }
        )

    manifest = {
        "schema_version": "chatthero.patient_batch100.v11_restored.manifest.v1",
        "patient_count": len(manifest_rows),
        "total_visit_count": sum(row["target_visits"] for row in manifest_rows),
        "max_workers": 50,
        "source_generator": "patient_batch_50_v1@2026-08-14",
        "language_rephrase": "patient_batch_50_multi_agent_longitudinal_v11@2026-08-19",
        "patients": manifest_rows,
    }
    write_json(MANIFEST, manifest)
    print(canonical({
        "prepared": True,
        "patients": manifest["patient_count"],
        "visits": manifest["total_visit_count"],
        "difficulty": {
            key: sum(row["difficulty"] == key for row in manifest_rows)
            for key in ("easy", "medium", "hard")
        },
        "visit_counts": {
            str(key): sum(row["target_visits"] == key for row in manifest_rows)
            for key in (3, 4, 5, 6)
        },
    }))


if __name__ == "__main__":
    main()
