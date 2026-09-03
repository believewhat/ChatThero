from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from core import (
    PipelineError,
    atomic_write_json,
    canonical,
    read_json,
    sha_json,
    validate_authority,
    verify_code_lock,
    verify_file_binding,
    verify_file_is_code_locked,
)


MANIFEST_SCHEMA = "chatthero.patient_batch_50.manifest.v1"
REAL_MANIFEST_SCHEMA = "chatthero.patient_batch.scheduler_manifest.v1"
PLAN_SCHEMA = "chatthero.patient_batch_50.execution_plan.v1"
STATUS_SCHEMA = "chatthero.patient_batch_50.status.v1"
PATIENT_STATUS_SCHEMA = "chatthero.patient_batch_50.patient_status.v1"


def _unit_interval(seed: str, namespace: str) -> float:
    digest = hashlib.sha256(f"{seed}|{namespace}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _number(value: Any, name: str, *, minimum: float = 0.0, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PipelineError(f"{name} must be numeric")
    result = float(value)
    if result < minimum or (maximum is not None and result > maximum):
        raise PipelineError(f"{name} is out of range")
    return result


def _patients(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    value = manifest.get("profiles") if manifest.get("schema_version") == REAL_MANIFEST_SCHEMA else manifest.get("patients")
    return value if isinstance(value, list) else []


def _batch_id(manifest: dict[str, Any]) -> str:
    return str(manifest.get("manifest_id") if manifest.get("schema_version") == REAL_MANIFEST_SCHEMA else manifest.get("batch_id"))


def _seed(manifest: dict[str, Any]) -> str:
    if manifest.get("schema_version") == REAL_MANIFEST_SCHEMA:
        randomization = manifest.get("randomization")
        return str(randomization.get("seed_hex_256bit")) if isinstance(randomization, dict) else ""
    return str(manifest.get("seed", ""))


def _costs(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") == REAL_MANIFEST_SCHEMA:
        source = manifest.get("cost_estimate_usd")
        if not isinstance(source, dict):
            return {}
        return {
            "estimated_luna_call_usd": source.get("estimated_luna_call_usd"),
            "estimated_sol_call_usd": source.get("estimated_sol_call_usd"),
            "currency": "USD",
            "provenance": source.get("basis"),
            "source_display_estimate_usd": source.get("display_estimate_usd"),
            "source_estimated_total_usd": source.get("estimated_total_usd"),
        }
    source = manifest.get("cost_assumptions")
    return source if isinstance(source, dict) else {}


def validate_manifest(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") not in {MANIFEST_SCHEMA, REAL_MANIFEST_SCHEMA}:
        raise PipelineError("batch manifest schema mismatch")
    allowed_status = (
        {"frozen_candidate_manifest"}
        if value.get("schema_version") == REAL_MANIFEST_SCHEMA
        else {"interface_placeholder", "ready"}
    )
    if value.get("status") not in allowed_status:
        raise PipelineError("batch manifest status mismatch")
    if not _batch_id(value):
        raise PipelineError("batch_id is missing")
    if not _seed(value):
        raise PipelineError("batch seed is missing")
    patients = _patients(value)
    if not isinstance(patients, list) or len(patients) != 50:
        raise PipelineError("batch manifest must contain exactly 50 patients")
    seen_patient: set[str] = set()
    for row in patients:
        if not isinstance(row, dict):
            raise PipelineError("patient manifest row must be an object")
        patient_id = row.get("patient_id")
        profile_id = row.get("profile_id")
        if not isinstance(patient_id, str) or not patient_id or patient_id in seen_patient:
            raise PipelineError("patient_id is missing or duplicated")
        if not isinstance(profile_id, str) or not profile_id:
            raise PipelineError(f"profile_id is missing for {patient_id}")
        seen_patient.add(patient_id)
        profile = row.get("profile_features")
        if not isinstance(profile, dict):
            raise PipelineError(f"profile_features is missing for {patient_id}")
        score_maximum = None if value.get("schema_version") == REAL_MANIFEST_SCHEMA else 1.0
        _number(profile.get("difficulty_score"), f"{patient_id}.difficulty_score", maximum=score_maximum)
        if row.get("difficulty_override") not in {None, "easy", "medium", "hard"}:
            raise PipelineError(f"difficulty_override is invalid for {patient_id}")
        if not isinstance(row.get("runnable"), bool):
            raise PipelineError(f"runnable flag is missing for {patient_id}")

    if value.get("schema_version") == REAL_MANIFEST_SCHEMA:
        for row in patients:
            frozen = row.get("difficulty_assignment")
            if not isinstance(frozen, dict):
                raise PipelineError(f"difficulty_assignment is missing for {row['patient_id']}")
            difficulty = frozen.get("difficulty")
            visits = frozen.get("visit_count")
            if difficulty not in {"easy", "medium", "hard"} or visits not in {3, 4, 5, 6}:
                raise PipelineError(f"frozen assignment is invalid for {row['patient_id']}")
            if (difficulty == "easy" and visits != 3) or (difficulty == "medium" and visits != 4) or (
                difficulty == "hard" and visits not in {5, 6}
            ):
                raise PipelineError(f"frozen difficulty/visit mapping is invalid for {row['patient_id']}")
    else:
        control = value.get("difficulty_control")
        if not isinstance(control, dict):
            raise PipelineError("difficulty_control is missing")
        profile_weight = _number(control.get("profile_weight"), "profile_weight", maximum=1.0)
        random_weight = _number(control.get("random_weight"), "random_weight", maximum=1.0)
        if abs(profile_weight + random_weight - 1.0) > 1e-9:
            raise PipelineError("difficulty weights must sum to 1")
        easy_max = _number(control.get("easy_max"), "easy_max", maximum=1.0)
        medium_max = _number(control.get("medium_max"), "medium_max", maximum=1.0)
        if not easy_max < medium_max:
            raise PipelineError("difficulty cutoffs must be increasing")
        _number(control.get("hard_visit6_probability"), "hard_visit6_probability", maximum=1.0)
    if not _costs(value):
        raise PipelineError("cost_assumptions is missing")
    return value


def assignment(manifest: dict[str, Any], patient: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema_version") == REAL_MANIFEST_SCHEMA:
        frozen = patient["difficulty_assignment"]
        difficulty = frozen["difficulty"]
        target = frozen["visit_count"]
        return {
            "patient_id": patient["patient_id"],
            "profile_id": patient["profile_id"],
            "difficulty": difficulty,
            "target_visits": target,
            "logical_model_calls": target * 4,
            "luna_calls": target * 3,
            "sol_calls": target,
            "profile_difficulty_score": patient["profile_features"]["difficulty_score"],
            "controlled_random_component": frozen.get("random_jitter"),
            "composite_difficulty_score": frozen.get("final_score"),
            "scheduler_computed_difficulty_reference": None,
            "scheduler_computed_target_reference": None,
            "assignment_mode": "manifest_frozen_profile_conditioned_seeded_hmac",
            "authority_binding": patient.get("authority_binding"),
            "runnable": patient["runnable"],
        }
    control = manifest["difficulty_control"]
    random_component = _unit_interval(_seed(manifest), f"difficulty|{patient['patient_id']}")
    profile_component = float(patient["profile_features"]["difficulty_score"])
    composite = float(control["profile_weight"]) * profile_component + float(control["random_weight"]) * random_component
    computed_difficulty = (
        "easy"
        if composite < float(control["easy_max"])
        else "medium"
        if composite < float(control["medium_max"])
        else "hard"
    )
    computed_visit_draw = _unit_interval(_seed(manifest), f"hard_visits|{patient['patient_id']}")
    computed_target = (
        3
        if computed_difficulty == "easy"
        else 4
        if computed_difficulty == "medium"
        else 6
        if computed_visit_draw < float(control["hard_visit6_probability"])
        else 5
    )
    if patient.get("difficulty") is not None or patient.get("visit_count") is not None:
        difficulty = patient.get("difficulty")
        target = patient.get("visit_count")
        if difficulty not in {"easy", "medium", "hard"} or target not in {3, 4, 5, 6}:
            raise PipelineError(f"frozen assignment is invalid for {patient['patient_id']}")
        if (difficulty == "easy" and target != 3) or (difficulty == "medium" and target != 4) or (
            difficulty == "hard" and target not in {5, 6}
        ):
            raise PipelineError(f"frozen difficulty/visit mapping is invalid for {patient['patient_id']}")
        assignment_mode = "manifest_frozen_profile_conditioned_randomization"
    else:
        difficulty = patient.get("difficulty_override") or computed_difficulty
        if difficulty == "easy":
            target = 3
        elif difficulty == "medium":
            target = 4
        else:
            target = 6 if computed_visit_draw < float(control["hard_visit6_probability"]) else 5
        assignment_mode = "scheduler_seeded_profile_score_plus_random"
    assigned = {
        "patient_id": patient["patient_id"],
        "profile_id": patient["profile_id"],
        "difficulty": difficulty,
        "target_visits": target,
        "logical_model_calls": target * 4,
        "luna_calls": target * 3,
        "sol_calls": target,
        "profile_difficulty_score": profile_component,
        "controlled_random_component": random_component,
        "composite_difficulty_score": composite,
        "scheduler_computed_difficulty_reference": computed_difficulty,
        "scheduler_computed_target_reference": computed_target,
        "assignment_mode": assignment_mode,
        "authority_binding": patient.get("authority_binding"),
        "runnable": patient["runnable"],
    }
    return assigned


def build_plan(manifest: dict[str, Any]) -> dict[str, Any]:
    manifest = validate_manifest(manifest)
    rows = [assignment(manifest, patient) for patient in _patients(manifest)]
    visits = sum(row["target_visits"] for row in rows)
    luna = sum(row["luna_calls"] for row in rows)
    sol = sum(row["sol_calls"] for row in rows)
    costs = _costs(manifest)
    luna_cost = costs.get("estimated_luna_call_usd")
    sol_cost = costs.get("estimated_sol_call_usd")
    cost_ready = (
        not isinstance(luna_cost, bool)
        and isinstance(luna_cost, (int, float))
        and float(luna_cost) >= 0
        and not isinstance(sol_cost, bool)
        and isinstance(sol_cost, (int, float))
        and float(sol_cost) >= 0
    )
    estimated = round(luna * float(luna_cost) + sol * float(sol_cost), 6) if cost_ready else None
    counts = {name: sum(row["difficulty"] == name for row in rows) for name in ("easy", "medium", "hard")}
    targets = {str(count): sum(row["target_visits"] == count for row in rows) for count in (3, 4, 5, 6)}
    unsigned = {
        "schema_version": PLAN_SCHEMA,
        "batch_id": _batch_id(manifest),
        "manifest_content_sha256": sha_json(manifest),
        "patient_count": len(rows),
        "difficulty_counts": counts,
        "target_visit_counts": targets,
        "exact_total_visits": visits,
        "exact_luna_calls": luna,
        "exact_sol_calls": sol,
        "exact_total_model_calls": luna + sol,
        "estimated_cost_usd": estimated,
        "cost_estimate_status": "ready" if cost_ready else "requires_numeric_manifest_cost_assumptions",
        "cost_assumptions": costs,
        "patients": rows,
    }
    return {**unsigned, "plan_sha256": sha_json(unsigned)}


def _status_path(output_root: Path, patient_id: str) -> Path:
    return output_root / "control" / "patients" / f"{patient_id}.json"


def _read_status(output_root: Path, patient_id: str) -> dict[str, Any] | None:
    path = _status_path(output_root, patient_id)
    if not path.exists():
        return None
    value = read_json(path)
    return value if isinstance(value, dict) else None


def _write_status(output_root: Path, patient_id: str, value: dict[str, Any]) -> None:
    atomic_write_json(_status_path(output_root, patient_id), value)


def _completed_chain_matches(output_root: Path, planned: dict[str, Any]) -> bool:
    path = output_root / "patients" / planned["patient_id"] / "patient_chain_manifest.json"
    if not path.is_file():
        return False
    chain = read_json(path)
    if not isinstance(chain, dict):
        return False
    unsigned = {key: value for key, value in chain.items() if key != "chain_sha256"}
    return (
        chain.get("chain_sha256") == sha_json(unsigned)
        and chain.get("patient_id") == planned["patient_id"]
        and chain.get("profile_id") == planned["profile_id"]
        and chain.get("target_visits") == planned["target_visits"]
        and chain.get("expected_model_calls") == planned["logical_model_calls"]
    )


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def verify_ready_inputs(
    *, manifest: dict[str, Any], plan: dict[str, Any], workspace_root: Path
) -> dict[str, Path]:
    if manifest.get("status") not in {"ready", "frozen_candidate_manifest"}:
        raise PipelineError("placeholder manifest cannot run")
    if plan.get("cost_estimate_status") != "ready":
        raise PipelineError("numeric cost estimate is required before generation")
    manifest_by_id = {row["patient_id"]: row for row in _patients(manifest)}
    authorities: dict[str, Path] = {}
    for planned in plan["patients"]:
        source = manifest_by_id[planned["patient_id"]]
        if not source.get("runnable"):
            raise PipelineError(f"patient is not runnable: {planned['patient_id']}")
        path = verify_file_binding(workspace_root, source.get("authority_binding"))
        authority = validate_authority(
            read_json(path),
            patient_id=planned["patient_id"],
            profile_id=planned["profile_id"],
            target_visits=planned["target_visits"],
        )
        if authority.get("difficulty") not in {None, planned["difficulty"]}:
            raise PipelineError(f"authority difficulty mismatch: {planned['patient_id']}")
        if authority.get("visit_count") not in {None, planned["target_visits"]}:
            raise PipelineError(f"authority visit_count mismatch: {planned['patient_id']}")
        authorities[planned["patient_id"]] = path
    return authorities


Worker = Callable[[dict[str, Any], Path, Path, Path, float], dict[str, Any]]


def subprocess_worker(
    planned: dict[str, Any], authority_path: Path, workspace_root: Path, output_root: Path, timeout: float
) -> dict[str, Any]:
    branch_root = Path(__file__).resolve().parent
    patient_output = output_root / "patients" / planned["patient_id"]
    command = [
        sys.executable,
        str(branch_root / "patient_runner.py"),
        "--workspace-root",
        str(workspace_root),
        "--authority",
        str(authority_path),
        "--patient-id",
        planned["patient_id"],
        "--profile-id",
        planned["profile_id"],
        "--difficulty",
        planned["difficulty"],
        "--target-visits",
        str(planned["target_visits"]),
        "--output-dir",
        str(patient_output),
        "--timeout",
        str(timeout),
        "--resume",
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    _atomic_text(output_root / "control" / "logs" / f"{planned['patient_id']}.stdout.log", completed.stdout)
    _atomic_text(output_root / "control" / "logs" / f"{planned['patient_id']}.stderr.log", completed.stderr)
    return {
        "returncode": completed.returncode,
        "stdout_sha256": hashlib.sha256(completed.stdout.encode("utf-8")).hexdigest().upper(),
        "stderr_sha256": hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest().upper(),
    }


def run_batch(
    *,
    branch_root: Path,
    workspace_root: Path,
    manifest_path: Path,
    output_root: Path,
    max_concurrency: int,
    timeout: float,
    worker: Worker = subprocess_worker,
    verify_runtime: bool = True,
) -> dict[str, Any]:
    if max_concurrency < 1 or max_concurrency > 10:
        raise PipelineError("max concurrency must be between 1 and 10")
    workspace_root = workspace_root.resolve()
    manifest_path = manifest_path.resolve()
    output_root = output_root.resolve()
    if not manifest_path.is_relative_to(workspace_root) or not output_root.is_relative_to(workspace_root):
        raise PipelineError("manifest and output root must stay inside the workspace")
    lock = verify_code_lock(branch_root, branch_root / "code_lock.json") if verify_runtime else None
    if lock is not None:
        verify_file_is_code_locked(branch_root, lock, manifest_path)
    manifest = validate_manifest(read_json(manifest_path))
    plan = build_plan(manifest)
    authorities = verify_ready_inputs(manifest=manifest, plan=plan, workspace_root=workspace_root)
    output_root.mkdir(parents=True, exist_ok=True)
    plan_path = output_root / "batch_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise PipelineError("existing batch plan differs from current frozen manifest")
    if not plan_path.exists():
        atomic_write_json(plan_path, plan)

    pending: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}
    for row in plan["patients"]:
        previous = _read_status(output_root, row["patient_id"])
        previous_state = previous.get("status") if isinstance(previous, dict) else None
        if previous_state == "complete":
            if _completed_chain_matches(output_root, row):
                results[row["patient_id"]] = previous
            else:
                results[row["patient_id"]] = {
                    **previous,
                    "status": "interrupted_manual_review",
                    "error": "complete status lacks a matching immutable patient chain",
                }
                _write_status(output_root, row["patient_id"], results[row["patient_id"]])
        elif previous_state in {"failed", "running", "interrupted_manual_review"}:
            # Never automatically retry an uncertain or failed paid-call prefix.
            status = "interrupted_manual_review" if previous_state == "running" else previous_state
            results[row["patient_id"]] = {**previous, "status": status}
            if status != previous_state:
                _write_status(output_root, row["patient_id"], results[row["patient_id"]])
        else:
            pending.append(row)

    def execute(row: dict[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": PATIENT_STATUS_SCHEMA,
            "patient_id": row["patient_id"],
            "profile_id": row["profile_id"],
            "difficulty": row["difficulty"],
            "target_visits": row["target_visits"],
            "planned_model_calls": row["logical_model_calls"],
            "plan_sha256": plan["plan_sha256"],
        }
        lock_path = output_root / "control" / "locks" / f"{row['patient_id']}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with lock_path.open("x", encoding="utf-8") as handle:
                handle.write(canonical({"patient_id": row["patient_id"], "plan_sha256": plan["plan_sha256"]}) + "\n")
        except FileExistsError as exc:
            final = {**base, "status": "interrupted_manual_review", "error": "patient execution lock already exists"}
            _write_status(output_root, row["patient_id"], final)
            return final
        _write_status(output_root, row["patient_id"], {**base, "status": "running"})
        try:
            result = worker(row, authorities[row["patient_id"]], workspace_root, output_root, timeout)
            if result.get("returncode") != 0:
                final = {**base, "status": "failed", "worker_result": result}
            else:
                chain_path = output_root / "patients" / row["patient_id"] / "patient_chain_manifest.json"
                chain = read_json(chain_path)
                if not isinstance(chain, dict) or chain.get("target_visits") != row["target_visits"]:
                    raise PipelineError("patient worker returned without a matching chain manifest")
                final = {**base, "status": "complete", "chain_sha256": chain.get("chain_sha256"), "worker_result": result}
        except Exception as exc:  # failure is isolated to this patient; siblings continue
            final = {**base, "status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
        _write_status(output_root, row["patient_id"], final)
        if final["status"] == "complete":
            lock_path.unlink()
        return final

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        future_rows = {pool.submit(execute, row): row for row in pending}
        for future in concurrent.futures.as_completed(future_rows):
            result = future.result()
            results[result["patient_id"]] = result

    ordered = [results[row["patient_id"]] for row in plan["patients"]]
    counts = {name: sum(row.get("status") == name for row in ordered) for name in ("complete", "failed", "interrupted_manual_review")}
    status = "complete" if counts["complete"] == 50 else "complete_with_patient_failures_or_manual_review"
    unsigned = {
        "schema_version": STATUS_SCHEMA,
        "status": status,
        "batch_id": _batch_id(manifest),
        "manifest_content_sha256": sha_json(manifest),
        "plan_sha256": plan["plan_sha256"],
        "max_concurrency": max_concurrency,
        "counts": counts,
        "patients": ordered,
    }
    batch_status = {**unsigned, "status_sha256": sha_json(unsigned)}
    atomic_write_json(output_root / "batch_status.json", batch_status)
    return batch_status


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan, inspect, or run a manifest-bound batch of exactly 50 patients.")
    parser.add_argument("command", choices=("plan", "status", "run"))
    parser.add_argument("--workspace-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()
    branch_root = Path(__file__).resolve().parent
    workspace_root = Path(args.workspace_root).resolve()
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    if args.command == "plan":
        lock = verify_code_lock(branch_root, branch_root / "code_lock.json")
        verify_file_is_code_locked(branch_root, lock, manifest_path)
        plan = build_plan(read_json(manifest_path))
        output_root.mkdir(parents=True, exist_ok=True)
        plan_path = output_root / "batch_plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise SystemExit("existing batch plan differs; use a new output root")
        if not plan_path.exists():
            atomic_write_json(plan_path, plan)
        print(canonical(plan))
        return 0
    if args.command == "status":
        status_path = output_root / "batch_status.json"
        print(canonical(read_json(status_path)) if status_path.exists() else canonical({"status": "not_started"}))
        return 0
    result = run_batch(
        branch_root=branch_root,
        workspace_root=workspace_root,
        manifest_path=manifest_path,
        output_root=output_root,
        max_concurrency=args.max_concurrency,
        timeout=args.timeout,
    )
    print(canonical(result))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
