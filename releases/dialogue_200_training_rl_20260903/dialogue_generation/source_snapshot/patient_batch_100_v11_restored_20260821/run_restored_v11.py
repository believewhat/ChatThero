from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE_BRANCH = ROOT / "work/implementation/experiments/patient_batch_50_v1"
V11_PATH = (
    ROOT
    / "work/implementation/experiments/patient_batch_50_multi_agent_longitudinal_v11/longitudinal_v10.py"
)
INPUT_ROOT = ROOT / "work/patient_batch_100_v11_restored_inputs_20260821"
MANIFEST_PATH = INPUT_ROOT / "manifest.json"
AUTHORITY_ROOT = INPUT_ROOT / "patient_authorities"
SOURCE_ROOT = ROOT / "work/patient_batch_100_v11_restored_source_outputs_20260821"
LEGACY_FINAL_ROOT = ROOT / "work/patient_batch_100_v11_restored_final_outputs_20260821"
GROUP1_FINAL_ROOT = ROOT / "work/patient_batch_10_v11_rephrase_group_01_outputs_20260821"
GROUP2_FINAL_ROOT = ROOT / "work/patient_batch_90_v11_rephrase_group_02_outputs_20260821"
FIRST10_IDS = (
    "pt_cb2a1c7672f6a4d8", "pt_a2c8823412075ce4", "pt_98e095bc03b1f8f0",
    "pt_f362ca90783fff14", "pt_81d7761c4468cd0f", "pt_04fefad125394600",
    "pt_4addc1010b1ec19a", "pt_b244eb62f3f4d2c4", "pt_ab3decc9c9a992d8",
    "pt_31f290d7907c923f",
)
FINAL_ROOT = LEGACY_FINAL_ROOT
CONTROL_ROOT = FINAL_ROOT / "_control"
STATUS_PATH = CONTROL_ROOT / "batch_status.json"
FAILURE_PATH = CONTROL_ROOT / "run_failures.json"
VISIT_LIMIT: int | None = None
ACTIVE_GROUP = "all"
LOG_LOCK = threading.Lock()


def configure_group(group: str, visit_limit: int | None) -> None:
    global FINAL_ROOT, CONTROL_ROOT, STATUS_PATH, FAILURE_PATH, VISIT_LIMIT, ACTIVE_GROUP
    FINAL_ROOT = {
        "all": LEGACY_FINAL_ROOT,
        "first10": GROUP1_FINAL_ROOT,
        "new90": GROUP2_FINAL_ROOT,
    }[group]
    CONTROL_ROOT = FINAL_ROOT / "_control"
    STATUS_PATH = CONTROL_ROOT / "batch_status.json"
    FAILURE_PATH = CONTROL_ROOT / "run_failures.json"
    VISIT_LIMIT = visit_limit
    ACTIVE_GROUP = group


def group_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(manifest["patients"])
    if ACTIVE_GROUP == "first10":
        return [row for row in rows if row["patient_id"] in FIRST10_IDS]
    if ACTIVE_GROUP == "new90":
        return [row for row in rows if row["patient_id"] not in FIRST10_IDS]
    return rows


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_source_modules() -> tuple[Any, Any]:
    sys.path.insert(0, str(SOURCE_BRANCH))
    import core as source_core
    import patient_runner as source_runner

    return source_core, source_runner


def load_v11() -> Any:
    spec = importlib.util.spec_from_file_location("restored_longitudinal_v11", V11_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {V11_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.BATCH50_AUTH = AUTHORITY_ROOT
    module.BATCH50_SPECS = INPUT_ROOT / "specs"
    module.V1_BATCH50_SOURCE = SOURCE_ROOT / "patients"
    module.OUTPUT_ROOT = FINAL_ROOT
    module.CONTROL_ROOT = CONTROL_ROOT
    module.SOURCE_POOL = CONTROL_ROOT / "source_pool"
    module.MANIFEST_PATH = CONTROL_ROOT / "cohort_manifest.json"
    module.STATUS_PATH = STATUS_PATH
    module.MAX_WORKERS = 50
    return module


def completed_source_visits(patient_id: str, target: int) -> int:
    root = SOURCE_ROOT / "patients" / patient_id
    return sum((root / f"visit_{visit_id}.checkpoint.json").is_file() for visit_id in range(1, target + 1))


def completed_final_visits(patient_id: str, target: int) -> int:
    root = FINAL_ROOT / patient_id
    return sum(
        (root / f"visit_{visit_id}" / f"visit_{visit_id}.deep_v10.final.json").is_file()
        for visit_id in range(1, target + 1)
    )


def status(manifest: dict[str, Any]) -> dict[str, Any]:
    failures = read_json(FAILURE_PATH) if FAILURE_PATH.is_file() else []
    rows = []
    for row in group_rows(manifest):
        patient_id = row["patient_id"]
        original_target = row["target_visits"]
        target = min(original_target, VISIT_LIMIT) if VISIT_LIMIT is not None else original_target
        source_visits = completed_source_visits(patient_id, target)
        final_visits = completed_final_visits(patient_id, target)
        rows.append({
            **row,
            "target_visits": target,
            "source_visit_count": source_visits,
            "completed_visit_count": final_visits,
            "complete": final_visits == target,
        })
    value = {
        "schema_version": "chatthero.patient_batch100.v11_restored.status.v1",
        "patient_count": len(rows),
        "complete_patient_count": sum(row["complete"] for row in rows),
        "source_completed_visit_count": sum(row["source_visit_count"] for row in rows),
        "completed_visit_count": sum(row["completed_visit_count"] for row in rows),
        "target_visit_count": sum(row["target_visits"] for row in rows),
        "failure_count": len(failures),
        "patients": rows,
    }
    write_json(STATUS_PATH, value)
    return value


def run_patient(
    api_key: str,
    row: dict[str, Any],
    source_core: Any,
    source_runner: Any,
    v11: Any,
) -> dict[str, Any]:
    patient_id = row["patient_id"]
    target = row["target_visits"]
    final_target = min(target, VISIT_LIMIT) if VISIT_LIMIT is not None else target
    source_output = SOURCE_ROOT / "patients" / patient_id
    final_output = FINAL_ROOT / patient_id
    client = source_core.make_client(api_key, 900.0)
    try:
        source_rows = source_core.call_log_rows(source_output)
        if len(source_rows) < target * 4:
            source_runner.run_patient(
                branch_root=SOURCE_BRANCH,
                workspace_root=ROOT,
                authority_path=Path(row["authority_path"]),
                patient_id=patient_id,
                profile_id=patient_id,
                difficulty=row["difficulty"],
                target_visits=target,
                output_dir=source_output,
                client=client,
                resume=source_output.exists(),
                verify_runtime=False,
            )

        profile = {
            "patient_id": patient_id,
            "profile_id": patient_id,
            "difficulty": row["difficulty"],
            "ordinary_product_wording": v11.ordinary_product_from_spec(patient_id),
            "active_plan": {},
            "language_lock": v11.LANGUAGE_LOCK,
        }
        v11.write_json(final_output / "mi_profile.frozen.json", profile)
        for visit_id in range(1, final_target + 1):
            source = v11.stage_v1_rephrase_source(final_output, patient_id, visit_id)
            if visit_id > 1:
                v11.stage_v1_memory(final_output, patient_id, visit_id - 1)
            final = v11.deep_rephrase_visit(client, final_output, visit_id, source)
            v11.validate_language_lock(final, f"{patient_id} Visit {visit_id}")
            v11.stage_v1_memory(final_output, patient_id, visit_id)

        lines = [f"# {patient_id}", "", f"Difficulty: `{row['difficulty']}`", ""]
        lines.extend(f"- [Visit {visit_id}](visit_{visit_id}/visit_{visit_id}.md)" for visit_id in range(1, final_target + 1))
        (final_output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = {
            "patient_id": patient_id,
            "status": "complete",
            "difficulty": row["difficulty"],
            "target_visit_count": final_target,
            "completed_visit_count": final_target,
            "source_generator": "patient_batch_50_v1",
            "language_rephrase": "patient_batch_50_multi_agent_longitudinal_v11",
        }
        write_json(final_output / "longitudinal_status.v11_restored.json", result)
        return result
    finally:
        client.close()


def run(selected_ids: list[str], workers: int) -> int:
    manifest = read_json(MANIFEST_PATH)
    source_core, source_runner = load_source_modules()
    v11 = load_v11()
    eligible = group_rows(manifest)
    selected = [row for row in eligible if not selected_ids or row["patient_id"] in selected_ids]
    if selected_ids and len(selected) != len(set(selected_ids)):
        raise RuntimeError("one or more selected patient IDs are absent")
    api_key = os.environ.pop("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY missing")
    failures: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    CONTROL_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(CONTROL_ROOT / "cohort_manifest.json", manifest)
    with ThreadPoolExecutor(max_workers=min(workers, len(selected))) as pool:
        futures = {
            pool.submit(run_patient, api_key, row, source_core, source_runner, v11): row["patient_id"]
            for row in selected
        }
        for future in as_completed(futures):
            patient_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"COMPLETE {patient_id}", flush=True)
            except Exception as exc:
                failure = {"patient_id": patient_id, "error_type": type(exc).__name__, "error": str(exc)}
                failures.append(failure)
                print(f"FAILED {patient_id}: {type(exc).__name__}: {exc}", flush=True)
            with LOG_LOCK:
                write_json(FAILURE_PATH, failures)
                status(manifest)
    current = status(manifest)
    print(json.dumps({
        "complete": current["complete_patient_count"],
        "selected": len(selected),
        "completed_visits": current["completed_visit_count"],
        "target_visits": current["target_visit_count"],
        "failures": len(failures),
    }, ensure_ascii=False), flush=True)
    return 0 if not failures else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("status", "run"))
    parser.add_argument("--patient", action="append", default=[])
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument("--group", choices=("all", "first10", "new90"), default="all")
    parser.add_argument("--visit-limit", type=int)
    args = parser.parse_args()
    configure_group(args.group, args.visit_limit)
    manifest = read_json(MANIFEST_PATH)
    if args.mode == "status":
        print(json.dumps(status(manifest), ensure_ascii=False, indent=2))
        return 0
    selected_ids = list(args.patient)
    if not selected_ids and args.group == "first10":
        selected_ids = list(FIRST10_IDS)
    elif not selected_ids and args.group == "new90":
        selected_ids = [
            row["patient_id"] for row in manifest["patients"]
            if row["patient_id"] not in FIRST10_IDS
        ]
    return run(selected_ids, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
