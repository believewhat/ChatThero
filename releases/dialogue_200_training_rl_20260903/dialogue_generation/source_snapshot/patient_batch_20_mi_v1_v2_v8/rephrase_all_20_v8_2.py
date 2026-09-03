from __future__ import annotations

import copy
import importlib.util
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI


ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
HERE = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "work/patient_batch_20_mi_visit1_visit2_preview_v8_20260818"
OUTPUT_ROOT = ROOT / "work/patient_batch_20_rephrase_preview_v8_2_20260819"
MAX_WORKERS = 8

GENERAL_REREPHRASE_INSTRUCTION = (
    "Reapply the upgraded Sol rephrase contract to the entire visit. First reconstruct each episode's factual "
    "ledger: known or unknown setting, plan applicability, action not started/partly started/completed, tobacco "
    "outcome, behavioral endpoint, burden, and what happened next. Correct any Doctor reflection that conflicts "
    "with Patient speech. Unknown remains unknown. Partial execution is evidence. If a completed action missed the "
    "endpoint, do not call it a missed start; if the action worked, do not force an adjustment; if a plan repeatedly "
    "required setup that never happened in a low-energy context, treat feasibility as part of fit. Do not replace an "
    "ineffective action with a synonym, a longer duration, or the same action moved earlier. Preserve the established "
    "clinical facts, Patient-generated ideas, actual successful mechanisms, rejected directions, product wording, "
    "structure, and ordinary voice. If the existing visit already satisfies these rules, improve only spoken naturalness "
    "and preserve its treatment plan. Do not invent a new event, lapse, setting, attempt, use outcome, or technique."
)


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load("mi_v8_2_generator", HERE / "generate_batch.py")
critique = load("mi_v8_2_critique", HERE / "rephrase_critique_v8_1.py")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def patient_ids() -> list[str]:
    manifest = read_json(SOURCE_ROOT / "sample_manifest.json")
    values = manifest.get("sampled_patient_ids")
    if not isinstance(values, list) or len(values) != 20 or len(set(values)) != 20:
        raise RuntimeError("source sample manifest is not an exact 20-patient cohort")
    if any(not isinstance(value, str) or not (SOURCE_ROOT / value).is_dir() for value in values):
        raise RuntimeError("source cohort contains a missing patient")
    return values


def profile_for(patient_id: str, visit_id: int) -> dict[str, Any]:
    patient_root = SOURCE_ROOT / patient_id
    name = "mi_profile.visit1.frozen.json" if visit_id == 1 else "mi_profile.frozen.json"
    return read_json(patient_root / name)


def instruction_for(patient_id: str, visit_id: int) -> str:
    targeted = generator.SOL_CORRECTION_INSTRUCTIONS.get((patient_id, visit_id))
    if targeted:
        return GENERAL_REREPHRASE_INSTRUCTION + "\n\nPatient-specific correction:\n" + targeted
    return GENERAL_REREPHRASE_INSTRUCTION


def generate_one(key: str, patient_id: str, visit_id: int) -> dict[str, Any]:
    source_visit_root = SOURCE_ROOT / patient_id / f"visit_{visit_id}"
    output_visit_root = OUTPUT_ROOT / patient_id / f"visit_{visit_id}"
    calls_root = output_visit_root / "calls"
    calls_root.mkdir(parents=True, exist_ok=True)
    source_final = read_json(source_visit_root / f"visit_{visit_id}.final.json")
    source_raw = read_json(source_visit_root / f"visit_{visit_id}.multi_agent_raw.final.json")
    spoken_profile = read_json(source_visit_root / "visit_scoped_profile_projection.frozen.json")
    profile = profile_for(patient_id, visit_id)
    client = OpenAI(api_key=key, timeout=900, max_retries=0)
    try:
        response = generator.call_json(
            client,
            output=output_visit_root,
            path=calls_root / f"sol_visit_{visit_id}.full_rephrase_v8_2.json",
            model=generator.SOL,
            system=generator.SOL_CORRECTION_SYSTEM,
            payload={
                "rejected_rephrase": source_final,
                "source_multi_agent_visit": source_raw,
                "visit_scoped_profile": spoken_profile,
                "correction_instruction": instruction_for(patient_id, visit_id),
                "structure": [
                    [row["exchange_id"], row["controller_key"], row["stage"]]
                    for row in source_final["pairs"]
                ],
            },
            role=f"sol_visit_{visit_id}_full_cohort_rephrase_v8_2",
            effort="high",
        )
    finally:
        client.close()
    value = generator.normalize_sol_surface(generator.util.unwrap_visit(response), profile, visit_id)
    keys = tuple(row["controller_key"] for row in source_final["pairs"])
    value = generator.validate_final(value, copy.deepcopy(source_final), profile, visit_id, keys)
    if (patient_id, visit_id) in set(critique.TARGETS):
        critique.validate_critique_logic(value, patient_id, visit_id)
    generator.util.write_json(output_visit_root / f"visit_{visit_id}.rephrased_v8_2.json", value)
    (output_visit_root / f"visit_{visit_id}.md").write_text(generator.render(value), encoding="utf-8")
    return {
        "patient_id": patient_id,
        "visit_id": visit_id,
        "status": "complete",
        "new_api_calls": 1,
        "model": generator.SOL,
        "doctor_patient_regenerated": False,
        "profile_regenerated": False,
        "memory_regenerated": False,
    }


def write_delivery_indexes(results: list[dict[str, Any]], cohort: list[str]) -> None:
    stale = OUTPUT_ROOT / "failures.json"
    if stale.is_file():
        stale.unlink()
    root_lines = [
        "# Full 20-patient Sol rephrase v8.2 — Visit 1 and Visit 2",
        "",
        "All 40 visits were rephrased by the upgraded Sol agent. Doctor/Patient generation, profiles, and memories were not regenerated.",
        "",
    ]
    for patient_id in sorted(cohort):
        patient_root = OUTPUT_ROOT / patient_id
        (patient_root / "index.md").write_text(
            f"# {patient_id}\n\n- [Visit 1](visit_1/visit_1.md)\n- [Visit 2](visit_2/visit_2.md)\n",
            encoding="utf-8",
        )
        root_lines.extend(
            (
                f"## {patient_id}",
                "",
                f"- [Visit 1]({patient_id}/visit_1/visit_1.md)",
                f"- [Visit 2]({patient_id}/visit_2/visit_2.md)",
                "",
            )
        )
    (OUTPUT_ROOT / "index.md").write_text("\n".join(root_lines), encoding="utf-8")
    generator.util.write_json(
        OUTPUT_ROOT / "batch_manifest.json",
        {
            "schema_version": "chatthero.mi.full20.rephrase_only.v8_2",
            "source_root": str(SOURCE_ROOT),
            "output_root": str(OUTPUT_ROOT),
            "patient_ids": cohort,
            "patient_count": 20,
            "visit_count": 40,
            "new_api_calls": 40,
            "model": generator.SOL,
            "automatic_retry": False,
            "doctor_patient_regenerated": False,
            "profile_regenerated": False,
            "memory_regenerated": False,
            "results": sorted(results, key=lambda row: (row["patient_id"], row["visit_id"])),
        },
    )


def main() -> int:
    key = os.environ.pop("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY missing")
    cohort = patient_ids()
    if OUTPUT_ROOT.is_dir() and (OUTPUT_ROOT / "batch_manifest.json").is_file():
        existing = read_json(OUTPUT_ROOT / "batch_manifest.json")
        if existing.get("visit_count") == 40:
            print((OUTPUT_ROOT / "index.md").resolve(), flush=True)
            return 0
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = [(patient_id, visit_id) for patient_id in cohort for visit_id in (1, 2)]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str | int]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(generate_one, key, patient_id, visit_id): (patient_id, visit_id)
            for patient_id, visit_id in tasks
        }
        for future in as_completed(futures):
            patient_id, visit_id = futures[future]
            try:
                results.append(future.result())
                print(f"COMPLETE {patient_id} visit{visit_id}", flush=True)
            except Exception as exc:
                failures.append(
                    {
                        "patient_id": patient_id,
                        "visit_id": visit_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                print(f"FAILED {patient_id} visit{visit_id}: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        generator.util.write_json(
            OUTPUT_ROOT / "failures.json",
            {
                "complete_count": len(results),
                "failed_count": len(failures),
                "failures": failures,
                "automatic_retry": False,
            },
        )
        return 4
    if len(results) != 40:
        raise RuntimeError(f"expected 40 completed rephrases, got {len(results)}")
    write_delivery_indexes(results, cohort)
    print((OUTPUT_ROOT / "index.md").resolve(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
