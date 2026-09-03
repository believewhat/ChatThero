from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("audit_all20_runtime", HERE / "rephrase_all_20_v8_2.py")
if spec is None or spec.loader is None:
    raise RuntimeError("could not load all-20 rephrase runtime")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def main() -> int:
    cohort = runtime.patient_ids()
    if len(cohort) != 20 or len(set(cohort)) != 20:
        raise RuntimeError("cohort mismatch")
    call_hashes: list[str] = []
    for patient_id in cohort:
        for visit_id in (1, 2):
            output = runtime.OUTPUT_ROOT / patient_id / f"visit_{visit_id}"
            final = runtime.read_json(output / f"visit_{visit_id}.rephrased_v8_2.json")
            source = runtime.read_json(
                runtime.SOURCE_ROOT / patient_id / f"visit_{visit_id}" / f"visit_{visit_id}.final.json"
            )
            source_shape = [
                (row["exchange_id"], row["controller_key"], row["stage"])
                for row in source["pairs"]
            ]
            final_shape = [
                (row["exchange_id"], row["controller_key"], row["stage"])
                for row in final["pairs"]
            ]
            if final_shape != source_shape:
                raise RuntimeError(f"{patient_id} v{visit_id}: structure mismatch")
            profile = runtime.profile_for(patient_id, visit_id)
            keys = tuple(row["controller_key"] for row in source["pairs"])
            runtime.generator.validate_final(
                copy.deepcopy(final), copy.deepcopy(source), profile, visit_id, keys
            )
            if (patient_id, visit_id) in set(runtime.critique.TARGETS):
                runtime.critique.validate_critique_logic(final, patient_id, visit_id)
            markdown = (output / f"visit_{visit_id}.md").read_text(encoding="utf-8")
            if markdown != runtime.generator.render(final):
                raise RuntimeError(f"{patient_id} v{visit_id}: markdown drift")
            rows = (output / "calls.jsonl").read_text(encoding="utf-8").splitlines()
            if len(rows) != 1:
                raise RuntimeError(f"{patient_id} v{visit_id}: call count mismatch")
            record = json.loads(rows[0])
            if not (
                record["model"] == "gpt-5.6-sol"
                and record["origin"] == "new_api_call"
                and record["automatic_retry"] is False
            ):
                raise RuntimeError(f"{patient_id} v{visit_id}: call provenance mismatch")
            call_hashes.append(record["response_sha256"])
    if len(call_hashes) != 40:
        raise RuntimeError("batch call count mismatch")
    manifest = runtime.read_json(runtime.OUTPUT_ROOT / "batch_manifest.json")
    if not (
        manifest["patient_count"] == 20
        and manifest["visit_count"] == 40
        and manifest["new_api_calls"] == 40
    ):
        raise RuntimeError("manifest mismatch")
    if (runtime.OUTPUT_ROOT / "failures.json").exists():
        raise RuntimeError("stale failures file")
    print("AUDIT_OK patients=20 visits=40 sol_calls=40 failures=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
