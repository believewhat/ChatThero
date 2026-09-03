from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / "work"
BASE_PATH = (
    WORK
    / "implementation/experiments/patient_batch_300_v11_continuation_20260824/build_inputs.py"
)
OUTPUT = WORK / "patient_batch_300_v11_oldcode_inputs_20260827"
SEED = 520284505
EXTRA_MANIFESTS = (
    WORK / "patient_batch_300_v11_continuation_inputs_20260824/manifest.json",
    WORK / "patient_batch_1000_substance_no_tobacco_profiles_20260827_final2/manifest.json",
    WORK / "patient_batch_300_substance_no_tobacco_profiles_20260827/manifest.json",
)


def load_base() -> Any:
    spec = importlib.util.spec_from_file_location(
        "patient_batch300_v11_old_input_builder",
        BASE_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {BASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def manifest_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid exclusion manifest: {path}")
    return {
        row["patient_id"]
        for row in value.get("patients", [])
        if isinstance(row, dict)
        and isinstance(row.get("patient_id"), str)
        and row["patient_id"]
    }


def main() -> None:
    base = load_base()
    original_excluded_ids = base.excluded_ids

    base.OUTPUT = OUTPUT
    base.SPECS = OUTPUT / "specs"
    base.AUTHORITIES = OUTPUT / "patient_authorities"
    base.MANIFEST = OUTPUT / "manifest.json"
    base.PROFILES_JSONL = OUTPUT / "profiles_structured.jsonl"
    base.PLANS_JSONL = OUTPUT / "generation_plan.jsonl"
    base.RESERVE_JSONL = OUTPUT / "reserve_generation_plan.jsonl"
    base.SEED = SEED

    def all_excluded_ids() -> set[str]:
        result = set(original_excluded_ids())
        for path in EXTRA_MANIFESTS:
            result.update(manifest_ids(path))
        return result

    base.excluded_ids = all_excluded_ids
    base.main()

    manifest = json.loads(base.MANIFEST.read_text(encoding="utf-8"))
    manifest["schema_version"] = "chatthero.patient_batch300.v11_oldcode.manifest.v1"
    manifest["selection_seed"] = SEED
    manifest["max_workers"] = 30
    manifest["batch_label"] = "patient_batch_300_v11_oldcode_20260827"
    manifest["generation_code"] = {
        "source": "patient_batch_50_v1",
        "rephrase": "patient_batch_50_multi_agent_longitudinal_v11",
        "transport": "direct_openai_api_key",
        "azure": False,
    }
    base.write_json(base.MANIFEST, manifest)


if __name__ == "__main__":
    main()
