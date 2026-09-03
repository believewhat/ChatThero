from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE_RUNNER_PATH = (
    ROOT
    / "work/implementation/experiments/patient_batch_100_v11_restored_20260821/run_restored_v11.py"
)
INPUT_ROOT = ROOT / "work/patient_batch_300_v11_oldcode_inputs_20260827"
SOURCE_ROOT = ROOT / "work/patient_batch_300_v11_oldcode_source_outputs_20260827"
FINAL_ROOT = ROOT / "work/patient_batch_300_v11_oldcode_outputs_20260827"


def load_base_runner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "patient_batch300_v11_oldcode_base_runner",
        BASE_RUNNER_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {BASE_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.INPUT_ROOT = INPUT_ROOT
    module.MANIFEST_PATH = INPUT_ROOT / "manifest.json"
    module.AUTHORITY_ROOT = INPUT_ROOT / "patient_authorities"
    module.SOURCE_ROOT = SOURCE_ROOT
    module.LEGACY_FINAL_ROOT = FINAL_ROOT
    module.GROUP1_FINAL_ROOT = FINAL_ROOT
    module.GROUP2_FINAL_ROOT = FINAL_ROOT
    module.FIRST10_IDS = ()
    module.configure_group("all", None)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("status", "run"))
    parser.add_argument("--patient", action="append", default=[])
    parser.add_argument("--workers", type=int, default=30)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 30:
        raise RuntimeError("workers must be between 1 and 30")
    runner = load_base_runner()
    manifest = runner.read_json(runner.MANIFEST_PATH)
    if args.mode == "status":
        print(json.dumps(runner.status(manifest), ensure_ascii=False, indent=2))
        return 0
    return runner.run(list(args.patient), args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
