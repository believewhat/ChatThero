from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import generate_batch as g  # noqa: E402


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def unwrap(path: Path):
    value = load(path)
    return g.util.unwrap_visit(value)


def main() -> int:
    status = load(g.OUTPUT_ROOT / "batch_status.json")
    failures = {row["patient_id"]: row["error"] for row in status["failures"]}
    if len(sys.argv) > 1:
        requested = set(sys.argv[1:])
        failures = {key: value for key, value in failures.items() if key in requested}
    for patient_id, error in failures.items():
        root = g.OUTPUT_ROOT / patient_id
        print("\n===", patient_id, "===")
        print("ERROR:", error)
        profile_path = root / "mi_profile.visit1.frozen.json"
        if not profile_path.exists():
            adapter = root / "calls" / "luna_mi_profile_adapter.json"
            contract = root / "treatment_match_contract.frozen.json"
            print("PROFILE_MISSING", "adapter=", adapter.exists(), "contract=", contract.exists())
            if adapter.exists() and contract.exists():
                value = load(adapter)
                text = json.dumps(value, ensure_ascii=False).casefold()
                print("RESTRICTED_COUNTS", {item: text.count(item) for item in g.RESTRICTED_DEFAULT_OBJECTS})
            continue
        profile = load(profile_path)
        print("CONTRACT", profile["treatment_match_contract"]["primary_mechanism"],
              profile["active_plan"]["action_family"])
        print("ACTIVE", json.dumps(profile["active_plan"], ensure_ascii=False))
        sol = root / "visit_1" / "calls" / "sol_visit_1.json"
        if sol.exists():
            value = unwrap(sol)
            rows = value.get("pairs") or value.get("dialogue_pairs") or []
            plan_rows = [r for r in rows if r.get("stage") in {"planning", "joint_choice"}]
            plan_text = " ".join(str(r.get("doctor", "")) + " " + str(r.get("patient", "")) for r in plan_rows).casefold()
            doctor_text = " ".join(str(r.get("doctor", "")) for r in plan_rows).casefold()
            family = profile["active_plan"]["action_family"]
            print("FAMILY_MARKERS", [m for m in g.ACTION_FAMILY_MARKERS[family] if m in plan_text])
            rationale = (
                "because", "you said", "you've said", "you’ve said", "you mentioned",
                "what you described", "that fits", "the part that", "this targets",
                "the clearest", "tests that", "protecting",
            )
            print("RATIONALE_MARKERS", [m for m in rationale if m in doctor_text])
            print("PLAN_ROWS")
            for row in plan_rows:
                print(row.get("exchange_id"), row.get("controller_key"), "D:", row.get("doctor"))
                print("   P:", row.get("patient"))
            print("CLOSE", value.get("patient_close"))
        v2adapter = root / "calls" / "luna_visit2_continuity_adapter.json"
        if v2adapter.exists():
            value = load(v2adapter)
            print("V2_CONTRIB", value.get("visit2_interval", {}).get("clinician_contribution"))
            print("V2_CLASS", value.get("visit2_result_classification"))
            print("V2_BEATS")
            for key, beat in value.get("v2_patient_beats", {}).items():
                if key in {"outcome", "compare", "mechanism_gap", "elicit", "permission", "provide_elicit", "decision", "obstacle", "joint"}:
                    print(key, beat.get("content"))
        v2profile_path = root / "mi_profile.frozen.json"
        v2sol_path = root / "visit_2" / "calls" / "sol_visit_2.json"
        if v2profile_path.exists():
            v2profile = load(v2profile_path)
            print("V2_ACTIVE", json.dumps(v2profile.get("active_plan"), ensure_ascii=False))
        else:
            v2profile = None
        if v2sol_path.exists() and v2profile:
            value = unwrap(v2sol_path)
            rows = value.get("pairs") or value.get("dialogue_pairs") or []
            plan_rows = [r for r in rows if r.get("stage") in {"planning", "joint_choice"}]
            plan_text = " ".join(str(r.get("doctor", "")) + " " + str(r.get("patient", "")) for r in plan_rows).casefold()
            doctor_text = " ".join(str(r.get("doctor", "")) for r in plan_rows).casefold()
            family = v2profile["active_plan"]["action_family"]
            print("V2_FAMILY_MARKERS", [m for m in g.ACTION_FAMILY_MARKERS[family] if m in plan_text])
            print("V2_RATIONALE", [m for m in (
                "because", "you said", "you've said", "you’ve said", "you mentioned",
                "what you described", "that fits", "the part that", "this targets",
                "that tests", "tests that", "tests whether", "would test", "already helped",
                "the clearest", "protecting the", "keeps the familiar", "same ordinary task",
            ) if m in doctor_text])
            print("V2_PLAN_ROWS")
            for row in plan_rows:
                print(row.get("exchange_id"), row.get("controller_key"), "D:", row.get("doctor"))
                print("   P:", row.get("patient"))
            print("V2_CLOSE", value.get("patient_close"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
