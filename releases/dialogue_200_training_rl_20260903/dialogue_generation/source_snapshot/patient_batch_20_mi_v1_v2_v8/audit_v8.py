from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("v8_generator", HERE / "generate_batch.py")
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load v8 generator")
g = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g)


def words(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z]+", text.casefold()) if len(token) >= 4}


def solution_signature(profile: dict) -> str:
    """Describe the actual action selected, independently of a cautious source label."""
    active = profile["active_plan"]
    text = " ".join(
        str(active.get(key, ""))
        for key in ("main_action", "main_mechanism", "evidence_link")
    ).casefold()
    if any(term in text for term in (
        "out of reach", "farther away", "across the room", "closed drawer",
        "change access", "less immediate", "put the vape", "put the tin",
    )):
        return "access_or_storage_change"
    if any(term in text for term in (
        "step away", "move somewhere quieter", "say i need a minute", "social moment",
        "decline", "rejoin",
    )):
        return "social_boundary_or_exit"
    if any(term in text for term in (
        "appointment wait", "public transport", "waiting area", "stay near transport",
        "watch the appointment desk",
    )):
        return "structured_uncertain_wait"
    if any(term in text for term in (
        "private pause", "private break", "keep the break", "preserve the break",
        "real pause",
    )):
        return "preserved_break_function"
    if any(term in text for term in (
        "prepare", "before starting", "before one", "before putting", "set it out",
        "have one short audio piece ready", "rehearse",
    )):
        return "earlier_preparation_or_cue"
    if any(term in text for term in (
        "audio", "puzzle", "pencil", "saved video", "news item", "read the headline",
        "one clue", "one mark",
    )):
        return "competing_or_meaningful_activity"
    if any(term in text for term in (
        "return to not smoking", "remain smoke-free", "stay quit", "lapse", "close urge",
    )):
        return "abstinence_or_lapse_protection"
    if any(term in text for term in (
        "continue", "next chore", "next step", "first move", "fold one", "put away one",
        "clear one", "start wiping", "keep moving",
    )):
        return "immediate_sequence_change"
    return "bounded_patient_experiment"


def main() -> int:
    errors: list[str] = []
    rows: list[dict] = []
    patients = sorted(g.sample_patients())
    if len(patients) != 20:
        errors.append("sample size is not twenty")
    route_counts: dict[str, int] = {}
    history_positions: set[int] = set()
    social_offer_histories = 0
    mechanism_counts: dict[str, int] = {}
    action_family_counts: dict[str, int] = {}
    solution_pattern_counts: dict[str, int] = {}
    default_object_patient_count = 0
    default_object_mentions = {item: 0 for item in g.RESTRICTED_DEFAULT_OBJECTS}
    for patient_id in patients:
        patient_root = g.OUTPUT_ROOT / patient_id
        try:
            status = g.load_json(patient_root / "patient_status.json")
            if status.get("status") != "complete":
                raise RuntimeError("patient status is not complete")
            profile1 = g.load_json(patient_root / "mi_profile.visit1.frozen.json")
            profile = g.load_json(patient_root / "mi_profile.frozen.json")
            visit1 = g.load_json(patient_root / "visit_1" / "visit_1.final.json")
            visit2 = g.load_json(patient_root / "visit_2" / "visit_2.final.json")
            memory1 = g.load_json(patient_root / "visit_1" / "visit_1.memory.json")
            memory2 = g.load_json(patient_root / "visit_2" / "visit_2.memory.json")
            treatment_contract = g.load_json(
                patient_root / "treatment_match_contract.frozen.json"
            )
            if (
                treatment_contract != profile1["treatment_match_contract"]
                or treatment_contract != profile["treatment_match_contract"]
            ):
                raise RuntimeError("frozen treatment-match contract drift")
            g.validate_profile_treatment_match(profile1, 1)
            g.validate_profile_treatment_match(profile, 2)
            for visit_id, final, visit_profile in (
                (1, visit1, profile1), (2, visit2, profile),
            ):
                raw = g.load_json(
                    patient_root / f"visit_{visit_id}" / f"visit_{visit_id}.multi_agent_raw.final.json"
                )
                keys = tuple(row["controller_key"] for row in final["pairs"])
                source = dict(raw)
                source["pairs"] = [
                    row for row in raw["pairs"] if row["controller_key"] in set(keys)
                ]
                g.validate_final(final, source, visit_profile, visit_id, keys)
            g.validate_prior_memory(memory1, profile1)
            if memory2.get("through_visit_id") != 2:
                raise RuntimeError("Visit 2 memory boundary missing")
            if memory2.get("rejected_directions") != profile["rejected_directions"]:
                raise RuntimeError("Visit 2 rejected-direction memory drift")

            route = profile1["history_route"]
            route_counts[route] = route_counts.get(route, 0) + 1
            assigned_history = set(g.HISTORY_ROUTE_KEYS[route])
            history_rows = [row for row in visit1["pairs"] if row["controller_key"] in assigned_history]
            if len(history_rows) != 2:
                raise RuntimeError("assigned history pair count changed")
            position = min(index for index, row in enumerate(visit1["pairs"], 1) if row in history_rows)
            history_positions.add(position)
            history_text = " ".join(row["doctor"] + " " + row["patient"] for row in history_rows).casefold()
            if any(marker in history_text for marker in ("offered me", "handed me", "gave me")):
                social_offer_histories += 1
                if profile1["history_archetype"] != "social_offer":
                    raise RuntimeError("social-offer origin leaked into another archetype")
            history_doctor_text = " ".join(row["doctor"] for row in history_rows).casefold()
            if route != "origin" and any(marker in history_doctor_text for marker in (
                "first time", "first cigarette", "first vape", "first used",
            )):
                raise RuntimeError("non-origin route asked first-use history")

            opening = " ".join(
                visit1["pairs"][index][speaker]
                for index in range(2) for speaker in ("doctor", "patient")
            ).casefold()
            agenda_tokens = words(profile1["patient_agenda"]["spoken_request"]) - {
                "want", "help", "today", "with", "that",
            }
            if len(agenda_tokens & words(opening)) < 2:
                raise RuntimeError("opening did not engage Patient agenda")

            contract = profile["visit2_interval"]["continuity_contract"]
            if not profile["allow_self_added_action"] and contract["self_added_actions"]:
                raise RuntimeError("unapproved self-added action")
            if profile["visit2_interval"]["clinician_contribution"].strip().casefold() == "none_needed":
                by_key = {row["controller_key"]: row for row in visit2["pairs"]}
                advice_setup = (
                    by_key["permission"]["doctor"] + " " + by_key["provide_elicit"]["doctor"]
                ).casefold()
                if any(marker in advice_setup for marker in (
                    "may i offer", "could i offer", "one suggestion", "can i suggest",
                )):
                    raise RuntimeError("Doctor manufactured advice after complete Patient idea")

            patient_text = " ".join(
                [row["patient"] for row in visit1["pairs"] + visit2["pairs"]]
                + [visit1["patient_close"], visit2["patient_close"]]
            ).casefold()
            analyst_patterns = (
                r"plan had .*entered .*sequence", r"preparation happens earlier",
                r"not a count of every urge", r"considering the list did not mean",
                r"implementation failure", r"mechanism failure", r"representative episode",
                r"i own this version", r"primary behavioral goal", r"retain, adjust",
            )
            if any(re.search(pattern, patient_text) for pattern in analyst_patterns):
                raise RuntimeError("Patient analyst language survived")
            scripted_two = (
                "i tried it twice", "two times were different enough", "two experiences",
                "two transitions were",
            )
            if any(phrase in visit2["pairs"][0]["patient"].casefold() for phrase in scripted_two):
                raise RuntimeError("Visit 2 opened as a two-attempt experiment")

            mechanism = treatment_contract["primary_mechanism"]
            family = profile["active_plan"]["action_family"]
            v1_family = profile1["active_plan"]["action_family"]
            mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1
            action_family_counts[family] = action_family_counts.get(family, 0) + 1
            signatures = {
                solution_signature(profile1), solution_signature(profile),
            }
            for signature in signatures:
                solution_pattern_counts[signature] = solution_pattern_counts.get(signature, 0) + 1
            plan_text = " ".join(
                row["doctor"] + " " + row["patient"]
                for final in (visit1, visit2)
                for row in final["pairs"]
                if row["stage"] in {"planning", "joint_choice"}
            ).casefold()
            patient_uses_default_object = False
            for item in g.RESTRICTED_DEFAULT_OBJECTS:
                count = len(re.findall(rf"(?<!\w){re.escape(item)}(?!\w)", plan_text))
                default_object_mentions[item] += count
                patient_uses_default_object |= count > 0
            default_object_patient_count += int(patient_uses_default_object)

            rows.append({
                "patient_id": patient_id,
                "difficulty": profile["difficulty"],
                "history_route": route,
                "history_archetype": profile1["history_archetype"],
                "history_start_exchange": position,
                "history_patient_summary": " / ".join(row["patient"] for row in history_rows),
                "visit1_exchanges": len(visit1["pairs"]),
                "visit2_exchanges": len(visit2["pairs"]),
                "visit2_result_classification": profile["visit2_result_classification"],
                "visit2_disposition": contract["visit2_disposition"],
                "clinician_contribution": profile["visit2_interval"]["clinician_contribution"],
                "rejected_directions": profile["rejected_directions"],
                "primary_mechanism": mechanism,
                "visit1_action_family": v1_family,
                "visit2_action_family": family,
                "solution_patterns": sorted(signatures),
                "allowed_default_objects": treatment_contract["allowed_default_objects"],
            })
        except Exception as exc:
            errors.append(f"{patient_id}: {type(exc).__name__}: {exc}")

    if route_counts != {"origin": 6, "progression": 6, "current_development": 4, "recent_only": 4}:
        errors.append(f"history route distribution drift: {route_counts}")
    if social_offer_histories > 2:
        errors.append(f"social-offer histories exceed two: {social_offer_histories}")
    if len(history_positions) < 3:
        errors.append(f"history positions are still fixed: {sorted(history_positions)}")
    if len(solution_pattern_counts) < 5:
        errors.append(f"actual treatment-pattern diversity is too low: {solution_pattern_counts}")
    if default_object_patient_count > 4:
        errors.append(
            f"generic kettle/bag/water plans affect too many patients: {default_object_patient_count}"
        )
    if sum(default_object_mentions.values()) > 30:
        errors.append(f"generic object repetition remains excessive: {default_object_mentions}")

    report = {
        "schema_version": "chatthero.random20.mi_v1_v2.audit.v8",
        "status": "GO" if not errors else "NO_GO",
        "patient_count": len(rows),
        "route_counts": route_counts,
        "history_positions": sorted(history_positions),
        "social_offer_history_count": social_offer_histories,
        "mechanism_counts": mechanism_counts,
        "action_family_counts": action_family_counts,
        "solution_pattern_counts": solution_pattern_counts,
        "default_object_patient_count": default_object_patient_count,
        "default_object_mentions": default_object_mentions,
        "errors": errors,
        "patients": rows,
    }
    g.util.write_json(g.OUTPUT_ROOT / "audit_v8.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 4


if __name__ == "__main__":
    raise SystemExit(main())
