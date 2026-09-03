from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v6_generator", HERE / "generate_batch.py")
assert spec and spec.loader
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def profile() -> dict:
    return {
        "patient_id": "pt_x", "profile_id": "pt_x", "difficulty": "easy",
        "current_status": "I still smoke.", "rejected_directions": ["written log"],
        "explicit_outcomes": {"visit1_selected_event": {
            "plan_followed": "not_applicable", "target_use_outcome": "used",
            "primary_behavioral_goal": "understand one event", "primary_goal_met": "not_applicable",
            "burden_or_side_effect": "", "plain_fact": "I smoked during the wait.",
        }},
        "treatment_match_contract": {
            "primary_mechanism": "fatigue_or_forgetting",
            "primary_action_family": "simplify_or_prepare_earlier",
            "compatible_action_families": [
                "simplify_or_prepare_earlier", "change_immediate_sequence",
                "change_access_or_storage",
            ],
            "allowed_default_objects": ["bag"],
            "prohibited_default_objects": ["kettle", "water"],
            "evidence_quotes": ["one source fact", "another source fact"],
            "plain_reason": "Preparation is often remembered too late.",
            "must_preserve": "The wait must stay manageable.",
            "clinical_text_generated": False,
        },
    }


def memory() -> dict:
    return {
        "rejected_directions": ["written log"],
        "final_plan_snapshot": {
            "source_visit_id": 1,
            "rows": [
                {"patient": "I can put the cigarettes in the bag before I leave."},
                {"patient": "That sounds doable for the next wait."},
            ],
            "patient_close": "I will try it next time.",
        },
    }


def adaptation(classification: str = "implementation_failure") -> dict:
    followed = classification not in {"implementation_failure", "natural_success_without_plan"}
    met = classification in {"natural_success_without_plan", "effective_with_burden", "effective_and_acceptable"}
    burden = "It was annoying." if classification == "effective_with_burden" else "none"
    disposition = {
        "natural_success_without_plan": "deescalate_to_optional_backup",
        "implementation_failure": "move_preparation_earlier",
        "mechanism_failure": "change_access",
        "effective_with_burden": "remove_burdensome_component",
        "effective_and_acceptable": "retain_unchanged",
    }[classification]
    dimensions = {
        "natural_success_without_plan": ["action"],
        "implementation_failure": ["preparation"],
        "mechanism_failure": ["access"],
        "effective_with_burden": ["burden"],
        "effective_and_acceptable": [],
    }[classification]
    beats = {
        key: {"content": "I remember one ordinary moment.", "length_hint": "brief"}
        for key in g.visit_keys("easy", 2)
    }
    return {
        "patient_id": "pt_x", "profile_id": "pt_x", "difficulty": "easy",
        "v2_reporting_style": "one_proper_plus_forgotten_moments",
        "v2_clinician_input_response": "accept",
        "visit2_result_classification": classification,
        "explicit_outcomes": {
            "visit2_attempt_1": {
                "plan_followed": followed, "target_use_outcome": "no_use" if met else "used",
                "primary_behavioral_goal": "get through the wait without smoking",
                "primary_goal_met": met, "burden_or_side_effect": burden,
                "plain_fact": "I forgot to start." if not followed else "I followed it.",
            },
            "visit2_attempt_2": {
                "plan_followed": False, "target_use_outcome": "used",
                "primary_behavioral_goal": "get through the wait without smoking",
                "primary_goal_met": False, "burden_or_side_effect": "",
                "plain_fact": "I remembered too late.",
            },
        },
        "visit2_interval": {
            "duration": "About a week.", "ordinary_moments": "Several waits.",
            "clinician_contribution": "One directly related suggestion.",
            "continuity_contract": {
                "visit1_plan_patient_quotes": [
                    "I can put the cigarettes in the bag before I leave.",
                    "That sounds doable for the next wait.",
                ],
                "visit1_rejected_directions": ["written log"], "self_added_actions": [],
                "visit2_disposition": disposition, "changed_dimensions": dimensions,
                "continuity_explanation": "Preparation moves before the wait.",
                "one_main_plan_only": True,
            },
        },
        "active_plan": {
            "main_action": "Prepare before leaving.",
            "behavioral_endpoint": "Get through the wait without smoking.",
            "scope": "One wait.",
            "main_mechanism": "Move preparation earlier.",
            "action_family": (
                "change_access_or_storage"
                if classification == "mechanism_failure"
                else "simplify_or_prepare_earlier"
            ),
            "evidence_link": "Remembering happened too late during the wait.",
            "status": "accepted",
        },
        "v2_patient_beats": beats,
    }


class V6NoApiTests(unittest.TestCase):
    def validate(self, value: dict) -> dict:
        return g.validate_visit2_adaptation(
            value, profile=profile(), memory1=memory(),
            required_v2_keys=g.visit_keys("easy", 2), response_style="accept",
            reporting_style="one_proper_plus_forgotten_moments",
        )

    def test_controller_removed_manufactured_correction(self) -> None:
        self.assertIn("patient_elaboration", g.V1_KEYS)
        self.assertNotIn("patient_correction", g.V1_KEYS)
        self.assertIn("Never deliberately state a simple fact incorrectly", g.DOCTOR_SYSTEM)

    def test_dynamic_sustain_question_for_abstinence(self) -> None:
        self.assertEqual(g.most_reluctant_question({"current_status": "I stopped a year ago."}),
                         "What is hardest about maintaining your progress without turning it into a rigid routine?")
        self.assertEqual(g.most_reluctant_question({"current_status": "I still smoke."}),
                         "What part of that would be hardest to give up?")

    def test_final_plan_snapshot_is_exact_dialogue(self) -> None:
        final = {
            "pairs": [
                {"stage": "assessment", "patient": "old", "doctor": "old"},
                {"stage": "planning", "patient": "my plan words", "doctor": "doctor plan"},
                {"stage": "joint_choice", "patient": "my choice", "doctor": "summary"},
            ],
            "doctor_close": "close d", "patient_close": "close p",
        }
        snap = g.build_final_plan_snapshot(final, profile())
        self.assertEqual([row["patient"] for row in snap["rows"]], ["my plan words", "my choice"])
        self.assertFalse(snap["clinical_text_generated"])

    def test_valid_five_classifications(self) -> None:
        for classification in (
            "natural_success_without_plan",
            "implementation_failure", "mechanism_failure",
            "effective_with_burden", "effective_and_acceptable",
        ):
            self.assertEqual(self.validate(adaptation(classification))["visit2_result_classification"], classification)

    def test_ungrounded_visit1_plan_quote_is_mechanically_rebound(self) -> None:
        value = adaptation()
        value["visit2_interval"]["continuity_contract"]["visit1_plan_patient_quotes"][0] = "invented shelf step"
        result = self.validate(value)
        quotes = result["visit2_interval"]["continuity_contract"]["visit1_plan_patient_quotes"]
        self.assertNotIn("invented shelf step", quotes)
        corpus = "\n".join(
            [row["patient"] for row in memory()["final_plan_snapshot"]["rows"]]
            + [memory()["final_plan_snapshot"]["patient_close"]]
        )
        self.assertTrue(all(quote in corpus for quote in quotes))

    def test_effective_plan_cannot_be_forced_to_change(self) -> None:
        value = adaptation("effective_and_acceptable")
        contract = value["visit2_interval"]["continuity_contract"]
        contract["visit2_disposition"] = "change_action"
        contract["changed_dimensions"] = ["action"]
        with self.assertRaisesRegex(RuntimeError, "unnecessarily changed"):
            self.validate(value)

    def test_mechanism_failure_must_change_mechanism(self) -> None:
        value = adaptation("mechanism_failure")
        contract = value["visit2_interval"]["continuity_contract"]
        contract["visit2_disposition"] = "move_preparation_earlier"
        contract["changed_dimensions"] = ["preparation"]
        with self.assertRaisesRegex(RuntimeError, "did not change mechanism"):
            self.validate(value)

    def test_rejected_direction_drift_rejected(self) -> None:
        value = adaptation()
        value["visit2_interval"]["continuity_contract"]["visit1_rejected_directions"] = []
        with self.assertRaisesRegex(RuntimeError, "rejected directions drift"):
            self.validate(value)

    def test_self_added_action_requires_patient_disclosure(self) -> None:
        value = adaptation()
        value["visit2_interval"]["continuity_contract"]["self_added_actions"] = ["high shelf"]
        with self.assertRaisesRegex(RuntimeError, "was not disclosed"):
            self.validate(value)


if __name__ == "__main__":
    unittest.main()
