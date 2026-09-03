from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("v8_generator", HERE / "generate_batch.py")
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load v8 generator")
g = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g)


class V8NoApiTests(unittest.TestCase):
    def test_treatment_match_contract_binds_evidence_and_family(self) -> None:
        source = {
            "fact_1": "The cigarettes are usually within immediate reach beside the chair.",
            "fact_2": "Reaching happens before a deliberate decision during the evening pause.",
        }
        raw = {
            "patient_id": "pt_test", "profile_id": "pt_test",
            "primary_mechanism": "access_proximity",
            "evidence_quotes": [source["fact_1"], source["fact_2"]],
            "primary_action_family": "change_access_or_storage",
            "plain_reason": "Immediate access makes the first reach unusually easy.",
            "must_preserve": "The evening pause should remain a real break.",
            "allowed_default_objects": [],
        }
        contract = g.validate_treatment_match_contract(
            raw, patient_id="pt_test", source_content=source,
        )
        self.assertEqual(contract["primary_action_family"], "change_access_or_storage")
        self.assertIn("bag", contract["prohibited_default_objects"])

    def test_unsupported_generic_prop_is_rejected_in_treatment(self) -> None:
        profile = {
            "patient_id": "pt_test",
            "treatment_match_contract": {
                "compatible_action_families": ["change_immediate_sequence"],
                "prohibited_default_objects": ["kettle", "bag", "water"],
            },
            "active_plan": {"action_family": "change_immediate_sequence"},
        }
        pairs = [{
            "stage": "planning",
            "doctor": "Because this is the exact transition, turn on the kettle first.",
            "patient": "I could try that.",
        }]
        with self.assertRaisesRegex(RuntimeError, "unsupported generic treatment object"):
            g.validate_final_treatment_match(pairs, profile, 1)

    def test_medication_gate_uses_word_boundaries(self) -> None:
        g.assert_clean("The early details are patchy.", "ordinary speech")
        with self.assertRaises(RuntimeError):
            g.assert_clean("I used a nicotine patch.", "medication speech")

    def test_written_note_and_log_are_the_same_offered_technique(self) -> None:
        g.validate_rejection_sequence([
            {"doctor": "You could make one brief written note.",
             "patient": "No, I don't want a written log."},
        ], "pt_test")

    def test_defensive_absence_meta_is_removed_without_touching_facts(self) -> None:
        value = {
            "status": (
                "Patient is still not smoking. No cessation-medication content is present."
            ),
            "events": ["Kept walking and did not smoke."],
        }
        cleaned = g.remove_forbidden_absence_meta(value)
        self.assertEqual(cleaned["status"], "Patient is still not smoking.")
        self.assertEqual(cleaned["events"], value["events"])

    def test_reach_without_use_counts_as_meeting_no_use_endpoint(self) -> None:
        outcome = {
            "plan_started": False,
            "intermediate_steps_completed": False,
            "plan_followed": False,
            "target_use_outcome": "reach_without_use",
            "primary_behavioral_goal": "Get through the pause without using tobacco.",
            "primary_goal_met": True,
            "burden_or_side_effect": "None.",
            "plain_fact": "I kept going and did not use tobacco.",
        }
        self.assertEqual(g.classify_attempt(outcome), "natural_success_without_plan")

    def test_new_random_sample_has_twenty_unique_patients(self) -> None:
        sampled = g.sample_patients()
        self.assertEqual(len(sampled), 20)
        self.assertEqual(len(set(sampled)), 20)

    def test_history_distribution_is_not_a_fixed_origin_slot(self) -> None:
        assignments = [g.history_assignment(pid) for pid in sorted(g.sample_patients())]
        routes = [row[0] for row in assignments]
        archetypes = [row[1] for row in assignments]
        positions = [row[2] for row in assignments]
        self.assertEqual(routes.count("origin"), 6)
        self.assertEqual(archetypes.count("social_offer"), 2)
        self.assertEqual(set(positions), {"early", "middle", "late"})
        self.assertEqual(set(routes), set(g.HISTORY_ROUTE_KEYS))

    def test_each_visit_has_only_its_assigned_history_keys(self) -> None:
        all_history = {key for keys in g.HISTORY_ROUTE_KEYS.values() for key in keys}
        positions = set()
        for pid in g.sample_patients():
            difficulty = g.load_json(
                g.POOL_ROOT / pid / "source_provenance" / "patient_progress.json"
            )["difficulty"]
            keys = g.visit_keys(difficulty, 1, pid)
            route, _, _ = g.history_assignment(pid)
            assigned = set(g.HISTORY_ROUTE_KEYS[route])
            self.assertEqual(set(keys) & all_history, assigned)
            positions.add(min(keys.index(key) for key in assigned))
            self.assertGreaterEqual(len(keys), 38)
            self.assertLessEqual(len(keys), 45)
        self.assertGreaterEqual(len(positions), 3)

    def test_patient_cannot_reject_unoffered_technique(self) -> None:
        pairs = [{
            "doctor": "What would need to stay simple for this to fit?",
            "patient": "I don't want a timer or a phone alert.",
        }]
        with self.assertRaisesRegex(RuntimeError, "unoffered"):
            g.validate_rejection_sequence(pairs, "pt_test")

    def test_relevant_offered_option_can_be_rejected_once(self) -> None:
        pairs = [
            {
                "doctor": "One option is a timer; another is keeping water nearby.",
                "patient": "No, I don't want a timer. Water might be okay.",
            },
            {
                "doctor": "Okay, leave the timer out. What would make the water easy to reach?",
                "patient": "I could put the bottle by the door.",
            },
        ]
        g.validate_rejection_sequence(pairs, "pt_test")

    def test_doctor_cannot_reoffer_rejected_option(self) -> None:
        pairs = [
            {
                "doctor": "Would a written log help after lunch?",
                "patient": "No, I don't want a written log.",
            },
            {
                "doctor": "Let's try that written log for only one day.",
                "patient": "I already said no.",
            },
        ]
        with self.assertRaisesRegex(RuntimeError, "reoffered"):
            g.validate_rejection_sequence(pairs, "pt_test")

    def test_prompts_bind_agenda_and_patient_authorship(self) -> None:
        self.assertIn("concrete Patient agenda has priority", g.DOCTOR_SYSTEM)
        self.assertIn("never ask permission merely to repeat", g.PROFILE_ADAPTER_SYSTEM)
        self.assertIn("must not ask to offer a suggestion and then restate", g.SOL_SYSTEM)
        self.assertIn("Never spontaneously reject", g.PATIENT_SYSTEM)

    def test_patient_research_language_is_forbidden(self) -> None:
        forbidden = (
            "plan had never entered the sequence",
            "preparation happens earlier",
            "those are two moments, not a count",
            "considering the list did not mean",
        )
        for phrase in forbidden:
            self.assertIn(phrase, g.SOL_SYSTEM.casefold())

    def test_pt427_and_live_chat_requirements_are_bound(self) -> None:
        self.assertIn("pt_427574089b2dabc8", g.CASE_REQUIREMENTS)
        self.assertIn("what stopped it becoming another", g.CASE_REQUIREMENTS["pt_427574089b2dabc8"])
        self.assertIn("pt_e4176f4bc1d5d698", g.CASE_REQUIREMENTS)
        self.assertIn("daily online live chats", g.CASE_REQUIREMENTS["pt_e4176f4bc1d5d698"])

    def test_behavioral_endpoint_precedes_adherence(self) -> None:
        natural = {
            "plan_started": False,
            "plan_followed": False,
            "primary_goal_met": True,
            "burden_or_side_effect": "None.",
        }
        missed_start = {**natural, "primary_goal_met": False}
        partial_failure = {**natural, "plan_started": True, "primary_goal_met": False}
        self.assertEqual(g.classify_attempt(natural), "natural_success_without_plan")
        self.assertEqual(g.classify_attempt(missed_start), "implementation_failure")
        self.assertEqual(g.classify_attempt(partial_failure), "mechanism_failure")

    def test_pt661_endpoint_separates_steps_from_success(self) -> None:
        profile = {
            "patient_id": "pt_661091210a585e6a",
            "explicit_outcomes": {"visit1_selected_event": {"primary_behavioral_goal": "unused"}},
            "active_plan": {},
        }
        contract = g.plan_endpoint_contract(profile)
        self.assertEqual(contract["behavioral_endpoint"], "Reach breakfast without smoking.")
        self.assertEqual(contract["intermediate_steps"], ["Shower.", "Get dressed."])
        self.assertIn("started", contract["failure_definition"])

    def test_natural_success_and_endpoint_rules_are_in_all_agents(self) -> None:
        self.assertIn("natural_success_without_plan", g.PROFILE_ADAPTER_SYSTEM)
        self.assertIn("natural_success_without_plan", g.VISIT2_ADAPTER_SYSTEM)
        self.assertIn("natural_success_without_plan", g.SOL_SYSTEM)
        self.assertIn("Judge the behavioral endpoint before adherence", g.DOCTOR_SYSTEM)


if __name__ == "__main__":
    unittest.main()
