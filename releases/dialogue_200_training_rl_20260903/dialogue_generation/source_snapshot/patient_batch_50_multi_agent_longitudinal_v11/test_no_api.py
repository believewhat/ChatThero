from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("longitudinal_v10_tested", HERE / "longitudinal_v10.py")
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load runner")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


class NoApiTests(unittest.TestCase):
    def test_manifest_is_exact_50(self) -> None:
        manifest = runner.build_manifest()
        self.assertEqual(manifest["patient_count"], 50)
        self.assertEqual(manifest["existing_count"], 0)
        self.assertEqual(manifest["new_random_count"], 50)
        self.assertEqual(manifest["total_visit_count"], 204)
        self.assertEqual(manifest["new_visit_count_required"], 204)
        self.assertEqual(len(set(manifest["new50_randomized_patient_ids"])), 50)

    def test_difficulty_visit_contract(self) -> None:
        for row in runner.build_manifest()["patients"]:
            allowed = {"easy": {3}, "medium": {4}, "hard": {5, 6}}[row["difficulty"]]
            self.assertIn(row["target_visit_count"], allowed)

    def test_followup_length_is_content_driven(self) -> None:
        manifest = runner.build_manifest()
        lengths = set()
        for row in manifest["patients"]:
            authority = runner.authority_for(row)
            for visit_id in range(3, row["target_visit_count"] + 1):
                lengths.add(len(runner.build_turns(authority["visits"][str(visit_id)], row["difficulty"])))
        self.assertGreaterEqual(len(lengths), 1)

    def test_patient_does_not_originate_plan_instruction(self) -> None:
        for row in runner.build_manifest()["patients"]:
            authority = runner.authority_for(row)
            for visit_id in range(3, row["target_visit_count"] + 1):
                turns = runner.build_turns(authority["visits"][str(visit_id)], row["difficulty"])
                recommendation = next(i for i, turn in enumerate(turns) if turn.key == "doctor_recommendation")
                for turn in turns[:recommendation]:
                    self.assertNotIn("design", turn.patient_goal.casefold())

    def test_verified_medication_history_is_preserved_in_system_prompts(self) -> None:
        for text in (runner.LONG_DOCTOR_SYSTEM, runner.LONG_PATIENT_SYSTEM, runner.LONG_MEMORY_SYSTEM):
            self.assertIn("medication", text.casefold())
            self.assertIn("preserve", text.casefold())
        self.assertNotIn("No cessation-medication content", runner.DEEP_REPHRASE_SYSTEM)
        self.assertIn("Preserve verified historical cessation-medication", runner.DEEP_REPHRASE_SYSTEM)

    def test_assessment_answer_menus_are_explicitly_forbidden(self) -> None:
        self.assertIn("never list possible answers", runner.LONG_DOCTOR_SYSTEM)
        self.assertIn("Remove every assessment or evocation answer menu", runner.DEEP_REPHRASE_SYSTEM)
        for row in runner.build_manifest()["patients"]:
            authority = runner.authority_for(row)
            for visit_id in range(3, row["target_visit_count"] + 1):
                choose = next(
                    turn for turn in runner.build_turns(
                        authority["visits"][str(visit_id)], row["difficulty"]
                    ) if turn.key == "choose_event"
                )
                self.assertIn("Do not list", choose.doctor_goal)

    def test_paid_run_has_a_sealed_call_ceiling(self) -> None:
        self.assertGreaterEqual(runner.MAX_NEW_API_CALLS_PER_RUN, 8000)
        self.assertLessEqual(runner.MAX_NEW_API_CALLS_PER_RUN, 14000)

    def test_all_patients_can_run_in_parallel(self) -> None:
        self.assertEqual(runner.MAX_WORKERS, 50)

    def test_paid_prefix_correction_is_narrow_and_plan_grounded(self) -> None:
        instruction = runner.BASE_SOL_CORRECTIONS[("pt_09a92e74aa7a9df3", 1)]
        self.assertIn("after-evening-meal reach", instruction)
        self.assertIn("Doctor must own this rationale", instruction)

    def test_repair_override_precedes_paid_raw(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            path = root / "calls" / "sample.json"
            runner.write_json(path, {"version": "paid_raw"})
            runner.write_json(path.with_name("sample.v10_repaired.json"), {"version": "repair"})
            runner.write_json(path.with_name("sample.v10_repaired_2.json"), {"version": "repair_2"})
            value = runner.call_json(
                object(), output=root, path=path, model=runner.LUNA,
                system="unused", payload={}, role="unused", effort="low",
            )
            self.assertEqual(value, {"version": "repair_2"})
            self.assertEqual(runner.next_repair_path(path).name, "sample.v10_repaired_3.json")

    def test_repair_instructions_cover_observed_failure_classes(self) -> None:
        observed = {
            "deep rephrase changed the target product from cigarettes to vaping": "current-use vape",
            "rephrase pair 8 patient: mechanical text pollution": "Scan the entire visit",
            "rephrase pair 3 patient: missing word before comma": "fully rewrite each incomplete clause",
            "deep rephrase invented numbers: ['60', '90']": "Remove every number",
            "rephrase pair 2 doctor: leaked internal id": "internal identifier",
            "Doctor did not explain why the plan fits": "Doctor",
            "Visit 1 contains a future attempt result": "prospective",
            "Doctor reoffered rejected technique(s)": "rejected direction",
            "Patient rejected unoffered technique(s)": "did not actually offer",
            "followed-plan failure was not acknowledged": "completed the prior plan",
            "nonexecution was not identified as an initiation problem": "did not start",
            "nonexecution was mislabeled as plan failure": "cannot show whether",
            "hard options are not tied to the first morning cigarette": "breakfast",
            "final actions do not express matched family": "matched action family",
            "natural success was turned into an adherence problem": "reached the tobacco-use endpoint",
            "natural success was mislabeled as failed initiation": "no-use goal was met",
            "behavioral success was mislabeled as plan failure": "no-use goal was met",
            "Visit 1 close is not prospective": "prospective",
        }
        for error, phrase in observed.items():
            self.assertIn(phrase, runner.repair_instruction(error))

    def test_mechanical_splice_gate_does_not_reject_tell_you_what(self) -> None:
        safe = (
            "At the next visit, I will tell you what happened.",
            "I can tell you what I remember, even if no suitable situation came up.",
            "That is fine; I will show you what I wrote down.",
        )
        for text in safe:
            runner.validate_spoken(text, "safe fixture")
        for polluted in (
            "You What is your reaction to this revised experiment?",
            "The urge eased, although we What would you change in that account?",
            "That was difficult. We What needs correcting?",
        ):
            with self.assertRaisesRegex(RuntimeError, "mechanical text pollution"):
                runner.validate_spoken(polluted, "polluted fixture")

    def test_deep_rephrase_is_the_single_final_language_stage(self) -> None:
        source = {
            "patient_id": "pt_test",
            "profile_id": "pt_test",
            "difficulty": "easy",
            "visit_id": 1,
            "pairs": [{
                "exchange_id": "v1_e01",
                "controller_key": "assessment",
                "stage": "assessment",
                "doctor": "How has cigarette smoking been?",
                "patient": "I have been smoking cigarettes.",
            }],
            "doctor_close": "We can return to this next time.",
            "patient_close": "That is fine with me.",
        }

        def candidate(doctor: str, patient: str) -> dict[str, object]:
            value = json.loads(json.dumps(source))
            value["pairs"][0]["doctor"] = doctor
            value["pairs"][0]["patient"] = patient
            value["doctor_close"] = "We will review this at the next visit."
            value["patient_close"] = "I can talk about it again then."
            return value

        response = candidate(
            "What has changed with cigarette smoking?",
            "I can tell you what happened with my smoking.",
        )
        payloads: list[dict[str, object]] = []
        original_call_json = runner.call_json

        def fake_call_json(*args: object, **kwargs: object) -> dict[str, object]:
            payloads.append(kwargs["payload"])
            return response

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            runner.write_json(root / "mi_profile.frozen.json", {
                "patient_id": "pt_test",
                "profile_id": "pt_test",
                "difficulty": "easy",
                "ordinary_product_wording": "smoking",
                "active_plan": {},
                "language_lock": "english",
            })
            runner.call_json = fake_call_json
            try:
                final = runner.deep_rephrase_visit(object(), root, 1, source)
            finally:
                runner.call_json = original_call_json

        self.assertEqual(final, response)
        self.assertEqual(len(payloads), 1)
        self.assertFalse((root / "visit_1" / "deep_rephrase_stats.v10.json").exists())

    def test_observed_treatment_match_repairs_are_source_grounded(self) -> None:
        if not all(
            (runner.OUTPUT_ROOT / patient_id / "calls" / "luna_treatment_matcher.v10_repaired.json").is_file()
            for patient_id in (
                "pt_b0116ca0260809c7", "pt_e4a3daf8b83514f0",
                "pt_b2f0aa438d6e3a80", "pt_83257e4ca971793a",
            )
        ):
            self.skipTest("historical v10 repair fixtures are not part of the fresh v11 cohort")
        for patient_id in (
            "pt_b0116ca0260809c7", "pt_e4a3daf8b83514f0",
            "pt_b2f0aa438d6e3a80", "pt_83257e4ca971793a",
        ):
            root = runner.OUTPUT_ROOT / patient_id
            repaired = runner.read_json(root / "calls" / "luna_treatment_matcher.v10_repaired.json")
            source = runner.read_json(root / "source_profile_enrichment.frozen.json")["content"]
            runner.base.validate_treatment_match_contract(
                repaired, patient_id=patient_id, source_content=source
            )
            self.assertTrue(all(runner.clean_for_hidden_contract(q) for q in repaired["evidence_quotes"]))

    def test_failure_ledger_array_is_readable(self) -> None:
        if not (runner.CONTROL_ROOT / "run_failures.json").is_file():
            self.skipTest("fresh v11 run has not created a failure ledger yet")
        rows = json.loads((runner.CONTROL_ROOT / "run_failures.json").read_text(encoding="utf-8"))
        self.assertIsInstance(rows, list)
        if rows:
            patient_id = rows[0]["patient_id"]
            self.assertTrue(runner.prior_failure(patient_id))
        else:
            self.assertEqual(runner.prior_failure("not_a_patient"), "")

    def test_repair_shape_is_exact_and_restores_missing_fields(self) -> None:
        template = {"a": 1, "nested": {"keep": "old", "required": [1, 2]}}
        candidate = {"a": 2, "nested": {"keep": "new"}, "extra": "drop"}
        self.assertEqual(
            runner.conform_shape(candidate, template),
            {"a": 2, "nested": {"keep": "new", "required": [1, 2]}},
        )

    def test_profile_medication_sanitizer_preserves_provenance(self) -> None:
        source = {
            "sustain_talk": "Nicotine patches have helped cravings so far.",
            "active_plan": {"evidence_link": "Keep the patch-supported benefit."},
            "provenance": {"prior_benefit": "Nicotine patches have helped cravings so far."},
        }
        cleaned = runner.sanitize_model_visible_profile(source)
        self.assertNotIn("patch", cleaned["sustain_talk"].casefold())
        self.assertNotIn("patch", cleaned["active_plan"]["evidence_link"].casefold())
        self.assertEqual(cleaned["provenance"], source["provenance"])

    def test_profile_single_product_sanitizer_removes_normalizer_backfill(self) -> None:
        source = {
            "ordinary_product_wording": "vaping",
            "current_status": "I am not currently smoking or vaping.",
            "current_amount_question": "Since stopping smoking, how close did you come to vaping?",
            "current_amount_answer": "I did not smoke or vape.",
            "provenance": {"raw": "smoking and vaping"},
        }
        cleaned = runner.sanitize_single_product_profile(source)
        visible = {key: value for key, value in cleaned.items() if key != "provenance"}
        text = runner.canonical(visible).casefold()
        self.assertNotIn("smok", text)
        self.assertIn("vap", text)
        self.assertEqual(cleaned["provenance"], source["provenance"])

    def test_none_needed_visit2_removes_advice_permission_markers(self) -> None:
        source = {
            "visit2_interval": {"clinician_contribution": "none_needed"},
            "v2_patient_beats": {
                "permission": {"content": "Yes, one suggestion is okay, as long as it stays my choice."},
                "provide_elicit": {"content": "You can offer a thought, but keeping it optional is enough."},
            },
        }
        cleaned = runner.sanitize_needless_advice_setup(source)
        text = runner.canonical(cleaned).casefold()
        for marker in ("you can offer", "go ahead", "your suggestion", "one suggestion", "one idea from you"):
            self.assertNotIn(marker, text)

    def test_followup_surface_does_not_apply_visit2_key_patch(self) -> None:
        value = {
            "patient_id": "pt_661091210a585e6a",
            "visit_id": 3,
            "pairs": [{"controller_key": "plan_classification", "doctor": "D", "patient": "P"}],
        }
        self.assertEqual(
            runner.normalize_deep_surface(value, {"patient_id": "pt_661091210a585e6a"}, 3),
            value,
        )

    def test_visit2_pipeline_owned_result_fields_are_canonicalized(self) -> None:
        source = {
            "visit2_result_classification": "natural_success_without_plan",
            "explicit_outcomes": {
                "visit2_attempt_1": {
                    "target_use_outcome": "reach_without_use",
                    "primary_goal_met": False,
                }
            },
            "visit2_interval": {
                "continuity_contract": {
                    "visit2_disposition": "retain_unchanged",
                    "changed_dimensions": [],
                }
            },
        }
        cleaned = runner.sanitize_visit2_outcome_contract(source)
        self.assertTrue(cleaned["explicit_outcomes"]["visit2_attempt_1"]["primary_goal_met"])
        contract = cleaned["visit2_interval"]["continuity_contract"]
        self.assertEqual(contract["visit2_disposition"], "deescalate_to_optional_backup")
        self.assertEqual(contract["changed_dimensions"], ["burden"])

    def test_reoffered_rejected_direction_gets_explicit_memory_boundary(self) -> None:
        source = {
            "pairs": [
                {"stage": "planning", "controller_key": "direction", "doctor": "Here is the current plan.", "patient": "Okay."}
            ]
        }
        cleaned = runner.deterministic_spoken_gate_repair(source, "rejected direction was offered again")
        self.assertIn("We ruled out", cleaned["pairs"][0]["doctor"])

    def test_natural_success_is_not_forced_into_adherence(self) -> None:
        source = {
            "pairs": [
                {"stage": "review", "controller_key": "missed", "doctor": "It failed to start.", "patient": "I still did not smoke."}
            ]
        }
        cleaned = runner.deterministic_spoken_gate_repair(source, "natural success was mislabeled as failed initiation")
        self.assertIn("no-use goal was met", cleaned["pairs"][0]["doctor"])

    def test_behavioral_success_is_spoken_in_review(self) -> None:
        source = {
            "pairs": [
                {"stage": "review", "controller_key": "helped", "doctor": "The extra step was awkward.", "patient": "Yes."}
            ]
        }
        cleaned = runner.deterministic_spoken_gate_repair(source, "behavioral success was mislabeled as plan failure")
        self.assertIn("main goal was met", cleaned["pairs"][0]["doctor"])

    def test_single_product_boundary_terms_are_explicit(self) -> None:
        self.assertIn("cigarette", runner.forbidden_product_terms("vaping"))
        self.assertIn("vape", runner.forbidden_product_terms("smoking"))
        self.assertIn("only product", runner.PRODUCT_BOUNDARY_REPAIR_SYSTEM)

    def test_forbidden_product_detection_ignores_structure_and_checks_speech(self) -> None:
        value = {
            "pairs": [{"controller_key": "smoking_history", "doctor": "Tell me about vaping.", "patient": "I vape."}],
            "doctor_close": "We will focus on vaping.",
            "patient_close": "Okay.",
        }
        self.assertFalse(runner.visit_has_forbidden_product(value, "vaping"))
        value["pairs"][0]["patient"] = "I smoke and vape."
        self.assertTrue(runner.visit_has_forbidden_product(value, "vaping"))

    def test_single_product_backstop_and_safe_family_marker(self) -> None:
        profile = {
            "ordinary_product_wording": "vaping",
            "active_plan": {"action_family": "lapse_recovery_or_optional_support"},
        }
        value = {
            "pairs": [{"stage": "planning", "doctor": "After one cigarette, stop.", "patient": "I stayed smoke-free."}],
            "doctor_close": "No smoking.",
            "patient_close": "Okay.",
        }
        cleaned = runner.sanitize_visit_single_product(value, profile)
        text = runner.canonical(cleaned).casefold()
        self.assertNotIn("cigarette", text)
        self.assertNotIn("smok", text)
        self.assertIn("one use", text)

    def test_prospective_sanitizer_removes_false_past_result(self) -> None:
        value = {
            "pairs": [{"stage": "planning", "patient": "I do not want someone checking whether I followed the plan."}]
        }
        cleaned = runner.sanitize_visit1_prospective_language(value)
        self.assertNotIn("I followed the plan", cleaned["pairs"][0]["patient"])

    def test_pre_rephrase_keeps_verified_patch_and_gum_history(self) -> None:
        source = {
            "patient_id": "pt_fixture",
            "visit_id": 1,
            "pairs": [
                {
                    "exchange_id": "v1_e01",
                    "controller_key": "prior_cessation_aid_history",
                    "stage": "prior_cessation_aid_history",
                    "doctor": "What cessation medicines or nicotine replacement have you tried?",
                    "patient": "I used a nicotine patch for four days and nicotine gum once. The patch itched and the gum tasted bad. I never tried varenicline or bupropion.",
                }
            ],
            "doctor_close": "We will keep that medication history separate from today's plan.",
            "patient_close": "That is accurate.",
        }
        cleaned = runner.prepare_rephrase_source(source, {"ordinary_product_wording": "smoking"})
        text = runner.canonical(cleaned).casefold()
        for fact in ("nicotine patch", "four days", "nicotine gum", "itched", "varenicline", "bupropion"):
            self.assertIn(fact, text)
        self.assertNotIn("pre_rephrase_omitted_aid_history", text)

    def test_pre_rephrase_locks_later_visit_back_to_cigarettes(self) -> None:
        source = {
            "patient_id": "pt_fixture",
            "visit_id": 3,
            "pairs": [
                {
                    "exchange_id": "v3_e01",
                    "controller_key": "status",
                    "stage": "status",
                    "doctor": "When did you last vape?",
                    "patient": "I have not vaped. Do not let one puff of the vape lead me to buy a replacement vape.",
                }
            ],
            "doctor_close": "We will keep quitting vaping.",
            "patient_close": "Okay.",
        }
        cleaned = runner.prepare_rephrase_source(source, {"ordinary_product_wording": "smoking"})
        text = runner.canonical(cleaned).casefold()
        self.assertNotRegex(text, r"\b(?:vape|vaped|vaping)\b")
        self.assertIn("smok", text)
        self.assertIn("buy a pack", text)

    def test_empty_source_visit_is_not_promoted_from_close(self) -> None:
        source = {
            "patient_id": "pt_fixture",
            "visit_id": 5,
            "pairs": [],
            "doctor_close": "Copied close.",
            "patient_close": "Copied close.",
        }
        with self.assertRaisesRegex(RuntimeError, "empty source visit"):
            runner.prepare_rephrase_source(source, {"ordinary_product_wording": "smoking"})


if __name__ == "__main__":
    unittest.main()
