from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load("rephrase_v8_generator_test", HERE / "generate_batch.py")
preview = load("rephrase_v8_1_preview_test", HERE / "rephrase_critique_v8_1.py")


def visit(doctor: str, patient: str, stage: str = "review") -> dict:
    return {
        "pairs": [
            {
                "exchange_id": "v2_e01",
                "controller_key": "review",
                "stage": stage,
                "doctor": doctor,
                "patient": patient,
            }
        ],
        "doctor_close": "We'll review what happens.",
        "patient_close": "Okay, I'll see how it goes.",
    }


class RephraseCritiqueTests(unittest.TestCase):
    def test_all_user_critique_targets_are_registered(self) -> None:
        self.assertEqual(len(preview.TARGETS), 7)
        for target in preview.TARGETS:
            self.assertIn(target, generator.SOL_CORRECTION_INSTRUCTIONS)

    def test_sol_prompt_requires_event_ledger_and_partial_execution_evidence(self) -> None:
        prompt = generator.SOL_SYSTEM.casefold()
        self.assertIn("event ledger", prompt)
        self.assertIn("partial execution is evidence", prompt)
        self.assertIn("unknown context stays unknown", prompt)
        self.assertIn("feasibility as part of fit", prompt)

    def test_644_postprocessor_no_longer_injects_false_success(self) -> None:
        original = "You picked it up and vaped while finishing the cleanup."
        value = visit(original, "Yes, I vaped.")
        value.update(
            {
                "patient_id": "pt_644a6a3ee0122894",
                "profile_id": "pt_644a6a3ee0122894",
                "difficulty": "easy",
                "visit_id": 2,
            }
        )
        normalized = generator.normalize_sol_surface(
            value,
            {"patient_id": "pt_644a6a3ee0122894"},
            2,
        )
        self.assertEqual(normalized["pairs"][0]["doctor"], original)

    def test_644_validator_rejects_old_false_summary(self) -> None:
        bad = visit(
            "Putting the vape on the shelf made reaching less immediate, and you finished "
            "the cleanup without vaping even though you skipped the pause.",
            "Right.",
        )
        with self.assertRaises(RuntimeError):
            preview.validate_critique_logic(bad, "pt_644a6a3ee0122894", 2)

    def test_079_visit1_validator_rejects_invented_lapse(self) -> None:
        bad = visit("Since that lapse, what was the closest call?", "I did not smoke.")
        with self.assertRaises(RuntimeError):
            preview.validate_critique_logic(bad, "pt_079d0a90f299ac7c", 1)

    def test_156_validator_rejects_synonym_action(self) -> None:
        bad = visit(
            "You followed the step twice and still smoked.",
            "I'll fold one item next time.",
            stage="planning",
        )
        with self.assertRaises(RuntimeError):
            preview.validate_critique_logic(bad, "pt_1560e80a3837c907", 2)

    def test_d31_validator_rejects_erasing_partial_execution(self) -> None:
        bad = visit(
            "These moments can't show whether the full experiment would help.",
            "I read the headline and still smoked.",
        )
        with self.assertRaises(RuntimeError):
            preview.validate_critique_logic(bad, "pt_d31b9507bd36f5c9", 2)

    def test_e9ad_validator_rejects_more_puzzle_setup(self) -> None:
        bad = visit(
            "Set the puzzle out earlier because setup was the problem.",
            "I'll do one clue.",
            stage="planning",
        )
        with self.assertRaises(RuntimeError):
            preview.validate_critique_logic(bad, "pt_e9ad72aacc0f4bf7", 2)


if __name__ == "__main__":
    unittest.main()
