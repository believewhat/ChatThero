from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("deep_rephrase_v9_test", HERE / "deep_rephrase_preview_v9.py")
if spec is None or spec.loader is None:
    raise RuntimeError("could not load v9 preview")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DeepRephraseTests(unittest.TestCase):
    def test_preview_has_five_high_signal_targets(self) -> None:
        self.assertEqual(len(module.TARGETS), 5)
        self.assertIn(("pt_ee3865f12209e469", 1), module.TARGETS)
        self.assertIn(("pt_d1cd94c09f574933", 2), module.TARGETS)

    def test_system_requires_material_rewrite_and_role_split(self) -> None:
        prompt = module.generator.DEEP_SOL_REPHRASE_SYSTEM.casefold()
        for phrase in (
            "at least 75% of patient turns",
            "patient does not label",
            "doctor owns clinical organization",
            "do not make the patient instantly produce",
        ):
            self.assertIn(phrase, prompt)

    def test_patient_analyst_phrases_are_explicitly_blocked(self) -> None:
        self.assertIn("those are the facts", module.PATIENT_ANALYST_PHRASES)
        self.assertIn("clear lapse", module.PATIENT_ANALYST_PHRASES)
        self.assertIn("completed try", module.PATIENT_ANALYST_PHRASES)

    def test_change_stats_distinguish_exact_and_material_change(self) -> None:
        source = {
            "pairs": [
                {"doctor": "What happened next?", "patient": "I smoked after work."},
                {"doctor": "What was hard?", "patient": "Starting felt awkward."},
            ]
        }
        value = {
            "pairs": [
                {"doctor": "And then?", "patient": "After work, I ended up having a cigarette."},
                {"doctor": "What got in the way?", "patient": "It felt strange to get started."},
            ]
        }
        stats = module.speech_change_stats(source, value)
        self.assertEqual(stats["patient"]["exact_changed"], 2)
        self.assertGreaterEqual(stats["patient"]["material_changed"], 1)

    def test_d463_instruction_assigns_recommendation_to_doctor(self) -> None:
        text = module.TARGETED_INSTRUCTIONS[("pt_d463cad6d0fa364d", 2)].casefold()
        self.assertIn("doctor recommends", text)
        self.assertIn("must not originate", text)


if __name__ == "__main__":
    unittest.main()
