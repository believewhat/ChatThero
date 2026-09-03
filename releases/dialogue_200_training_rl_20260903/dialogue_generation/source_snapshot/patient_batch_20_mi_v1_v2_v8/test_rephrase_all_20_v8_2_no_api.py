from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rephrase_all_20_v8_2_test", HERE / "rephrase_all_20_v8_2.py")
if spec is None or spec.loader is None:
    raise RuntimeError("could not load all-20 rephrase module")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FullCohortRephraseTests(unittest.TestCase):
    def test_source_cohort_is_exactly_20_unique_patients(self) -> None:
        cohort = module.patient_ids()
        self.assertEqual(len(cohort), 20)
        self.assertEqual(len(set(cohort)), 20)

    def test_task_surface_is_40_visits(self) -> None:
        tasks = [(patient_id, visit_id) for patient_id in module.patient_ids() for visit_id in (1, 2)]
        self.assertEqual(len(tasks), 40)

    def test_all_targets_use_sol_only(self) -> None:
        self.assertEqual(module.generator.SOL, "gpt-5.6-sol")
        self.assertNotIn("gpt-5.6-luna", module.GENERAL_REREPHRASE_INSTRUCTION)

    def test_general_instruction_contains_new_logic_contract(self) -> None:
        instruction = module.GENERAL_REREPHRASE_INSTRUCTION.casefold()
        for phrase in (
            "unknown remains unknown",
            "partial execution is evidence",
            "feasibility as part of fit",
            "do not replace an ineffective action with a synonym",
        ):
            self.assertIn(phrase, instruction)

    def test_user_critique_targets_keep_specific_corrections(self) -> None:
        for patient_id, visit_id in module.critique.TARGETS:
            instruction = module.instruction_for(patient_id, visit_id)
            self.assertIn("Patient-specific correction", instruction)


if __name__ == "__main__":
    unittest.main()
