from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import diversity_audit  # noqa: E402


FIXTURE = ROOT / "fixtures" / "diversity_audit"


class DiversityAuditTests(unittest.TestCase):
    def test_fixture_covers_requested_dimensions(self) -> None:
        report = diversity_audit.build_report(
            FIXTURE / "manifest.json",
            FIXTURE / "outputs",
            shingle_n=5,
            threshold=1.0,
        )

        self.assertEqual(report["schema_version"], diversity_audit.REPORT_SCHEMA)
        self.assertFalse(report["runtime_gate"])
        self.assertEqual(report["completion"]["manifest_patient_count"], 4)
        self.assertEqual(report["completion"]["expected_visit_count"], 18)
        self.assertEqual(report["completion"]["frozen_final_count"], 2)
        self.assertEqual(report["completion"]["frozen_memory_count"], 2)
        self.assertEqual(
            report["visit_distribution"]["target_visit_count"]["counts_3_4_5_6_other"],
            {"3": 1, "4": 1, "5": 1, "6": 1, "other": 0},
        )
        self.assertEqual(report["profile_axes"]["readiness"]["patients_observed"], 4)
        self.assertEqual(report["energy_and_engagement"]["visit_energy"]["total_observations"], 18)
        self.assertEqual(
            report["treatment_diversity"]["categories"]["counts"],
            {"motivation_ambivalence": 1, "stimulus_control": 1},
        )
        self.assertEqual(
            report["smoking_trajectory"]["visit_states"]["counts"]["abstinent"],
            1,
        )
        self.assertEqual(
            report["smoking_trajectory"]["visit_states"]["counts"]["lapse_without_full_relapse"],
            1,
        )
        self.assertGreater(report["dialogue_behavior"]["aggregate"]["hesitation_rate"], 0)
        self.assertGreater(report["dialogue_behavior"]["aggregate"]["limited_acceptance_rate"], 0)
        self.assertEqual(report["language_similarity"]["comparison_count"], 1)
        self.assertEqual(report["language_similarity"]["near_duplicate_pair_count"], 1)
        self.assertEqual(len(report["language_similarity"]["cross_patient_exact_duplicate_transcripts"]), 1)
        self.assertTrue(report["language_similarity"]["repeated_doctor_turns"])
        self.assertTrue(report["language_similarity"]["repeated_doctor_questions"])
        self.assertTrue(report["language_similarity"]["repeated_patient_responses"])

    def test_cli_writes_both_reports_without_touching_artifacts(self) -> None:
        artifact = FIXTURE / "outputs" / "fixture_easy" / "visit_1.sol_final.frozen.json"
        before = artifact.read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            report_dir = Path(temporary)
            status = diversity_audit.main(
                [
                    "--manifest",
                    str(FIXTURE / "manifest.json"),
                    "--output-dir",
                    str(FIXTURE / "outputs"),
                    "--report-dir",
                    str(report_dir),
                ]
            )
            self.assertEqual(status, 0)
            json_report = report_dir / "diversity_report.json"
            markdown_report = report_dir / "diversity_report.md"
            self.assertTrue(json_report.is_file())
            self.assertTrue(markdown_report.is_file())
            parsed = json.loads(json_report.read_text(encoding="utf-8"))
            self.assertEqual(parsed["audit_mode"], "post_hoc_descriptive_only")
            self.assertIn("not a generation gate", markdown_report.read_text(encoding="utf-8"))
        self.assertEqual(artifact.read_bytes(), before)

    def test_empty_output_is_reported_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            report = diversity_audit.build_report(FIXTURE / "manifest.json", Path(temporary))
        self.assertEqual(report["completion"]["frozen_final_count"], 0)
        self.assertEqual(report["completion"]["paired_completion_rate"], 0.0)
        self.assertEqual(report["language_similarity"]["comparison_count"], 0)
        self.assertEqual(report["treatment_diversity"]["patients_with_structured_plans"], 0)

    def test_manifest_patient_map_shape_is_supported(self) -> None:
        manifest = {
            "patients": {
                "mapped_patient": {
                    "profile_id": "mapped_profile",
                    "difficulty": "medium",
                    "target_visits": 4,
                }
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            _, specs, warnings = diversity_audit.parse_manifest(path)
        self.assertFalse(warnings)
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].patient_id, "mapped_patient")
        self.assertEqual(specs[0].target_visits, 4)

    def test_runtime_assignment_is_reproduced_from_manifest_controls(self) -> None:
        _, specs, warnings = diversity_audit.parse_manifest(ROOT / "patient_manifest.placeholder.json")
        self.assertEqual(len(specs), 50)
        self.assertTrue(all(spec.difficulty in {"easy", "medium", "hard"} for spec in specs))
        self.assertTrue(all(spec.target_visits in {3, 4, 5, 6} for spec in specs))
        self.assertTrue(all(spec.assignment_source == "deterministic_manifest_control" for spec in specs))
        self.assertTrue(any("independently reproduced" in warning for warning in warnings))

    def test_profile_visit_candidate_schema_is_supported(self) -> None:
        manifest = {
            "profiles": [
                {
                    "patient_id": "candidate_patient",
                    "difficulty_assignment": {"difficulty": "hard", "visit_count": 5},
                    "profile_axes": {
                        "readiness_stage": "contemplation",
                        "resistance_type": "autonomy_protection",
                        "trajectory_type": "lapse_and_recovery",
                    },
                    "baseline_energy": {"score": 2, "label": "low"},
                    "baseline_engagement": {"score": 1, "label": "guarded"},
                    "visit_state_trajectory": [
                        {"visit_id": 1, "energy_label": "low", "engagement_label": "guarded"},
                        {"visit_id": 2, "energy_label": "very_low", "engagement_label": "hesitant"},
                        {"visit_id": 3, "energy_label": "low", "engagement_label": "mixed"},
                        {"visit_id": 4, "energy_label": "moderate", "engagement_label": "engaged"},
                        {"visit_id": 5, "energy_label": "high", "engagement_label": "highly_engaged"},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = diversity_audit.build_report(manifest_path, Path(temporary) / "outputs")
        self.assertEqual(report["completion"]["manifest_patient_count"], 1)
        self.assertEqual(report["completion"]["expected_visit_count"], 5)
        self.assertEqual(report["profile_axes"]["readiness"]["counts"], {"contemplation": 1})
        self.assertEqual(report["energy_and_engagement"]["baseline_energy"]["counts"], {"low": 1})
        self.assertEqual(report["energy_and_engagement"]["baseline_engagement"]["counts"], {"guarded": 1})
        self.assertEqual(report["energy_and_engagement"]["visit_energy"]["total_observations"], 5)
        self.assertEqual(report["energy_and_engagement"]["visit_engagement"]["total_observations"], 5)
        self.assertEqual(
            report["energy_and_engagement"]["energy_trajectory_shapes"]["counts"],
            {"oscillating": 1},
        )
        self.assertEqual(
            report["energy_and_engagement"]["engagement_trajectory_shapes"]["counts"],
            {"improving": 1},
        )

    def test_object_map_plan_container_is_supported(self) -> None:
        rows = diversity_audit._find_plan_lists(
            {"plans": {"mapped_plan": {"category_id": "coping_skill", "versions": {}}}}
        )
        self.assertEqual(rows[0][0]["plan_id"], "mapped_plan")
        self.assertEqual(rows[0][0]["category_id"], "coping_skill")


if __name__ == "__main__":
    unittest.main()
