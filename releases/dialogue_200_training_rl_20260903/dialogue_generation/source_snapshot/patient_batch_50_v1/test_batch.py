from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from core import PipelineError, call_roles, read_json, sha_file, sha_json
from patient_runner import _assemble_final, _private_packet, run_patient
from scheduler import build_plan, run_batch, validate_manifest, verify_ready_inputs


BRANCH = Path(__file__).resolve().parent
WORKSPACE = BRANCH.parents[3]


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        self.calls.append({"model": kwargs["model"], "payload": payload, "system": kwargs["messages"][0]["content"]})
        visit_id = int(payload.get("visit_id", payload.get("through_visit_id", 0)))
        request_schema = payload["request_schema_version"]
        if request_schema.endswith("assessment_request.v1"):
            value = {
                "pairs": [{"stage": "assessment", "doctor": "What happened?", "patient": f"Visit {visit_id} facts."}],
                "current_smoking_state": {"pattern": "patient supplied"},
                "withdrawal_functioning_safety": {},
                "reason_reviews": [],
                "prior_plan_trials": [],
                "new_or_changed_factors": [],
                "unresolved_questions": [],
                "tentative_formulation": {"patient_correction": "keep uncertainty"},
            }
        elif request_schema.endswith("complete_request.v1"):
            value = {
                "pairs": [
                    {"stage": "assessment", "doctor": "What happened?", "patient": f"Visit {visit_id} facts."},
                    {"stage": "plan", "doctor": "Here are concrete options.", "patient": "Only with these limits."},
                ],
                "doctor_close": "We will review the fit next time.",
                "clinical_state": {"active_plan_version_ids": [f"plan_v{visit_id}"]},
            }
        elif request_schema.endswith("sol_request.v1"):
            luna = payload["luna_complete_visit"]
            value = {"pairs": luna["pairs"], "doctor_close": luna["doctor_close"]}
        elif request_schema.endswith("memory_request.v1"):
            value = {
                "reasons": {"reason_1": {"reason_id": "reason_1", "detail": ["patient words"]}},
                "plans": {f"plan_{visit_id}": {"plan_id": f"plan_{visit_id}", "human_leaf": {"free": "shape"}}},
                "current_active_plan_version_ids": [f"plan_v{visit_id}"],
                "rejected_plan_version_ids": [],
                "unresolved_questions": [],
            }
        else:
            raise AssertionError(request_schema)
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
        )
        return response


def authority(patient_id: str, profile_id: str, visits: int = 6, marker: str = "A") -> dict:
    return {
        "schema_version": "chatthero.patient_batch.patient_authority.v1",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "profile": {
            "source_grounded_nicotine_facts": [f"nicotine-profile-{marker}"],
            "energy_and_communication": f"energy-{marker}",
        },
        "profile_axes_and_provenance": {"trajectory": f"trajectory-{marker}"},
        "energy_trajectory": {
            "1": "current-energy-visible-only-through-visit-seed",
            "2": "FUTURE_ENERGY_MUST_NOT_LEAK",
        },
        "clinical_boundaries": {"medication_treatment": "forbidden_history_only"},
        "visits": {
            str(index): {
                "visit_id": index,
                "source_smoking_facts": {
                    "nicotine_evidence": [f"clinical-nicotine-{marker}"],
                    "current_cigarette_status": None,
                    "provenance": "source_grounded",
                    "patient_private_until_disclosed": True,
                    "admission_basis": {"audit_source_profile_digest": "SECRET_FUTURE_HASH"},
                },
                "axes": {"primary_barrier": "stress", "trajectory_type": "FUTURE_COURSE_CONTROL"},
                "private_patient_interval": {"bounded_fact": f"{marker}-visit-{index}"},
                "patient_first_disclosure_order": ["bounded_fact"],
                "positive_treatment_options": [{"category_id": f"category_{marker}_{index}"}],
            }
            for index in range(1, visits + 1)
        },
    }


class PatientRunnerTests(unittest.TestCase):
    def test_distinct_profiles_produce_distinct_current_private_packets(self):
        packet_a = _private_packet(authority("patient_a", "profile_a", marker="A"), 1)
        packet_b = _private_packet(authority("patient_b", "profile_b", marker="B"), 1)
        self.assertNotEqual(packet_a, packet_b)
        self.assertIn("nicotine-profile-A", json.dumps(packet_a))
        self.assertIn("nicotine-profile-B", json.dumps(packet_b))
        self.assertNotIn("FUTURE_ENERGY_MUST_NOT_LEAK", json.dumps(packet_a))
        self.assertNotIn("SECRET_FUTURE_HASH", json.dumps(packet_a))
        self.assertNotIn("admission_basis", packet_a["source_smoking_facts"])
        self.assertNotIn("trajectory_type", packet_a["axes"])
        self.assertNotIn("FUTURE_COURSE_CONTROL", json.dumps(packet_a))
        self.assertNotIn("trajectory", packet_a["profile_axes_and_provenance"])

    def test_final_uses_only_sol_dialogue_without_luna_fallback(self):
        final = _assemble_final(
            patient_id="patient",
            profile_id="profile",
            visit_id=1,
            luna={"pairs": [{"doctor": "Luna text"}], "doctor_close": "Luna close", "clinical_state": {}},
            sol={},
        )
        self.assertIsNone(final["pairs"])
        self.assertIsNone(final["doctor_close"])

    def test_three_visit_full_chain_has_twelve_calls_and_one_sol_each_visit(self):
        with tempfile.TemporaryDirectory(dir=WORKSPACE) as temporary:
            root = Path(temporary)
            authority_path = root / "authority.json"
            authority_path.write_text(json.dumps(authority("patient_a", "profile_a")), encoding="utf-8")
            output = root / "out"
            client = FakeClient()
            result = run_patient(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                authority_path=authority_path,
                patient_id="patient_a",
                profile_id="profile_a",
                difficulty="easy",
                target_visits=3,
                output_dir=output,
                client=client,
                resume=False,
                verify_runtime=False,
            )
            self.assertEqual(result["expected_model_calls"], 12)
            self.assertEqual(len(client.calls), 12)
            rows = [json.loads(line) for line in (output / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(tuple(row["role"] for row in rows), call_roles(3))
            self.assertEqual(sum(row["role"].startswith("sol_") for row in rows), 3)
            for visit_id in range(1, 4):
                self.assertTrue((output / f"visit_{visit_id}.sol_final.commit.json").is_file())
                self.assertTrue((output / f"visit_{visit_id}.memory.commit.json").is_file())
            assessment_payload = client.calls[0]["payload"]
            private = assessment_payload["private_patient_authority_not_doctor_preknowledge"]
            self.assertEqual(private["patient_profile_authority"]["energy_and_communication"], "energy-A")
            self.assertNotIn("positive_treatment_options", private)
            self.assertNotIn("energy_trajectory", private)
            self.assertNotIn("FUTURE_ENERGY_MUST_NOT_LEAK", json.dumps(assessment_payload))

    def test_checkpoint_resume_skips_twelve_paid_calls(self):
        with tempfile.TemporaryDirectory(dir=WORKSPACE) as temporary:
            root = Path(temporary)
            authority_path = root / "authority.json"
            authority_path.write_text(json.dumps(authority("patient_b", "profile_b")), encoding="utf-8")
            output = root / "out"
            first = FakeClient()
            run_patient(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                authority_path=authority_path,
                patient_id="patient_b",
                profile_id="profile_b",
                difficulty="hard",
                target_visits=5,
                output_dir=output,
                client=first,
                resume=False,
                stop_after_visit=3,
                verify_runtime=False,
            )
            original_commit_sha = sha_file(output / "visit_3.memory.commit.json")
            second = FakeClient()
            result = run_patient(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                authority_path=authority_path,
                patient_id="patient_b",
                profile_id="profile_b",
                difficulty="hard",
                target_visits=5,
                output_dir=output,
                client=second,
                resume=True,
                verify_runtime=False,
            )
            self.assertEqual(len(first.calls), 12)
            self.assertEqual(len(second.calls), 8)
            self.assertEqual(result["expected_model_calls"], 20)
            self.assertEqual(original_commit_sha, sha_file(output / "visit_3.memory.commit.json"))

    def test_hard_six_visit_chain_has_twenty_four_calls(self):
        with tempfile.TemporaryDirectory(dir=WORKSPACE) as temporary:
            root = Path(temporary)
            authority_path = root / "authority.json"
            authority_path.write_text(json.dumps(authority("patient_six", "profile_six")), encoding="utf-8")
            client = FakeClient()
            result = run_patient(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                authority_path=authority_path,
                patient_id="patient_six",
                profile_id="profile_six",
                difficulty="hard",
                target_visits=6,
                output_dir=root / "out",
                client=client,
                resume=False,
                verify_runtime=False,
            )
            self.assertEqual(result["target_visits"], 6)
            self.assertEqual(result["expected_model_calls"], 24)
            self.assertEqual(len(client.calls), 24)
            self.assertEqual(sum(call["model"].endswith("sol") for call in client.calls), 6)

    def test_partial_paid_prefix_resumes_only_missing_stages(self):
        with tempfile.TemporaryDirectory(dir=WORKSPACE) as temporary:
            root = Path(temporary)
            authority_path = root / "authority.json"
            authority_path.write_text(json.dumps(authority("patient_c", "profile_c")), encoding="utf-8")
            output = root / "out"
            first = FakeClient()
            run_patient(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                authority_path=authority_path,
                patient_id="patient_c",
                profile_id="profile_c",
                difficulty="easy",
                target_visits=3,
                output_dir=output,
                client=first,
                resume=False,
                stop_after_visit=1,
                verify_runtime=False,
            )
            class StopAfterAssessment(FakeClient):
                def create(self, **kwargs):
                    if self.calls:
                        raise RuntimeError("simulated interruption")
                    return super().create(**kwargs)

            interrupted = StopAfterAssessment()
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_patient(
                    branch_root=BRANCH,
                    workspace_root=WORKSPACE,
                    authority_path=authority_path,
                    patient_id="patient_c",
                    profile_id="profile_c",
                    difficulty="easy",
                    target_visits=3,
                    output_dir=output,
                    client=interrupted,
                    resume=True,
                    verify_runtime=False,
                )
            before = (output / "call_005_luna_assessment_v2.json").read_bytes()
            second = FakeClient()
            result = run_patient(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                authority_path=authority_path,
                patient_id="patient_c",
                profile_id="profile_c",
                difficulty="easy",
                target_visits=3,
                output_dir=output,
                client=second,
                resume=True,
                verify_runtime=False,
            )
            self.assertEqual(result["expected_model_calls"], 12)
            self.assertEqual(len(second.calls), 7)
            self.assertEqual(before, (output / "call_005_luna_assessment_v2.json").read_bytes())


class SchedulerTests(unittest.TestCase):
    def _ready_manifest(self, root: Path) -> dict:
        rows = []
        for index in range(50):
            patient_id = f"patient_{index + 1:03d}"
            profile_id = f"profile_{index + 1:03d}"
            path = root / "authorities" / f"{patient_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(authority(patient_id, profile_id, marker=str(index))), encoding="utf-8")
            rows.append(
                {
                    "patient_id": patient_id,
                    "profile_id": profile_id,
                    "runnable": True,
                    "profile_features": {"difficulty_score": (index % 10) / 10},
                    "difficulty_override": ("easy", "medium", "hard")[index % 3],
                    "authority_binding": {
                        "path": path.relative_to(WORKSPACE).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": sha_file(path),
                    },
                }
            )
        return {
            "schema_version": "chatthero.patient_batch_50.manifest.v1",
            "status": "ready",
            "batch_id": "fake_batch_50",
            "seed": "fixed-test-seed",
            "difficulty_control": {
                "profile_weight": 0.7,
                "random_weight": 0.3,
                "easy_max": 0.34,
                "medium_max": 0.67,
                "hard_visit6_probability": 0.5,
            },
            "cost_assumptions": {
                "estimated_luna_call_usd": 0.027,
                "estimated_sol_call_usd": 0.285,
                "currency": "USD",
                "provenance": "test",
            },
            "patients": rows,
        }

    def test_plan_is_exact_deterministic_and_costed(self):
        placeholder = read_json(BRANCH / "patient_manifest.placeholder.json")
        first = build_plan(placeholder)
        second = build_plan(placeholder)
        self.assertEqual(first, second)
        self.assertEqual(first["patient_count"], 50)
        self.assertEqual(first["exact_total_model_calls"], first["exact_total_visits"] * 4)
        self.assertEqual(first["exact_luna_calls"], first["exact_total_visits"] * 3)
        self.assertEqual(first["exact_sol_calls"], first["exact_total_visits"])
        self.assertIsInstance(first["estimated_cost_usd"], float)

    def test_real_frozen_manifest_and_fifty_authorities_preflight(self):
        manifest_path = (
            WORKSPACE
            / "work"
            / "implementation"
            / "experiments"
            / "batch50_real_profile_manifest_v1"
            / "frozen_inputs"
            / "batch_manifest.json"
        )
        manifest = validate_manifest(read_json(manifest_path))
        plan = build_plan(manifest)
        authorities = verify_ready_inputs(manifest=manifest, plan=plan, workspace_root=WORKSPACE)
        self.assertEqual(len(authorities), 50)
        self.assertEqual(plan["difficulty_counts"], {"easy": 15, "medium": 20, "hard": 15})
        self.assertEqual(plan["target_visit_counts"], {"3": 15, "4": 20, "5": 11, "6": 4})
        self.assertEqual(plan["exact_total_visits"], 204)
        self.assertEqual(plan["exact_total_model_calls"], 816)
        self.assertEqual(plan["estimated_cost_usd"], 74.664)

    def test_max_ten_concurrent_patients_and_failure_isolation(self):
        with tempfile.TemporaryDirectory(dir=WORKSPACE) as temporary:
            root = Path(temporary)
            manifest = self._ready_manifest(root)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output = root / "output"
            guard = threading.Lock()
            active = 0
            maximum = 0

            def fake_worker(planned, authority_path, workspace_root, output_root, timeout):
                nonlocal active, maximum
                with guard:
                    active += 1
                    maximum = max(maximum, active)
                time.sleep(0.01)
                try:
                    if planned["patient_id"] == "patient_007":
                        return {"returncode": 7}
                    patient_output = output_root / "patients" / planned["patient_id"]
                    patient_output.mkdir(parents=True, exist_ok=True)
                    unsigned_chain = {
                        "patient_id": planned["patient_id"],
                        "profile_id": planned["profile_id"],
                        "target_visits": planned["target_visits"],
                        "expected_model_calls": planned["logical_model_calls"],
                    }
                    (patient_output / "patient_chain_manifest.json").write_text(
                        json.dumps({**unsigned_chain, "chain_sha256": sha_json(unsigned_chain)}), encoding="utf-8"
                    )
                    return {"returncode": 0}
                finally:
                    with guard:
                        active -= 1

            result = run_batch(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                manifest_path=manifest_path,
                output_root=output,
                max_concurrency=10,
                timeout=1,
                worker=fake_worker,
                verify_runtime=False,
            )
            self.assertLessEqual(maximum, 10)
            self.assertGreater(maximum, 1)
            self.assertEqual(result["counts"]["complete"], 49)
            self.assertEqual(result["counts"]["failed"], 1)

            def forbidden_worker(*args, **kwargs):
                raise AssertionError("completed or failed patient was automatically rerun")

            resumed = run_batch(
                branch_root=BRANCH,
                workspace_root=WORKSPACE,
                manifest_path=manifest_path,
                output_root=output,
                max_concurrency=10,
                timeout=1,
                worker=forbidden_worker,
                verify_runtime=False,
            )
            self.assertEqual(resumed["counts"]["complete"], 49)
            self.assertEqual(resumed["counts"]["failed"], 1)


if __name__ == "__main__":
    unittest.main()
