from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from core import (
    ASSESSMENT_SCHEMA,
    COMPLETE_SCHEMA,
    LUNA_MODEL,
    MEMORY_SCHEMA,
    SOL_MODEL,
    PipelineError,
    atomic_write_json,
    call_log_rows,
    call_model,
    call_roles,
    final_identity,
    freeze_final,
    freeze_memory,
    load_completed_visit,
    make_client,
    memory_identity,
    read_json,
    sha_file,
    sha_json,
    validate_assessment,
    validate_authority,
    validate_complete,
    validate_sol,
    verify_code_lock,
    verify_file_is_code_locked,
    write_new,
    write_patient_chain,
)


ASSESSMENT_SYSTEM = r"""You are Luna conducting the assessment portion of one visit in a longitudinal smoking-treatment simulation. This is an offline one-shot batch task, not a live turn. In this single response, simulate the entire multi-exchange Doctor-and-Patient assessment and return one JSON object. Never stop after an opening question and never return an in-progress fragment.

The private patient packet is Patient authority, not Doctor preknowledge. Let the Patient disclose facts gradually before the Doctor names them. Invite uncertainty and correction. In Visit 1, make this a neutral true first meeting. Establish current smoking or abstinence naturally, withdrawal symptoms including craving, irritability, sleep, concentration and appetite, ordinary functioning, and prior NRT, varenicline or bupropion use/effects/adverse effects as history only. Reconstruct a concrete recent smoking, lapse or relapse chain: setting and cue, body/emotion, Patient meaning, access or offer, smoking action, immediate effect, what did not change, warnings, and any previously helpful coping. Explain lapse versus relapse in ordinary language when relevant.

In later visits, begin with what happened since the last visit. Review every active prior plan separately: whether its cue occurred, usable opportunities, exact steps done/not done, burden, target effects, unintended effects, smoking/lapse outcome and Patient appraisal. No opportunity is not failure; partial use is not a full trial; burden, confusion or non-use is not resistance. Never claim a proposed, rejected, superseded, paused or retired plan was tried.

Before any planning, ask in concrete ordinary language what sits underneath the current smoking episode or pressure. Formulate only from Patient-supported facts. Never plant trauma, low worth, childhood, repeated-message or diagnostic explanations. Assess relevant safety without turning the visit into a robotic checklist. Use brief specific empathy after real difficulty, effort, lapse or boundary-setting.

Do not propose treatment and do not ask the Patient what treatment they want during this assessment. End with a tentative plain-language formulation and Patient correction or confirmation in the same response. Return full Doctor/Patient pairs plus structured assessment fields useful to the next clinical call. Human-content containers may be lists or object maps. There is no word or exchange cap, content gate, repair or second pass."""


COMPLETE_SYSTEM = r"""You are Luna completing the same smoking-treatment visit after a Patient-first assessment. This is one offline batch call. Return the entire completed visit as one JSON object, with the assessment chronology followed by formulation, planning, objection, revision, limited acceptance when supported, and a natural close.

The treatment library and post-assessment trajectory packet are positive advisory guidance, never a blocking selector and never permission to invent Patient facts. You own the clinical choice after reading the assessment. Continue, materially adjust, replace, pause or leave unresolved according to Patient evidence and preferences. Preserve helpful parts. Describe poor fit as a reason to adjust treatment steps, not stop treatment or demand more effort.

When Patient evidence supports it, offer at least two substantial approaches that genuinely differ in mechanism and real-life context. Do not substitute slogans, self-talk lines, tiny actions or the same object/activity twice. For someone not ready to quit, use legitimate preparatory approaches without forcing abstinence. The Doctor proposes concrete options after explaining the formulation; do not ask the Patient to design treatment in advance.

Explain each plan in ordinary speech with purpose, cue, setting, people/materials, ordered steps, frequency/duration, fallback, poor-fit signs, outcome targets, review point and boundaries. Let the Patient make a real objection, materially revise the plan, then show only limited acceptance if supported. Do not manufacture agreement or sudden success. Explain professional terms with concrete examples. Never recommend medication or a nicotine product; prior use remains history only.

Preserve Patient facts, uncertainty, corrections, plan history, rejected proposals, outcomes and clinical state. Any clarifying question must include the Patient reply in this same one-shot response. Human-content containers may be lists or object maps. There is no word/exchange cap, clinical content gate, repair, retry or intermediate Sol."""


SOL_SYSTEM = r"""You are Sol, the one and only whole-visit rephrase editor after Luna completed the clinical work. Return the entire rephrased visit as one JSON object, not notes, a critique, diff, sample or excerpt.

Improve ordinary spoken language, emotional responsiveness and flow. Every retained Doctor turn should have a Patient response; merge repetitive questions or Doctor-only transitions when helpful. After real difficulty, effort, lapse or boundary-setting, use brief specific empathy rather than a repeated generic apology.

Do not reassess, choose treatment, repair clinical logic or add facts. Preserve every Patient fact, uncertainty, plan outcome, objection, material revision, limited acceptance, exact boundary and status. Never add a stronger proposal just to create an antecedent for an objection. Do not add medication/nicotine-product treatment, a diagnosis, trauma detail, low-worth explanation, disposal demand, forced quit commitment or sudden success. You may merge, split or locally reorder only while preserving meaning. There is no word/exchange cap, content gate, repair, retry or second Sol."""


MEMORY_SYSTEM = r"""You are Luna writing cumulative longitudinal memory only after the current Sol-edited final visit is frozen. In one offline response, return the entire cumulative memory through the current visit as one JSON object.

Use the supplied frozen final and prior memory. Preserve concrete reasons, Patient uncertainty/corrections, every plan family and historical version, proposals/rejections, material revisions, limited acceptance, exact steps, outcomes, burden and unresolved questions. Never overwrite historical steps; a materially changed plan gets a new version with a parent pointer. No opportunity, partial use, confusion or burden may become resistance or failure. Prior medication/nicotine-product information remains history only, never a treatment plan. Human descriptive leaves and ledgers may be lists or object maps. There is no word cap, content gate or repair pass."""


PRIVATE_ALLOWLIST = {
    "interval",
    "opening_state",
    "private_patient_interval",
    "prior_plan_outcomes",
    "patient_first_disclosure_order",
    "new_episode_chain",
    "current_smoking_state",
    "withdrawal_functioning_safety",
    "unknowns",
    "safety",
    "bounded_patient_facts",
    "source_smoking_facts",
    "axes",
    "energy_engagement",
    "gradual_disclosure",
    "patient_private_interval_outcomes",
    "prior_plan_review_slots",
    "rules",
}

POST_ASSESSMENT_ALLOWLIST = {
    "positive_treatment_options",
    "treatment_options",
    "plan_suggestions",
    "objection_revision_acceptance",
    "accepted_plan_ledger",
    "plan_trajectory_bindings",
    "updated_formulation",
    "end_state",
    "post_assessment_plan_guidance",
}


def _skills_payload(skills: dict[str, Any], visit_id: int, block: str) -> dict[str, Any]:
    if visit_id == 1:
        return {
            "schema_version": skills.get("schema_version"),
            "policy": skills.get("policy"),
            "skills": skills.get("skills"),
            "prompt_block": skills.get("prompt_blocks", {}).get(block)
            if isinstance(skills.get("prompt_blocks"), dict)
            else None,
        }
    blocks = skills.get("prompt_blocks")
    return {
        "schema_version": skills.get("schema_version"),
        "policy": skills.get("policy"),
        "shared_continuity_rules": skills.get("shared_continuity_rules"),
        "prompt_block": blocks.get(block) if isinstance(blocks, dict) else None,
    }


def _private_packet(authority: dict[str, Any], visit_id: int) -> dict[str, Any]:
    seed = authority["visits"][str(visit_id)]
    packet = {
        "provenance": "patient_private_authority_not_doctor_preknowledge",
        "visit_id": visit_id,
        "patient_profile_authority": authority.get("profile"),
        "profile_axes_and_provenance": authority.get("profile_axes_and_provenance"),
        "profile_axes": authority.get("profile_axes"),
        "axis_provenance": authority.get("axis_provenance"),
        "patient_private_boundary": authority.get("patient_private_boundary"),
        **{key: seed[key] for key in PRIVATE_ALLOWLIST if key in seed},
    }
    future_control_keys = {
        "trajectory",
        "trajectory_type",
        "trajectory_control",
        "visit_state_trajectory",
        "energy_trajectory",
        "future_trajectory",
    }
    for key in ("patient_profile_authority", "profile_axes_and_provenance", "profile_axes", "axis_provenance", "axes"):
        value = packet.get(key)
        if isinstance(value, dict):
            packet[key] = {name: item for name, item in value.items() if name not in future_control_keys}
    smoking_facts = packet.get("source_smoking_facts")
    if isinstance(smoking_facts, dict):
        packet["source_smoking_facts"] = {
            key: smoking_facts[key]
            for key in (
                "nicotine_evidence",
                "current_cigarette_status",
                "provenance",
                "patient_private_until_disclosed",
            )
            if key in smoking_facts
        }
    return packet


def _planning_packet(authority: dict[str, Any], visit_id: int) -> dict[str, Any]:
    seed = authority["visits"][str(visit_id)]
    return {
        "mode": "post_assessment_positive_advisory_only",
        **{key: seed[key] for key in POST_ASSESSMENT_ALLOWLIST if key in seed},
    }


def _advisory_library(library: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": library.get("schema_version"),
        "scope": library.get("scope"),
        "categories": library.get("categories"),
        "material_redesign_contract": library.get("material_redesign_contract"),
        "selection_mode": "positive_advisory_nonblocking_luna_owns_choice",
    }


def _identity_provenance(raw: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": "pipeline_owned_identity_envelope_not_clinical_repair",
        "raw_response_sha256": sha_json(raw),
        "injected_fields": sorted(fields),
    }


def _envelope(raw: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    # Only pipeline-owned identity fields are replaced; every clinical field remains byte-for-byte
    # equivalent at the JSON-value level to the model response.
    return {**raw, **fields, "pipeline_identity_provenance": _identity_provenance(raw, fields)}


def _assemble_final(
    *, patient_id: str, profile_id: str, visit_id: int, luna: dict[str, Any], sol: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": "chatthero.patient_batch.final_dialogue.v1",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "pairs": sol.get("pairs"),
        "doctor_close": sol.get("doctor_close"),
        "clinical_state": luna.get("clinical_state"),
        "luna_complete_content_sha256": sha_json(luna),
        "sol_rephrase_content_sha256": sha_json(sol),
    }


def _existing_call_response(
    *, output: Path, rows: list[dict[str, Any]], sequence: int, role: str
) -> dict[str, Any]:
    if sequence < 1 or sequence > len(rows):
        raise PipelineError(f"missing paid-call prefix row {sequence}")
    row = rows[sequence - 1]
    if (
        row.get("sequence") != sequence
        or row.get("role") != role
        or row.get("response_json_status") != "valid_object"
    ):
        raise PipelineError(f"paid-call prefix row {sequence} is not a reusable valid response")
    archive = output / f"call_{sequence:03d}_{role}.json"
    value = read_json(archive)
    if not isinstance(value, dict) or row.get("response_sha256") != sha_json(value):
        raise PipelineError(f"paid-call prefix archive {sequence} does not match its call log")
    return value


def _load_partial_final(
    *,
    output: Path,
    patient_id: str,
    profile_id: str,
    visit_id: int,
    final: dict[str, Any],
    prior_final: dict[str, Any] | None,
    prior_memory: dict[str, Any] | None,
    assessment: dict[str, Any],
    luna: dict[str, Any],
    sol: dict[str, Any],
    shared_hashes: dict[str, str],
    call_indices: list[int],
) -> dict[str, Any]:
    artifact_path = output / f"visit_{visit_id}.sol_final.frozen.json"
    if read_json(output / f"visit_{visit_id}.sol_final.json") != final:
        raise PipelineError(f"Visit {visit_id} partial final content mismatch")
    unsigned_artifact = {
        "schema_version": "chatthero.patient_batch.final_artifact.v1",
        "kind": "final_dialogue",
        "status": "frozen",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "prior_final": prior_final,
        "prior_memory": prior_memory,
        "assessment_sha256": sha_json(assessment),
        "luna_complete_sha256": sha_json(luna),
        "sol_response_sha256": sha_json(sol),
        "shared_hashes": shared_hashes,
        "call_indices": call_indices,
        "content": final,
    }
    expected_artifact = {**unsigned_artifact, "artifact_sha256": sha_json(unsigned_artifact)}
    if read_json(artifact_path) != expected_artifact:
        raise PipelineError(f"Visit {visit_id} partial final artifact mismatch")
    unsigned_commit = {
        "schema_version": "chatthero.patient_batch.commit.v1",
        "kind": "final_dialogue",
        "status": "frozen",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "prior_final": prior_final,
        "prior_memory": prior_memory,
        "assessment_sha256": sha_json(assessment),
        "luna_complete_sha256": sha_json(luna),
        "sol_response_sha256": sha_json(sol),
        "artifact_filename": artifact_path.name,
        "artifact_file_sha256": sha_file(artifact_path),
        "artifact_content_sha256": expected_artifact["artifact_sha256"],
        "final_content_sha256": sha_json(final),
        "shared_hashes": shared_hashes,
        "call_indices": call_indices,
    }
    expected_commit = {**unsigned_commit, "commit_sha256": sha_json(unsigned_commit)}
    if read_json(output / f"visit_{visit_id}.sol_final.commit.json") != expected_commit:
        raise PipelineError(f"Visit {visit_id} partial final commit mismatch")
    return expected_commit


def _run_visit(
    *,
    client: Any,
    output: Path,
    target_visits: int,
    patient_id: str,
    profile_id: str,
    visit_id: int,
    authority: dict[str, Any],
    library: dict[str, Any],
    visit1_skills: dict[str, Any],
    followup_skills: dict[str, Any],
    prior_final: dict[str, Any] | None,
    prior_final_identity: dict[str, Any] | None,
    prior_memory: dict[str, Any] | None,
    prior_memory_identity: dict[str, Any] | None,
    shared_hashes: dict[str, str],
    completed_stages: int = 0,
    existing_rows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    if completed_stages not in {0, 1, 2, 3}:
        raise PipelineError("partial visit stage count must be between 0 and 3")
    rows = existing_rows or []
    first_index = (visit_id - 1) * 4 + 1
    skills = visit1_skills if visit_id == 1 else followup_skills
    assessment_payload = {
            "request_schema_version": "chatthero.patient_batch.assessment_request.v1",
            "patient_id": patient_id,
            "profile_id": profile_id,
            "visit_id": visit_id,
            "visit_kind": "neutral_true_first_meeting" if visit_id == 1 else "longitudinal_followup",
            "prior_frozen_final": prior_final,
            "prior_cumulative_memory": prior_memory,
            "private_patient_authority_not_doctor_preknowledge": _private_packet(authority, visit_id),
            "clinical_boundaries": authority.get("clinical_boundaries"),
            "assessment_skills": _skills_payload(
                skills, visit_id, "luna_assessment" if visit_id == 1 else "luna_followup_assessment"
            ),
            "one_shot_response_contract": {
                "whole_finished_assessment_not_opening_only": True,
                "pairs": "list or object map of stage/doctor/patient rows",
                "clinical_fields": [
                    "current_smoking_state",
                    "withdrawal_functioning_safety",
                    "reason_reviews",
                    "prior_plan_trials",
                    "new_or_changed_factors",
                    "unresolved_questions",
                    "tentative_formulation",
                ],
                "identity_is_injected_by_pipeline": True,
                "length_limit": None,
            },
        }
    assessment_parents = {
            "prior_final_content_sha256": prior_final_identity.get("content_sha256") if prior_final_identity else None,
            "prior_final_commit_sha256": prior_final_identity.get("commit_sha256") if prior_final_identity else None,
            "prior_memory_content_sha256": prior_memory_identity.get("content_sha256") if prior_memory_identity else None,
            "prior_memory_commit_sha256": prior_memory_identity.get("commit_sha256") if prior_memory_identity else None,
            "authority_file_sha256": shared_hashes["authority_file_sha256"],
        }
    assessment_role = f"luna_assessment_v{visit_id}"
    assessment_raw = (
        _existing_call_response(output=output, rows=rows, sequence=first_index, role=assessment_role)
        if completed_stages >= 1
        else call_model(
            client, output=output, target_visits=target_visits, expected_sequence=first_index,
            role=assessment_role, model=LUNA_MODEL, system=ASSESSMENT_SYSTEM,
            payload=assessment_payload, parent_hashes=assessment_parents,
        )
    )
    assessment = _envelope(
        assessment_raw,
        {
            "schema_version": ASSESSMENT_SCHEMA,
            "patient_id": patient_id,
            "profile_id": profile_id,
            "visit_id": visit_id,
            "source_prior_final_sha256": prior_final_identity.get("content_sha256") if prior_final_identity else None,
            "source_memory_sha256": prior_memory_identity.get("content_sha256") if prior_memory_identity else None,
        },
    )
    errors = validate_assessment(
        assessment,
        patient_id=patient_id,
        profile_id=profile_id,
        visit_id=visit_id,
        prior_final_content_sha256=prior_final_identity.get("content_sha256") if prior_final_identity else None,
        prior_memory_content_sha256=prior_memory_identity.get("content_sha256") if prior_memory_identity else None,
    )
    if errors:
        raise PipelineError(f"Visit {visit_id} assessment identity failed: {errors}")
    assessment_path = output / f"visit_{visit_id}.assessment.json"
    if completed_stages >= 1:
        if read_json(assessment_path) != assessment:
            raise PipelineError(f"Visit {visit_id} resumed assessment differs from its paid response")
    else:
        write_new(assessment_path, assessment)

    luna_payload = {
            "request_schema_version": "chatthero.patient_batch.complete_request.v1",
            "patient_id": patient_id,
            "profile_id": profile_id,
            "visit_id": visit_id,
            "prior_cumulative_memory": prior_memory,
            "finalized_patient_first_assessment": assessment,
            "advisory_nonblocking_treatment_library": _advisory_library(library),
            "post_assessment_positive_trajectory_guidance": _planning_packet(authority, visit_id),
            "clinical_choice_owner": "Luna after Patient-supported assessment; unresolved is allowed",
            "completion_skills": _skills_payload(
                skills, visit_id, "luna_complete" if visit_id == 1 else "luna_complete_followup"
            ),
            "one_shot_response_contract": {
                "whole_finished_visit": True,
                "pairs": "list or object map of stage/doctor/patient rows",
                "doctor_close": "natural closing speech",
                "clinical_state": "structured state supporting cumulative memory",
                "identity_is_injected_by_pipeline": True,
                "length_limit": None,
            },
        }
    luna_parents = {
            "assessment_sha256": sha_json(assessment),
            "prior_memory_content_sha256": prior_memory_identity.get("content_sha256") if prior_memory_identity else None,
            "advisory_library_sha256": sha_json(library),
        }
    luna_role = f"luna_complete_v{visit_id}"
    luna_raw = (
        _existing_call_response(output=output, rows=rows, sequence=first_index + 1, role=luna_role)
        if completed_stages >= 2
        else call_model(
            client, output=output, target_visits=target_visits, expected_sequence=first_index + 1,
            role=luna_role, model=LUNA_MODEL, system=COMPLETE_SYSTEM,
            payload=luna_payload, parent_hashes=luna_parents,
        )
    )
    luna = _envelope(
        luna_raw,
        {
            "schema_version": COMPLETE_SCHEMA,
            "patient_id": patient_id,
            "profile_id": profile_id,
            "visit_id": visit_id,
        },
    )
    errors = validate_complete(luna, patient_id=patient_id, profile_id=profile_id, visit_id=visit_id)
    if errors:
        raise PipelineError(f"Visit {visit_id} Luna complete identity failed: {errors}")
    luna_path = output / f"visit_{visit_id}.luna_complete.json"
    if completed_stages >= 2:
        if read_json(luna_path) != luna:
            raise PipelineError(f"Visit {visit_id} resumed Luna completion differs from its paid response")
    else:
        write_new(luna_path, luna)

    sol_payload = {
            "request_schema_version": "chatthero.patient_batch.sol_request.v1",
            "patient_id": patient_id,
            "profile_id": profile_id,
            "visit_id": visit_id,
            "luna_complete_visit": luna,
            "one_shot_response_contract": {
                "entire_rephrased_visit_not_notes_or_diff": True,
                "pairs": "list or object map of stage/doctor/patient rows",
                "doctor_close": "string or natural JSON descriptive value",
                "identity_is_injected_by_pipeline": True,
                "length_limit": None,
            },
        }
    sol_parents = {
            "assessment_sha256": sha_json(assessment),
            "luna_complete_sha256": sha_json(luna),
            "prior_memory_content_sha256": prior_memory_identity.get("content_sha256") if prior_memory_identity else None,
        }
    sol_role = f"sol_whole_visit_rephrase_v{visit_id}"
    sol_raw = (
        _existing_call_response(output=output, rows=rows, sequence=first_index + 2, role=sol_role)
        if completed_stages >= 3
        else call_model(
            client, output=output, target_visits=target_visits, expected_sequence=first_index + 2,
            role=sol_role, model=SOL_MODEL, system=SOL_SYSTEM,
            payload=sol_payload, parent_hashes=sol_parents,
        )
    )
    sol = _envelope(sol_raw, {"patient_id": patient_id, "profile_id": profile_id, "visit_id": visit_id})
    errors = validate_sol(sol, patient_id=patient_id, profile_id=profile_id, visit_id=visit_id)
    if errors:
        raise PipelineError(f"Visit {visit_id} Sol identity failed: {errors}")
    sol_path = output / f"visit_{visit_id}.sol_response.json"
    if completed_stages >= 3:
        if read_json(sol_path) != sol:
            raise PipelineError(f"Visit {visit_id} resumed Sol response differs from its paid response")
    else:
        write_new(sol_path, sol)

    final = _assemble_final(
        patient_id=patient_id, profile_id=profile_id, visit_id=visit_id, luna=luna, sol=sol
    )
    if completed_stages >= 3:
        final_commit = _load_partial_final(
            output=output, patient_id=patient_id, profile_id=profile_id, visit_id=visit_id,
            final=final, prior_final=prior_final_identity, prior_memory=prior_memory_identity,
            assessment=assessment, luna=luna, sol=sol, shared_hashes=shared_hashes,
            call_indices=[first_index, first_index + 1, first_index + 2],
        )
    else:
        _, final_commit = freeze_final(
            output=output, patient_id=patient_id, profile_id=profile_id, visit_id=visit_id,
            final=final, prior_final=prior_final_identity, prior_memory=prior_memory_identity,
            assessment=assessment, luna_complete=luna, sol_response=sol,
            shared_hashes=shared_hashes, call_indices=[first_index, first_index + 1, first_index + 2],
        )
    current_final_identity = final_identity(
        patient_id, profile_id, visit_id, final, final_commit["commit_sha256"]
    )

    memory_raw = call_model(
        client,
        output=output,
        target_visits=target_visits,
        expected_sequence=first_index + 3,
        role=f"luna_postfinal_memory_v{visit_id}",
        model=LUNA_MODEL,
        system=MEMORY_SYSTEM,
        payload={
            "request_schema_version": "chatthero.patient_batch.memory_request.v1",
            "patient_id": patient_id,
            "profile_id": profile_id,
            "through_visit_id": visit_id,
            "current_frozen_final_content": final,
            "prior_cumulative_memory": prior_memory,
            "memory_skills": _skills_payload(
                followup_skills,
                visit_id,
                "luna_postfinal_memory_bootstrap" if visit_id == 1 else "luna_postfinal_memory_update",
            ),
            "one_shot_response_contract": {
                "whole_cumulative_memory": True,
                "preserve_historical_plan_versions": True,
                "human_leaves_may_be_list_or_object_map": True,
                "identity_is_injected_by_pipeline": True,
                "length_limit": None,
            },
        },
        parent_hashes={
            "source_final_content_sha256": current_final_identity["content_sha256"],
            "source_final_commit_sha256": current_final_identity["commit_sha256"],
            "parent_memory_content_sha256": prior_memory_identity.get("content_sha256") if prior_memory_identity else None,
            "parent_memory_commit_sha256": prior_memory_identity.get("commit_sha256") if prior_memory_identity else None,
        },
    )
    memory = _envelope(
        memory_raw,
        {
            "schema_version": MEMORY_SCHEMA,
            "patient_id": patient_id,
            "profile_id": profile_id,
            "through_visit_id": visit_id,
            "source_final": current_final_identity,
            "parent_memory": prior_memory_identity,
        },
    )
    _, memory_commit = freeze_memory(
        output=output,
        patient_id=patient_id,
        profile_id=profile_id,
        visit_id=visit_id,
        memory=memory,
        source_final=current_final_identity,
        parent_memory=prior_memory_identity,
        shared_hashes=shared_hashes,
        call_index=first_index + 3,
    )
    current_memory_identity = memory_identity(
        patient_id, profile_id, visit_id, memory, memory_commit["commit_sha256"]
    )
    checkpoint_unsigned = {
        "schema_version": "chatthero.patient_batch.visit_checkpoint.v1",
        "status": "committed",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "call_indices": [first_index, first_index + 1, first_index + 2, first_index + 3],
        "final_commit_sha256": final_commit["commit_sha256"],
        "memory_commit_sha256": memory_commit["commit_sha256"],
        "prior_final": prior_final_identity,
        "prior_memory": prior_memory_identity,
    }
    checkpoint = {**checkpoint_unsigned, "checkpoint_sha256": sha_json(checkpoint_unsigned)}
    write_new(output / f"visit_{visit_id}.checkpoint.json", checkpoint)
    atomic_write_json(
        output / "patient_progress.json",
        {
            "schema_version": "chatthero.patient_batch.patient_progress.v1",
            "status": "in_progress" if visit_id < target_visits else "visits_complete_pending_chain",
            "patient_id": patient_id,
            "profile_id": profile_id,
            "target_visits": target_visits,
            "completed_through_visit_id": visit_id,
            "logical_calls_completed": visit_id * 4,
            "latest_final": current_final_identity,
            "latest_memory": current_memory_identity,
        },
    )
    return final, current_final_identity, memory, current_memory_identity


def run_patient(
    *,
    branch_root: Path,
    workspace_root: Path,
    authority_path: Path,
    patient_id: str,
    profile_id: str,
    difficulty: str,
    target_visits: int,
    output_dir: Path,
    client: Any,
    resume: bool,
    stop_after_visit: int | None = None,
    verify_runtime: bool = True,
) -> dict[str, Any]:
    if difficulty not in {"easy", "medium", "hard"}:
        raise PipelineError("difficulty must be easy, medium, or hard")
    if target_visits not in {3, 4, 5, 6}:
        raise PipelineError("target visits must be 3, 4, 5, or 6")
    branch_root = branch_root.resolve()
    workspace_root = workspace_root.resolve()
    lock_path = branch_root / "code_lock.json"
    lock = verify_code_lock(branch_root, lock_path) if verify_runtime else None
    if not authority_path.resolve().is_relative_to(workspace_root):
        raise PipelineError("authority path escapes workspace")
    if lock is not None:
        verify_file_is_code_locked(branch_root, lock, authority_path)
    authority = validate_authority(
        read_json(authority_path), patient_id=patient_id, profile_id=profile_id, target_visits=target_visits
    )
    library_path = branch_root / "frozen_inputs" / "treatment_library.snapshot.json"
    visit1_skills_path = branch_root / "frozen_inputs" / "visit1_clinical_skills.json"
    followup_skills_path = branch_root / "frozen_inputs" / "followup_skills.json"
    library = read_json(library_path)
    visit1_skills = read_json(visit1_skills_path)
    followup_skills = read_json(followup_skills_path)
    if not all(isinstance(item, dict) for item in (library, visit1_skills, followup_skills)):
        raise PipelineError("frozen prompt inputs must be JSON objects")
    output = output_dir.resolve()
    if not output.is_relative_to(workspace_root):
        raise PipelineError("output path escapes workspace")
    if output.exists() and not resume:
        raise PipelineError("output exists; use --resume for checkpointed continuation")
    output.mkdir(parents=True, exist_ok=True)

    shared_hashes = {
        "code_lock_file_sha256": sha_file(lock_path) if lock_path.is_file() else "TEST_UNLOCKED_RUNTIME",
        "authority_file_sha256": sha_file(authority_path),
        "authority_content_sha256": sha_json(authority),
        "treatment_library_file_sha256": sha_file(library_path),
        "visit1_skills_file_sha256": sha_file(visit1_skills_path),
        "followup_skills_file_sha256": sha_file(followup_skills_path),
    }
    rows = call_log_rows(output)
    completed = len(rows) // 4
    partial_stages = len(rows) % 4
    if completed > target_visits:
        raise PipelineError("call log exceeds target visit count")
    expected_prefix = call_roles(target_visits)[: len(rows)]
    if tuple(row.get("role") for row in rows) != expected_prefix:
        raise PipelineError("existing call log role prefix mismatch")

    prior_final: dict[str, Any] | None = None
    prior_final_id: dict[str, Any] | None = None
    prior_memory: dict[str, Any] | None = None
    prior_memory_id: dict[str, Any] | None = None
    for visit_id in range(1, completed + 1):
        final, (_, final_commit), memory, (_, memory_commit) = load_completed_visit(
            output, patient_id=patient_id, profile_id=profile_id, visit_id=visit_id
        )
        loaded_final_id = final_identity(patient_id, profile_id, visit_id, final, final_commit["commit_sha256"])
        loaded_memory_id = memory_identity(patient_id, profile_id, visit_id, memory, memory_commit["commit_sha256"])
        checkpoint = read_json(output / f"visit_{visit_id}.checkpoint.json")
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("checkpoint_sha256")
            != sha_json({key: value for key, value in checkpoint.items() if key != "checkpoint_sha256"})
            or checkpoint.get("patient_id") != patient_id
            or checkpoint.get("profile_id") != profile_id
            or checkpoint.get("visit_id") != visit_id
            or checkpoint.get("final_commit_sha256") != final_commit.get("commit_sha256")
            or checkpoint.get("memory_commit_sha256") != memory_commit.get("commit_sha256")
        ):
            raise PipelineError(f"Visit {visit_id} checkpoint mismatch")
        if visit_id > 1 and (
            final_commit.get("prior_final") != prior_final_id
            or final_commit.get("prior_memory") != prior_memory_id
            or memory.get("parent_memory") != prior_memory_id
        ):
            raise PipelineError(f"Visit {visit_id} predecessor chain mismatch")
        if visit_id == 1 and (
            final_commit.get("prior_final") is not None
            or final_commit.get("prior_memory") is not None
            or memory.get("parent_memory") is not None
        ):
            raise PipelineError("Visit 1 predecessor must be null")
        prior_final, prior_final_id = final, loaded_final_id
        prior_memory, prior_memory_id = memory, loaded_memory_id

    last_to_run = target_visits if stop_after_visit is None else min(target_visits, stop_after_visit)
    if partial_stages and completed + 1 > last_to_run:
        raise PipelineError("stop-after-visit excludes the existing partial paid-call prefix")
    if partial_stages:
        visit_id = completed + 1
        prior_final, prior_final_id, prior_memory, prior_memory_id = _run_visit(
            client=client,
            output=output,
            target_visits=target_visits,
            patient_id=patient_id,
            profile_id=profile_id,
            visit_id=visit_id,
            authority=authority,
            library=library,
            visit1_skills=visit1_skills,
            followup_skills=followup_skills,
            prior_final=prior_final,
            prior_final_identity=prior_final_id,
            prior_memory=prior_memory,
            prior_memory_identity=prior_memory_id,
            shared_hashes=shared_hashes,
            completed_stages=partial_stages,
            existing_rows=rows,
        )
        completed += 1

    for visit_id in range(completed + 1, last_to_run + 1):
        prior_final, prior_final_id, prior_memory, prior_memory_id = _run_visit(
            client=client,
            output=output,
            target_visits=target_visits,
            patient_id=patient_id,
            profile_id=profile_id,
            visit_id=visit_id,
            authority=authority,
            library=library,
            visit1_skills=visit1_skills,
            followup_skills=followup_skills,
            prior_final=prior_final,
            prior_final_identity=prior_final_id,
            prior_memory=prior_memory,
            prior_memory_identity=prior_memory_id,
            shared_hashes=shared_hashes,
        )

    if last_to_run < target_visits:
        return {
            "status": "test_checkpoint_stop",
            "patient_id": patient_id,
            "completed_through_visit_id": last_to_run,
            "logical_calls_completed": last_to_run * 4,
        }
    chain = write_patient_chain(
        output=output,
        patient_id=patient_id,
        profile_id=profile_id,
        target_visits=target_visits,
        difficulty=difficulty,
        authority_sha256=shared_hashes["authority_content_sha256"],
        shared_hashes=shared_hashes,
    )
    atomic_write_json(
        output / "patient_progress.json",
        {
            "schema_version": "chatthero.patient_batch.patient_progress.v1",
            "status": "complete",
            "patient_id": patient_id,
            "profile_id": profile_id,
            "difficulty": difficulty,
            "target_visits": target_visits,
            "completed_through_visit_id": target_visits,
            "logical_calls_completed": target_visits * 4,
            "chain_sha256": chain["chain_sha256"],
        },
    )
    return chain


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one manifest-bound patient serially through 3-6 visits.")
    parser.add_argument("--workspace-root", required=True)
    parser.add_argument("--authority", required=True)
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--difficulty", required=True, choices=("easy", "medium", "hard"))
    parser.add_argument("--target-visits", required=True, type=int, choices=(3, 4, 5, 6))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    branch_root = Path(__file__).resolve().parent
    client = make_client(api_key, args.timeout)
    try:
        result = run_patient(
            branch_root=branch_root,
            workspace_root=Path(args.workspace_root),
            authority_path=Path(args.authority),
            patient_id=args.patient_id,
            profile_id=args.profile_id,
            difficulty=args.difficulty,
            target_visits=args.target_visits,
            output_dir=Path(args.output_dir),
            client=client,
            resume=args.resume,
        )
    except PipelineError as exc:
        raise SystemExit(str(exc)) from exc
    print(sha_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
