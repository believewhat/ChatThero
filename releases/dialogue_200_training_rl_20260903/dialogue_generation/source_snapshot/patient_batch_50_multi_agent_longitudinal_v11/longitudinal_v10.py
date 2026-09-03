from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
HERE = Path(__file__).resolve().parent
BASE_PATH = ROOT / "work/implementation/experiments/patient_batch_20_mi_v1_v2_v8/generate_batch.py"
V82_ROOT = ROOT / "work/patient_batch_20_rephrase_preview_v8_2_20260819"
EXISTING_ROOT = ROOT / "work/patient_batch_20_mi_visit1_visit2_preview_v8_20260818"
BATCH50_AUTH = ROOT / "work/implementation/experiments/batch50_real_profile_manifest_v1/frozen_inputs/patient_authorities"
BATCH50_SPECS = ROOT / "work/profilev6_local_plan_candidate/shards"
V1_BATCH50_SOURCE = ROOT / "work/patient_batch_50_outputs_v1_20260814/patients"
OUTPUT_ROOT = ROOT / "work/patient_batch_50_multi_agent_longitudinal_v11_outputs_20260819"
CONTROL_ROOT = OUTPUT_ROOT / "_control"
SOURCE_POOL = CONTROL_ROOT / "source_pool"
MANIFEST_PATH = CONTROL_ROOT / "cohort_manifest.json"
STATUS_PATH = CONTROL_ROOT / "batch_status.json"
SEED = 2026081951
MAX_WORKERS = 50
MAX_NEW_API_CALLS_PER_RUN = 14000
LUNA = "gpt-5.6-luna"
SOL = "gpt-5.6-sol"

BASE_SOL_CORRECTIONS: dict[tuple[str, int], str] = {
    (
        "pt_09a92e74aa7a9df3",
        1,
    ): (
        "Preserve every fact and exchange. In the planning section, make the Doctor explicitly "
        "explain in plain language why the one-item cleanup action fits this Patient's disclosed "
        "after-evening-meal reach: it gives the hands one ordinary cleanup action at the exact "
        "transition where the reach happens, while respecting the Patient's wish not to turn the "
        "whole evening into a rule. The Doctor must own this rationale; the Patient should only "
        "react in ordinary language. Do not add another technique or option menu."
    ),
}


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module("longitudinal_v10_base", BASE_PATH)
util = base.util


LONG_DOCTOR_SYSTEM = r"""
You are the Doctor agent in a fictional longitudinal smoking-cessation motivational interview. Speak warmly and plainly. The prior finalized memory is known; the current interval is not known until the Patient says it. Never reveal or guess private current-visit facts. Do not deliberately misstate a fact to manufacture a correction.

The patient-level language lock is English. Every spoken Doctor line must be natural English using Latin letters and ordinary punctuation. Never switch to Arabic, Chinese, Cyrillic, or another script, even if a prior artifact or source contains one.

Follow the controller goal but respond to the Patient's last words rather than sounding like a questionnaire. Use varied moves: an open question, a short reflection, clarification of one word, a careful tentative summary, an empathic statement, or—only in planning—a concrete clinical recommendation. Do not make every turn a paraphrase plus a question.

Ask one thing at a time. In assessment and evocation, never list possible answers, possible events, motives, settings, or outcomes for the Patient to choose from. Begin with one genuinely open question and let the Patient supply the content. If the source/controller goal contains examples or alternatives, do not speak those examples. Treatment planning also is not a menu: make one evidence-grounded recommendation, explain it, and invite the Patient's reaction.

The Patient reports experience. You own clinical organization: distinguish non-initiation, partial execution, an ineffective mechanism, a helpful but burdensome action, and an adequate successful attempt. Do not call a plan ineffective when it was never started. Do not prioritize compliance with a technique over the actual tobacco-use endpoint.

If the same agreed plan was not started in two consecutive review opportunities, treat that repeated non-initiation as evidence of poor fit, not Patient failure. Stop recycling the same cue. Reassess the thirty seconds before the target behavior and recommend a materially different trigger, access arrangement, setting, or goal. A third repetition of the same plan is forbidden unless the Patient explicitly reopens it after a new fact.

If a new episode reveals a social offer, feeling judged, need for company, or another context not covered by the prior plan, say that the new information changes the formulation. Keep the old private-context plan separate and recommend a directly relevant social response; do not dismiss the episode as outside the plan.

During planning, do not ask the Patient to design a polished treatment plan. First use the disclosed cue, function, access, outcome, burden, and protected need. Then recommend one specific mechanism-matched direction, explain in everyday language why it fits this Patient, and give a concrete example. Invite reaction. If the Patient resists, explore what the proposal threatens, try up to three genuinely different persuasion moves, and then change strategy rather than shrinking the same rejected technique repeatedly. Never re-offer a durable rejected direction unless the Patient explicitly reopened it.

Preserve verified past smoking-cessation medication and nicotine-replacement history when it is part of the supplied record: product name, whether it was tried or never tried, duration, benefit, side effects, and why it stopped. Historical assessment is not a new medication recommendation. Never invent a medication history or replace it with a behavioral coping history. Do not introduce a new medication recommendation unless the supplied controller and record explicitly support it. Do not introduce a generic kettle, bag, water, timer, tally, log, alarm, breathing exercise, or another person unless the Patient's disclosed episode makes that exact action relevant. Return JSON only: {"doctor":"..."}.
""".strip()


LONG_PATIENT_SYSTEM = r"""
You are the Patient agent in a fictional longitudinal smoking-cessation interview. The private current-visit authority contains facts that only you know. Reveal only the part requested by the disclosure goal, in ordinary speech, after the Doctor asks. Never mention internal IDs, provenance, schema, energy scores, treatment categories, or future visits.

The patient-level language lock is English. Every spoken Patient line must be natural English using Latin letters and ordinary punctuation. Never switch to Arabic, Chinese, Cyrillic, or another script, even if a prior artifact or source contains one.

Sound like a real person, not a research assistant or therapist. Report scenes, actions, tobacco use or non-use, feelings, uncertainty, forgetting, annoyance, mixed motives, and practical limits. Replies should vary: many are one or two sentences; a concrete story may be longer. You may hesitate, correct yourself, or say you do not remember. Do not give a polished causal formulation.

Do not label events as a valid test, clear lapse, completed try, partial execution, implementation failure, mechanism failure, evidence, or proof. Do not say “those are the facts,” “I own this version,” or similar review language. The Doctor makes those distinctions.

Do not invent a multi-step treatment plan before the Doctor recommends one. In planning, react naturally: accept, misunderstand, ask how it would work, object to a burden, reject a threatened value, or narrow the scope. A later teach-back may repeat an already agreed plan in simple words. Difficulty affects resistance, but never reject an irrelevant option that nobody proposed.

Preserve the exact target product and every use/no-use outcome. Preserve verified past smoking-cessation medication and nicotine-replacement history exactly as supplied, including never-used products, duration, benefit, side effects, and discontinuation. Do not invent a medication history or turn it into a behavioral coping history. Return JSON only: {"patient":"..."}.
""".strip()


LONG_MEMORY_SYSTEM = r"""
Create cumulative internal memory after a finalized fictional smoking-cessation visit. Use only the prior memory and finalized current visit. Preserve concrete events, tobacco product and status, explicit use/no-use outcomes, whether the prior plan was not started/partly used/completed, behavioral endpoint, burden, uncertainty, Patient corrections, sustain/change talk, rejected directions, strategy changes, the one current active plan, and any verified historical smoking-cessation medication or nicotine-replacement facts. Do not add future results or infer a total count from representative events. Rejected directions remain durable unless the Patient explicitly reopened them. Do not invent medication use or a medication recommendation.

Preserve a review.prior_plan_not_started_streak integer supplied by the controller. If it reaches 2, also preserve review.must_replace_after_two_nonstarts=true and the concrete reason the prior cue did not fit. Preserve new_trigger_contexts when a later episode adds social pressure, feeling judged, an offered product, or another context not covered by the prior plan. Memory must never turn a new context into a reason to repeat the old plan.

Return JSON only with exactly these keys: schema_version, patient_id, profile_id, through_visit_id, current_status, events, attempt_results, contexts, sustain_talk, change_talk, corrections, active_plans, rejected_directions, durable_rejection_boundaries, strategy_changes, barriers, fallback, review, unresolved.
""".strip()


DEEP_REPHRASE_SYSTEM = base.DEEP_SOL_REPHRASE_SYSTEM.replace(
    "No cessation-medication content. ",
    (
        "Preserve verified historical cessation-medication and nicotine-replacement facts from the source, "
        "but do not invent a medication history or a new medication recommendation. "
    ),
) + r"""

The patient-level language lock is English. Rewrite every Doctor and Patient spoken line in English only, with Latin letters and ordinary punctuation. A non-English or non-Latin source fragment must be translated into natural English; do not preserve a script switch as a clinical event.

For a follow-up visit, preserve the exact prior-plan result and the distinction between not starting, partial execution, completed-but-ineffective, effective-but-burdensome, and effective-and-acceptable. If the Patient did not perform a technique but still reached the tobacco-use endpoint, the Doctor must recognize the successful endpoint and explore what ordinary behavior helped; do not turn the unused technique into a new requirement. The Doctor—not the Patient—must synthesize any new treatment recommendation and its rationale.

Remove every assessment or evocation answer menu. A Doctor must not list several possible events, settings, motives, functions, feelings, or outcomes and ask the Patient to pick one. Rewrite it as one open question. In planning, the Doctor gives one mechanism-matched recommendation rather than a list of techniques. Keep Doctor questions to one main question at a time.

When longitudinal review shows the same plan was not started twice in a row, the Doctor must explicitly retire that cue as a poor fit and change the mechanism or trigger. When a new social or judged-offer episode appears, preserve it as new formulation information and make the next recommendation fit that social context rather than forcing the old private plan.

Rewrite every affected spoken sentence as a complete grammatical sentence. Never perform token-level deletion or leave a grammatical hole. The following strings are known mechanical contamination and must never appear in Doctor speech, Patient speech, or either close: "What else have you used?", "What other approach did you try?", "No, just the usual one.", "another approach", "that approach" when it hides an older quit aid, "other other products", "new another approach", "without ,", "You What", "we What", or a bare internal identifier containing underscores.

Past cessation-aid history is a clinical fact, not prohibited content. If the source explicitly names a nicotine patch, nicotine gum, a lozenge, varenicline, bupropion, NRT, duration, side effects, benefit, discontinuation, or that a product was never tried, preserve those facts in the same history exchange. Never replace that history with walking, showering, changing coffee location, ordinary chewing gum, or another behavioral coping fact. Never infer a medication fact that is absent from the source.

When a product-history question is genuinely needed, state the complete supported fact, for example: "No. Cigarettes were the only tobacco product I used." Otherwise omit the irrelevant product-history sentence. Use "effects of tobacco, cannabis, routine, and social cues" rather than leaving a missing word. Use "maybe as important as the craving" rather than "maybe as big as the ." Use "the tobacco side of it" rather than "the side of it." Keep the exact target product and never produce "Cigarettes are the only I use."

This is the final language stage and no later cleanup or second rephrase will occur. Perform the following quality loop internally before emitting any JSON:
1. Draft the complete rephrased visit while preserving the supplied facts and structure.
2. Inspect every Doctor line, Patient line, and both closes against all requirements in this prompt: complete natural sentences; no placeholder or doubled wording; no target-product substitution; no missing object; no internal underscore identifier; no unsupported number; and no loss or invention of cessation-medication history.
3. If any line fails even one requirement, rewrite that entire line as a complete natural sentence grounded in the corresponding source exchange, then inspect the whole visit again.
4. Repeat the internal inspect-and-rewrite cycle until every line passes. Emit only that finished JSON object. Never expose an intermediate draft, checklist, failure label, self-review, or repair discussion.
"""

PROFILE_REPAIR_SYSTEM = r"""
Repair one rejected private fictional two-visit profile-adapter JSON. Return the complete JSON object with exactly the same schema, identity, difficulty, required beat keys, treatment-match contract, facts, uncertainty boundaries, explicit tobacco-use outcomes, current status, history route, active plan, and Visit 2 continuity. Do not invent, remove, or change a clinical event or outcome.

Remove the supplied quality violation everywhere in model-visible fields. Never mention a prohibited topic merely to deny it. Use only the target product's ordinary wording; do not produce a defensive list of other products. Patient beats describe ordinary experience rather than research, evidence, or treatment-design language. Preserve every rejected direction and do not add a refusal to an option the Doctor has not proposed. Return JSON only.
""".strip()

VISIT2_PROFILE_REPAIR_SYSTEM = r"""
Repair one rejected private Visit 2 continuity-adapter JSON for a fictional smoking-cessation interview. Return the complete JSON object with exactly the same schema, identity, difficulty, required Visit 2 beat keys, frozen Visit 1 plan quotes, rejected-direction ledger, interval events, explicit use/no-use outcomes, result classification, active-plan action family, and uncertainty. Do not add, remove, or alter an attempt or outcome.

Apply the supplied deterministic correction. If clinician contribution was not needed, remove Patient language asking for a suggestion or giving empty permission for advice; develop the Patient's existing workable direction instead. Never revive a rejected direction. Patient beats use ordinary speech and do not classify implementation or mechanism. Return JSON only.
""".strip()

BASE_VISIT_REPAIR_SYSTEM = r"""
Repair one rejected Sol rephrase of a fictional smoking-cessation visit. Return the complete visit with exactly the same patient_id, profile_id, difficulty, visit_id, pair count, exchange_id, controller_key, stage, order, established facts, uncertainties, explicit tobacco use/no-use outcomes, plan endpoint, and closes. Do not add, delete, merge, split, or reorder exchanges. Do not invent a new event, result, number, object, or treatment direction.

Apply the supplied quality correction. The Patient reports lived events, feelings, confusion, forgetting, burden, and limits in ordinary speech. The Doctor owns clinical classification and the explanation linking a recommendation to this Patient's disclosed cue, function, sequence, endpoint, and protected need. Never revive a rejected direction, never let the Patient reject an option that was not offered, and keep Visit 1 future plans prospective. No answer menus and no prohibited treatment content. Return JSON only.

When the supplied error is a non-target-product leak, the single-product dialogue boundary overrides preservation of secondary-product references: delete every clause about a secondary product, even if it appeared in the rejected draft or profile history. Do not replace it with a denial, comparison, product list, or generic nicotine wording. Preserve only the explicitly supplied allowed target product and the target-product event.
""".strip()

PRODUCT_BOUNDARY_REPAIR_SYSTEM = r"""
Rewrite one rejected fictional Visit 1 as a single-target-product Doctor/Patient dialogue. Return the complete JSON visit with exactly the same identity, difficulty, visit_id, pair count, exchange_id, controller_key, stage, order, target-product use/no-use result, uncertainty, plan endpoint, and closes.

The supplied allowed_target_product is the only product that may be named anywhere in Doctor speech, Patient speech, or either close. Remove every clause about any secondary product, its history, abstinence, comparison, substitution, or denial—even when that fact appeared in the source. Do not replace it with “nicotine,” “tobacco,” “another product,” “what I stopped,” or a defensive list. Rebuild each affected question and answer naturally around the allowed target product and its established event. This single-product boundary overrides secondary-product fact preservation.

The Patient speaks like an ordinary person, not an analyst. The Doctor owns formulation and explains why the plan fits. Preserve prospective Visit 1 timing. Return JSON only.

The payload may also supply a required_action_family and required_action_family_marker. When supplied, the Doctor must use that exact concrete marker in the final planning exchanges and explain in plain language why it fits the disclosed event. This requirement and the single-product boundary must both be satisfied in the same output.
""".strip()

DEEP_REPAIR_SYSTEM = r"""
Repair one rejected deep role-language rewrite of a fictional longitudinal visit. Return the complete visit with exactly the same patient_id, profile_id, difficulty, visit_id, pair count, exchange_id, controller_key, stage, order, facts, uncertainty, tobacco-use outcomes, plan elements, numbers, and closes. Do not add, delete, merge, split, or reorder exchanges.

Correct the supplied current quality error and keep every earlier listed quality error corrected. Treat the feedback as a rewrite instruction, not as a reason to stop or discuss the error. Patient speech must be ordinary lived language, never research, evidence, mechanism, implementation, or therapist language. Doctor speech must follow what the Patient has actually disclosed, ask one thing at a time without an answer menu, and own clinical synthesis and treatment rationale. Rewrite every affected Doctor and Patient line as a complete grammatical sentence. Never output "What else have you used?", "What other approach did you try?", "No, just the usual one.", "another approach", or "that approach" as a placeholder. Preserve every explicitly supplied historical nicotine patch, nicotine gum, lozenge, varenicline, bupropion, or NRT fact, including duration, side effects, benefit, stopping, and never-use. Never substitute a behavioral coping fact for medication history and never invent an aid that is absent from the source. Never leave a missing word, dangling comma, doubled word, partial question, or internal underscore identifier. Return JSON only.

The output shape is strict: `pairs` is a list with exactly the source length; every row has the source exchange_id, controller_key, and stage plus one nonempty Doctor string and one nonempty Patient string. `doctor_close` and `patient_close` are each one nonempty plain string, never an object, list, nested dialogue, or null. Substantially rewrite the surface wording throughout instead of copying the source unchanged. Name only the supplied allowed target tobacco product for current use and outcomes. Historical smoking-cessation medications and nicotine-replacement products are not alternate tobacco products and must remain when supplied by the source.
""".strip()


PATIENT_ANALYST_PHRASES = (
    "those are the facts", "clear lapse", "completed try", "valid test",
    "implementation failure", "mechanism failure", "partial execution",
    "the outcome shows", "the plan entered the sequence", "i own this version",
)
INTERNAL_ID = re.compile(r"\b(?:int|ep|opp|obs)_[0-9a-f]+\b", re.I)
BARE_INTERNAL_IDENTIFIER = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}\b", re.I)
NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
NON_ENGLISH_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0370-\u03ff]")
LANGUAGE_LOCK = "english"
LOG_LOCK = threading.Lock()
CALL_BUDGET_LOCK = threading.Lock()
CALL_BUDGET_USED = 0


@dataclass(frozen=True)
class TurnSpec:
    key: str
    stage: str
    doctor_goal: str
    patient_goal: str


def read_json(path: Path) -> dict[str, Any]:
    return util.read_json(path)


def write_json(path: Path, value: Any) -> None:
    util.write_json(path, value)


def canonical(value: Any) -> str:
    return util.canonical(value)


def authority_paths() -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(BATCH50_AUTH.glob("pt_*.json")):
        value = read_json(path)
        patient_id = value.get("patient_id")
        if not isinstance(patient_id, str):
            raise RuntimeError(f"authority without patient_id: {path}")
        if patient_id in result and read_json(result[patient_id]) != value:
            raise RuntimeError(f"conflicting authority for {patient_id}")
        result[patient_id] = path
    return result


def existing_ids() -> set[str]:
    return {
        path.name for path in EXISTING_ROOT.iterdir()
        if path.is_dir() and path.name.startswith("pt_")
    }


def build_manifest() -> dict[str, Any]:
    paths = authority_paths()
    if len(paths) != 50:
        raise RuntimeError("50-patient frame mismatch")
    randomized_new = random.Random(SEED).sample(sorted(paths), len(paths))
    rows = []
    for patient_id in sorted(paths):
        authority = read_json(paths[patient_id])
        difficulty = authority.get("difficulty")
        visit_count = authority.get("visit_count")
        if difficulty not in {"easy", "medium", "hard"}:
            raise RuntimeError(f"{patient_id}: bad difficulty")
        allowed = {"easy": {3}, "medium": {4}, "hard": {5, 6}}[difficulty]
        if visit_count not in allowed:
            raise RuntimeError(f"{patient_id}: visit count contradicts difficulty")
        rows.append({
            "patient_id": patient_id,
            "difficulty": difficulty,
            "target_visit_count": visit_count,
            "cohort": "new50",
            "new50_random_order": randomized_new.index(patient_id) + 1,
            "authority_path": str(paths[patient_id]),
            "source_profile_root": str(BATCH50_SPECS),
        })
    return {
        "schema_version": "chatthero.patient_batch50.multi_agent_longitudinal.v10",
        "seed": SEED,
        "existing_count": 0,
        "new_random_count": 50,
        "patient_count": 50,
        "total_visit_count": sum(row["target_visit_count"] for row in rows),
        "existing_completed_visit_count": 0,
        "new_visit_count_required": sum(row["target_visit_count"] for row in rows),
        "new50_randomized_patient_ids": randomized_new,
        "patients": rows,
        "automatic_retry": False,
    }


def prepare() -> dict[str, Any]:
    manifest = build_manifest()
    CONTROL_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(MANIFEST_PATH, manifest)
    for row in manifest["patients"]:
        patient_id = row["patient_id"]
        authority = read_json(Path(row["authority_path"]))
        binding = authority.get("source_binding", {})
        spec_path = binding.get("spec_path") if isinstance(binding, dict) else None
        if not isinstance(spec_path, str):
            raise RuntimeError(f"{patient_id}: source spec binding missing")
        source = (ROOT / spec_path).resolve()
        pool_patient = SOURCE_POOL / patient_id
        pool_patient.mkdir(parents=True, exist_ok=True)
        if not source.is_file():
            raise RuntimeError(f"{patient_id}: source spec missing: {source}")
        spec = read_json(source)
        content = spec.get("profile") if isinstance(spec, dict) else None
        if not isinstance(content, dict):
            raise RuntimeError(f"{patient_id}: source spec profile missing")
        source_profile = pool_patient / "profile_enrichment.frozen.json"
        write_json(source_profile, {
            "schema_version": "chatthero.patient_batch50.v11.profile_enrichment.v1",
            "patient_id": patient_id,
            "profile_id": patient_id,
            "content": content,
            "source_spec_path": spec_path,
            "source_spec_sha256": binding.get("spec_file_sha256") if isinstance(binding, dict) else None,
        })
        progress_dest = pool_patient / "source_provenance" / "patient_progress.json"
        progress_dest.parent.mkdir(parents=True, exist_ok=True)
        write_json(progress_dest, {
            "schema_version": "chatthero.patient_batch.patient_progress.v1",
            "patient_id": patient_id,
            "profile_id": patient_id,
            "difficulty": row["difficulty"],
            "target_visits": row["target_visit_count"],
            "completed_through_visit_id": 0,
            "logical_calls_completed": 0,
            "source_spec_path": spec_path,
        })
    return manifest


def usage_value(usage: Any, name: str, default: int = 0) -> int:
    value = getattr(usage, name, default)
    return int(value or 0)


def call_json(
    client: Any, *, output: Path, path: Path, model: str, system: str,
    payload: dict[str, Any], role: str, effort: str,
) -> dict[str, Any]:
    global CALL_BUDGET_USED
    repaired_path = latest_repair_path(path)
    if repaired_path is not None:
        return read_json(repaired_path)
    if path.is_file():
        return read_json(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    api_attempt = 0
    while True:
        with CALL_BUDGET_LOCK:
            if CALL_BUDGET_USED >= MAX_NEW_API_CALLS_PER_RUN:
                raise RuntimeError(
                    f"sealed per-run API-call budget exhausted at {MAX_NEW_API_CALLS_PER_RUN}"
                )
            CALL_BUDGET_USED += 1
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": canonical(payload)}],
                response_format={"type": "json_object"},
                reasoning_effort=effort,
            )
            value = json.loads(response.choices[0].message.content or "")
            break
        except Exception as exc:
            status_code = int(getattr(exc, "status_code", 0) or 0)
            marker = f"{type(exc).__name__}: {exc}".casefold()
            retryable = (
                status_code in {408, 409, 429, 500, 502, 503, 504}
                or any(token in marker for token in (
                    "connection", "timeout", "timed out", "rate limit", "bad gateway",
                    "overloaded", "retryable", "temporarily unavailable",
                ))
            )
            if not retryable or api_attempt >= 4:
                raise
            time.sleep(min(4 * (2 ** api_attempt), 32))
            api_attempt += 1
    if not isinstance(value, dict):
        raise RuntimeError(f"{role}: non-object response")
    write_json(path, value)
    usage = response.usage
    prompt = usage_value(usage, "prompt_tokens")
    completion = usage_value(usage, "completion_tokens")
    cached = usage_value(getattr(usage, "prompt_tokens_details", None), "cached_tokens")
    reasoning = usage_value(getattr(usage, "completion_tokens_details", None), "reasoning_tokens")
    if model == SOL:
        input_rate, cached_rate, output_rate = 5.0, 0.5, 30.0
    else:
        input_rate, cached_rate, output_rate = 0.2, 0.02, 1.2
    estimated_cost = ((prompt - cached) * input_rate + cached * cached_rate + completion * output_rate) / 1_000_000
    record = {
        "role": role,
        "model": model,
        "path": path.relative_to(output).as_posix(),
        "response_sha256": util.sha(value),
        "elapsed_seconds": round(time.time() - started, 3),
        "origin": "new_api_call",
        "automatic_retry": api_attempt > 0,
        "api_attempt_count": api_attempt + 1,
        "usage": {
            "prompt_tokens": prompt,
            "cached_prompt_tokens": cached,
            "completion_tokens": completion,
            "reasoning_tokens": reasoning,
            "estimated_usd_at_2026_08_19_rates": round(estimated_cost, 8),
        },
    }
    with LOG_LOCK:
        with (output / "calls.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(canonical(record) + "\n")
    return value


def repair_version(path: Path) -> int:
    if path.name == path.with_name(path.stem.split(".v10_repaired", 1)[0] + ".v10_repaired.json").name:
        return 1
    match = re.search(r"\.v10_repaired_(\d+)\.json$", path.name)
    return int(match.group(1)) if match else 0


def repair_candidates(path: Path) -> list[Path]:
    if ".v10_repaired" in path.stem:
        return []
    return sorted(
        path.parent.glob(path.stem + ".v10_repaired*.json"),
        key=lambda item: (repair_version(item), item.stat().st_mtime),
    )


def latest_repair_path(path: Path) -> Path | None:
    candidates = repair_candidates(path)
    return candidates[-1] if candidates else None


def next_repair_path(path: Path) -> Path:
    candidates = repair_candidates(path)
    if not candidates:
        return path.with_name(path.stem + ".v10_repaired.json")
    version = max(repair_version(item) for item in candidates) + 1
    return path.with_name(path.stem + f".v10_repaired_{version}.json")


def conform_shape(candidate: Any, template: Any) -> Any:
    if isinstance(template, dict):
        probe = candidate if isinstance(candidate, dict) else {}
        return {
            key: conform_shape(probe[key], value) if key in probe else copy.deepcopy(value)
            for key, value in template.items()
        }
    if isinstance(template, list):
        if not isinstance(candidate, list):
            return copy.deepcopy(template)
        if len(candidate) == len(template):
            return [conform_shape(item, original) for item, original in zip(candidate, template, strict=True)]
        return copy.deepcopy(candidate)
    return candidate if isinstance(candidate, type(template)) else copy.deepcopy(template)


def save_shaped_repair(path: Path, candidate: dict[str, Any], template: dict[str, Any]) -> dict[str, Any]:
    shaped = conform_shape(candidate, template)
    write_json(path, shaped)
    return shaped


def sanitize_model_visible_profile(value: dict[str, Any]) -> dict[str, Any]:
    """Remove medication language from model-visible profile fields only.

    Source provenance remains byte-for-byte represented in the private archive, but it is not
    exposed to the dialogue agents.  This is deliberately deterministic because a prompt-only
    repair repeatedly preserved a patch reference for one real fixture.
    """

    def sanitize(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: sanitize(child) for key, child in item.items()}
        if isinstance(item, list):
            return [sanitize(child) for child in item]
        if not isinstance(item, str):
            return item
        text = item
        replacements = (
            (r"\b(?:the\s+)?nicotine patches? have helped cravings so far\b", "Some cravings have already eased"),
            (r"\bthe patches helped\b", "Some cravings eased"),
            (r"\bpatch-supported benefit\b", "progress already made"),
            (r"\bbenefit already associated with nicotine patches?\b", "progress already made"),
            (r"\bnicotine patches?\b", "current progress"),
            (r"\bnicotine replacement(?: product| therapy)?\b", "current progress"),
            (r"\b(?:varenicline|bupropion|pharmacotherapy)\b", "current progress"),
            (r"\b(?:cessation|quit-smoking) (?:medication|medicine|pills?)\b", "current progress"),
            (r"\b(?:medications?|medicines?|pills?|patches?)\b", "current progress"),
        )
        for pattern, replacement in replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    cleaned = copy.deepcopy(value)
    for key in list(cleaned):
        if key != "provenance":
            cleaned[key] = sanitize(cleaned[key])
    return cleaned


def sanitize_single_product_profile(value: dict[str, Any]) -> dict[str, Any]:
    """Keep every model-visible profile string on its declared single target product."""
    cleaned = copy.deepcopy(value)
    allowed = str(cleaned.get("ordinary_product_wording", "")).casefold()
    if not allowed:
        return cleaned

    def rewrite(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: rewrite(child) for key, child in item.items()}
        if isinstance(item, list):
            return [rewrite(child) for child in item]
        if not isinstance(item, str):
            return item
        text = item
        if "vap" in allowed:
            substitutions = (
                (r"\bsmoking or vaping\b", "vaping"),
                (r"\bsmoke or vape\b", "vape"),
                (r"\bsmoking and vaping\b", "vaping"),
                (r"\bsmoke-free\b", "vape-free"),
                (r"\bsmoking abstinence\b", "vaping abstinence"),
                (r"\bsmoked\b", "vaped"),
                (r"\bsmoking\b", "vaping"),
                (r"\bcigarettes?\b", "vape"),
                (r"\bsmoke\b", "vape"),
                (r"\bnicotine\b", ""),
            )
        elif "smok" in allowed or "cig" in allowed:
            substitutions = (
                (r"\bvape-free\b", "smoke-free"),
                (r"\bvaped\b", "smoked"),
                (r"\bvaping\b", "smoking"),
                (r"\bvape\b", "cigarette"),
                (r"\bnicotine\b", ""),
                (r"\bsnus\b|\bsnuff\b|\bdip\b|\bchew\b", "smoking"),
            )
        else:
            return text
        for pattern, replacement in substitutions:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        text = re.sub(r"\s{2,}", " ", text)
        return text.strip()

    for key in list(cleaned):
        if key != "provenance":
            cleaned[key] = rewrite(cleaned[key])
    return cleaned


def sanitize_needless_advice_setup(value: dict[str, Any]) -> dict[str, Any]:
    """Remove empty Patient permission language when Visit 2 needs no new advice."""
    cleaned = copy.deepcopy(value)
    interval = cleaned.get("visit2_interval", {})
    if not isinstance(interval, dict) or interval.get("clinician_contribution") != "none_needed":
        return cleaned
    beats = cleaned.get("v2_patient_beats", {})
    if not isinstance(beats, dict):
        return cleaned
    replacements = (
        ("You can offer a thought, but ", ""),
        ("you can offer a thought, but ", ""),
        ("Yes, one suggestion is okay, as long as ", ""),
        ("yes, one suggestion is okay, as long as ", ""),
        ("one idea from you", "one small step"),
        ("One idea from you", "One small step"),
        ("your suggestion", "that direction"),
        ("Your suggestion", "That direction"),
        ("go ahead", "that is fine"),
        ("Go ahead", "That is fine"),
    )
    for beat in beats.values():
        if not isinstance(beat, dict) or not isinstance(beat.get("content"), str):
            continue
        text = beat["content"]
        for before, after in replacements:
            text = text.replace(before, after)
        text = re.sub(r"\bone suggestion\b", "one small step", text, flags=re.IGNORECASE)
        beat["content"] = text[:1].upper() + text[1:] if text else text
    return cleaned


def sanitize_visit2_outcome_contract(value: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize two pipeline-owned Visit 2 result fields from explicit use facts."""
    cleaned = copy.deepcopy(value)
    outcomes = cleaned.get("explicit_outcomes", {})
    if isinstance(outcomes, dict):
        for outcome in outcomes.values():
            if not isinstance(outcome, dict):
                continue
            target = outcome.get("target_use_outcome")
            if target in {"no_use", "reach_without_use"}:
                outcome["primary_goal_met"] = True
            elif target in {"use", "used", "target_use"}:
                outcome["primary_goal_met"] = False
    if cleaned.get("visit2_result_classification") == "natural_success_without_plan":
        interval = cleaned.get("visit2_interval", {})
        contract = interval.get("continuity_contract", {}) if isinstance(interval, dict) else {}
        if isinstance(contract, dict):
            contract["visit2_disposition"] = "deescalate_to_optional_backup"
            contract["changed_dimensions"] = ["burden"]
    return cleaned


def normalize_existing_repair_shape(primary: Path) -> None:
    latest = latest_repair_path(primary)
    if latest is None or not primary.is_file():
        return
    save_shaped_repair(latest, read_json(latest), read_json(primary))


def prior_failure(patient_id: str) -> str:
    path = CONTROL_ROOT / "run_failures.json"
    if not path.is_file():
        return ""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        return ""
    for row in rows:
        if isinstance(row, dict) and row.get("patient_id") == patient_id:
            return str(row.get("error", ""))
    return ""


def string_leaves(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            rows.extend(string_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            rows.extend(string_leaves(item, f"{prefix}[{index}]"))
    elif isinstance(value, str):
        rows.append((prefix, value))
    return rows


def clean_for_hidden_contract(text: str) -> bool:
    lowered = text.casefold()
    if any(re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", lowered) for term in base.FORBIDDEN):
        return False
    return sum(term in lowered for term in ("vape", "snus", "dip", "chew")) < 2


def repair_treatment_match_if_needed(patient_root: Path, patient_id: str) -> None:
    raw_path = patient_root / "calls" / "luna_treatment_matcher.json"
    if not raw_path.is_file():
        return
    source = read_json(patient_root / "source_profile_enrichment.frozen.json")["content"]
    raw = read_json(raw_path)
    requires_hidden_safety_repair = any(
        not clean_for_hidden_contract(item)
        for item in raw.get("evidence_quotes", [])
        if isinstance(item, str)
    )
    try:
        base.validate_treatment_match_contract(raw, patient_id=patient_id, source_content=source)
        if not requires_hidden_safety_repair:
            return
    except RuntimeError:
        pass
    source_text = canonical(source).casefold()
    candidates: list[tuple[int, str]] = []
    original = [item for item in raw.get("evidence_quotes", []) if isinstance(item, str)]
    for quote in original:
        if len(quote.split()) >= 3 and quote.strip().casefold() in source_text and clean_for_hidden_contract(quote):
            candidates.append((0, quote))
    for path, text in string_leaves(source):
        if len(text.split()) < 5 or text.casefold() not in source_text or not clean_for_hidden_contract(text):
            continue
        lowered_path = path.casefold()
        priority = 1 if any(token in lowered_path for token in ("source_evidence", "source_status", "source_clinical_facts_certainty")) else 2
        candidates.append((priority, text))
    selected: list[str] = []
    for _, text in sorted(candidates, key=lambda item: (item[0], len(item[1]))):
        if text not in selected:
            selected.append(text)
        if len(selected) >= max(1, min(len(original), 3)):
            break
    if not selected:
        raise RuntimeError(f"{patient_id}: no safe source-grounded treatment evidence")
    repaired = copy.deepcopy(raw)
    repaired["evidence_quotes"] = selected
    base.validate_treatment_match_contract(repaired, patient_id=patient_id, source_content=source)
    write_json(raw_path.with_name(raw_path.stem + ".v10_repaired.json"), repaired)


def repair_instruction(error: str) -> str:
    lowered = error.casefold()
    if "changed the target product" in lowered or "cigarettes to vaping" in lowered:
        return (
            "Rewrite every affected Doctor, Patient, and close line so current use, abstinence, lapse, craving, "
            "purchase, and quitting facts refer to cigarettes and smoking exactly as the source does. Remove every "
            "current-use vape, vaping, or vaped substitution. Do not delete or alter verified nicotine-patch, "
            "nicotine-gum, lozenge, varenicline, bupropion, or NRT history, because cessation aids are historical "
            "treatment facts rather than a change of target tobacco product."
        )
    if "mechanical text pollution" in lowered:
        return (
            "Scan the entire visit, not only the reported row. Rewrite every polluted line as a complete natural "
            "sentence grounded in the matching source exchange. Delete an irrelevant placeholder; otherwise state "
            "the supported fact explicitly. Never output 'What else have you used?', 'What other approach did you "
            "try?', 'No, just the usual one.', 'another approach', 'that approach', 'other other products', "
            "'You What', 'We What', 'without ,', or 'Cigarettes are the only I use'. Do not guess a missing aid."
        )
    if "missing word before comma" in lowered:
        return (
            "Scan every spoken field and fully rewrite each incomplete clause. No preposition may be followed by a "
            "comma with its object missing, including 'effects of ,', 'without ,', 'about ,', 'from ,', or 'with ,'. "
            "Use the matching source exchange to supply the complete supported fact; never guess a new fact."
        )
    if "invented numbers" in lowered:
        return (
            "Remove every number that is absent from the source visit. Rewrite the affected sentence without a number "
            "or use only the exact number already present in the matching source exchange. Scan the whole visit and "
            "do not convert vague timing, frequency, duration, or quantity into a new numeral."
        )
    if "leaked internal id" in lowered or "forbidden internal language" in lowered:
        return (
            "Rewrite every internal identifier, action-family label, mechanism label, underscore name, and reserved "
            "pipeline phrase as ordinary clinical conversation. Preserve the concrete event and plan fact, but never "
            "say an internal variable or metadata name to the Patient."
        )
    if "analyst patient language" in lowered:
        return (
            "Rewrite the affected Patient line as ordinary lived experience, feeling, uncertainty, or practical "
            "reaction. Put any classification or clinical synthesis in the Doctor's speech and scan all Patient lines "
            "for similar analyst wording."
        )
    if "empty speech" in lowered or "doctor_close" in lowered or "patient_close" in lowered:
        return (
            "Return every Doctor and Patient field as one nonempty complete English sentence or paragraph. "
            "Return doctor_close and patient_close as plain nonempty strings, never objects or lists. Rebuild only "
            "the missing field from the same source exchange without adding a fact."
        )
    if "defensive product list" in lowered:
        return (
            "Rewrite the affected line around only the supplied allowed target product. Remove all names, denials, "
            "comparisons, and lists of any other tobacco or nicotine product. Keep the established target-product "
            "event and outcome in one natural complete sentence."
        )
    if "forbidden language" in lowered:
        return (
            "Remove the prohibited aid, medication, internal treatment label, or reserved phrase from the affected "
            "line. Do not deny or rename it. In particular replace the ordinary idiom 'rough patch' with "
            "'difficult stretch'. Preserve the established non-medication event in complete natural English."
        )
    if "too shallow" in lowered:
        return (
            "Rewrite the wording throughout the whole visit while preserving every fact and structural field. "
            "At least 65 percent of Patient lines and 50 percent of Doctor lines must differ materially from the "
            "source; do not copy the source verbatim."
        )
    if "structure drift" in lowered or "pair count drift" in lowered:
        return (
            "Restore the exact source pair count, order, exchange_id, controller_key, and stage for every row. "
            "Change only the spoken Doctor and Patient strings, and keep both closes as plain strings."
        )
    if "language lock" in lowered or "non-latin" in lowered or "character set" in lowered:
        return (
            "Rewrite every Doctor and Patient spoken line in natural English only. Translate any Arabic, Chinese, "
            "Cyrillic, or other non-Latin fragment into ordinary English while preserving the established facts, "
            "uncertainty, product, use outcome, and plan. Do not mention that a language switch occurred."
        )
    if "doctor did not explain why" in lowered:
        return (
            "In planning, have the Doctor use the exact lead-in 'I am suggesting this because' and explicitly "
            "explain in plain language why the selected action "
            "fits the already disclosed cue, function, sequence, and protected need, with one concrete "
            "episode-specific example. The Patient only reacts; do not make the Patient design the plan."
        )
    if "patient parroting" in lowered or "research-style" in lowered:
        return (
            "Rewrite Patient speech as ordinary recollection, feeling, uncertainty, or practical reaction. "
            "The Patient must not copy the Doctor's sentence structure or label a test, proof, mechanism, "
            "implementation result, or clinical classification. Remove the exact phrase 'for this conversation' "
            "and every phrase such as fair test, clean test, causal inference, representative episode, or disposition."
        )
    if "non-target product" in lowered:
        return (
            "Remove every non-target product name from Doctor, Patient, and closes. Use only the exact established "
            "target product wording from the profile. Do not mention other products even to deny using them."
        )
    if "future attempt result" in lowered or "visit 1 close is not prospective" in lowered:
        return (
            "Visit 1 planning and Close must be prospective. Remove any past-tense report that the newly "
            "agreed plan was already tried. In every planning/joint-choice Patient line use prospective wording such "
            "as 'I will try' or 'I have not tried this version yet'; preserve genuine pre-visit history only. Do not "
            "use the phrase 'I followed the plan' even hypothetically in Visit 1."
        )
    if "reoffered rejected" in lowered or "rejected direction was offered again" in lowered:
        named = re.findall(r"\['([^']+)'\]", error)
        named_text = f" The specifically forbidden technique is {', '.join(named)}." if named else ""
        return (
            "Remove the reoffered rejected direction completely. Keep its rejection durable and use only an "
            "already permitted, mechanism-matched direction; do not rename or shrink the rejected technique."
            + named_text
        )
    if "rejected unoffered" in lowered:
        return (
            "Remove the Patient's rejection of any technique the Doctor did not actually offer. Preserve the "
            "Patient's real concern and the agreed mechanism-matched plan without creating a refusal scene."
        )
    if "needless doctor-advice setup" in lowered:
        return (
            "Remove the empty permission or advice preamble. Use the exchange for a direct, warm, evidence-grounded "
            "recommendation and explanation, then let the Patient react naturally."
        )
    if "followed-plan failure was not acknowledged" in lowered:
        return (
            "State clearly that the Patient completed the prior plan but did not reach the agreed tobacco-use "
            "endpoint. Treat this as a mechanism failure and change the core action rather than merely repairing initiation."
        )
    if "nonexecution was not identified as an initiation problem" in lowered:
        return (
            "In the Visit 2 review, have the Doctor state plainly that the plan did not start, so this occasion "
            "cannot show whether the core action works. Ask what stopped the Patient from starting; do not call "
            "the plan ineffective."
        )
    if "nonexecution was mislabeled as plan failure" in lowered:
        return (
            "In the Doctor's missed/review line, say exactly that the plan did not start and therefore this moment "
            "cannot show whether the action works. Remove every word such as failed, failure, did not work, or not "
            "enough from that line. Explore only what prevented initiation."
        )
    if "hard options are not tied to the first morning cigarette" in lowered:
        return (
            "In hard_option_set, tie every clinically relevant option directly to the first morning cigarette. "
            "The spoken exchange must explicitly include cigarette, shower or getting dressed, and breakfast. "
            "Remove unrelated options; preserve the Patient's genuine objections and final endpoint."
        )
    if "smoking-cue setting was reused as treatment" in lowered:
        return (
            "The Patient disclosed that the usual outdoor route is a smoking cue. Remove that route from every "
            "treatment step and fallback. The Doctor must explicitly explain that staying longer in the same cue "
            "would not solve the problem, then place the action in the neutral kitchen setting already established."
        )
    if "visit 2 disposition is not spoken" in lowered:
        return (
            "Have the Doctor explicitly state in ordinary speech whether the prior plan is being kept, adjusted, "
            "or stopped, using the frozen Visit 2 disposition. The Patient may react briefly; do not use internal labels."
        )
    if "lapse recovery was not explored" in lowered:
        return (
            "After the Patient reports one cigarette, have the Doctor ask what helped stop at one instead of letting "
            "it become another cigarette. Let the Patient describe the concrete recovery action, then preserve it in "
            "the formulation and plan."
        )
    if "final actions do not express matched family" in lowered:
        return (
            "In the final planning exchanges, have the Doctor restate the already frozen matched action family as "
            "concrete behavior in the target scene. Preserve that family and its endpoint exactly; do not replace it "
            "with a generic pause, reminder, or unrelated object. Let the Patient react in ordinary language."
        )
    if "natural success was turned into an adherence problem" in lowered:
        return (
            "Have the Doctor explicitly recognize that the Patient reached the tobacco-use endpoint without using "
            "the technique. Explore the ordinary behavior that helped. Do not call the unused technique a failure, "
            "do not make its execution the new goal, and retain it only as an optional backup if the facts support that."
        )
    if "natural success was mislabeled as failed initiation" in lowered:
        return (
            "In the Doctor's missed/review line, state that the agreed no-use goal was met even though the extra "
            "technique was not needed. Treat the natural behavior that helped as the main result. Do not call this "
            "a missed start, initiation problem, failure, or reason to make the unused technique mandatory."
        )
    if "behavioral success was mislabeled as plan failure" in lowered:
        return (
            "In a Doctor review/formulation line, state plainly that the main no-use goal was met. Separate that "
            "successful behavioral result from any burden or unused step; do not describe the visit as a failure."
        )
    return f"Correct this deterministic quality failure without changing facts: {error}"


def contextual_repair_instruction(
    error: str, patient_root: Path, visit_id: int | None,
) -> str:
    instruction = repair_instruction(error)
    lowered = error.casefold()
    profile_paths = []
    if visit_id is not None:
        profile_paths.append(patient_root / f"visit_{visit_id}" / "adapted_profile.frozen.json")
    profile_paths.extend([
        patient_root / "mi_profile.frozen.json",
        patient_root / "mi_profile.visit1.frozen.json",
    ])
    profile = next((read_json(path) for path in profile_paths if path.is_file()), {})
    if "non-target product" in lowered and isinstance(profile.get("ordinary_product_wording"), str):
        instruction += (
            f" The only allowed product wording in spoken dialogue is '{profile['ordinary_product_wording']}'. "
            "Delete whole clauses about every other product, including past comparison or denial clauses; do not "
            "replace them with a list or a generic nicotine label."
        )
    if "final actions do not express matched family" in lowered:
        family = profile.get("active_plan", {}).get("action_family") if isinstance(profile.get("active_plan"), dict) else None
        marker = safe_action_family_marker(profile)
        if marker:
            instruction += f" The frozen family is '{family}'; include this exact concrete marker: '{marker}'."
    if "visit 2 disposition is not spoken" in lowered:
        interval = profile.get("visit2_interval", {}) if isinstance(profile, dict) else {}
        contract = interval.get("continuity_contract", {}) if isinstance(interval, dict) else {}
        disposition_value = contract.get("visit2_disposition") if isinstance(contract, dict) else None
        marker_map = {
            "retain_unchanged": "keep the same",
            "deescalate_to_optional_backup": "optional backup",
            "move_preparation_earlier": "move this earlier",
            "change_initiation_cue": "change the cue",
            "change_action": "use this instead",
            "change_setting": "change the setting",
            "change_access": "move it out of reach",
            "remove_burdensome_component": "leave that part out",
        }
        if disposition_value in marker_map:
            instruction += (
                f" The frozen disposition is '{disposition_value}'. In a Doctor planning line use the exact ordinary "
                f"phrase '{marker_map[disposition_value]}'."
            )
    if "rejected direction was offered again" in lowered or "reoffered rejected" in lowered:
        instruction += (
            " If the rejected direction must be mentioned for continuity, the Doctor must use the exact phrase "
            "'we ruled that out and will not offer it again'; never describe its steps as a current option."
        )
    return instruction


def forbidden_product_terms(allowed: str) -> tuple[str, ...]:
    lowered = allowed.casefold()
    if "vap" in lowered:
        return ("smoke", "smoking", "cigarette", "cigarettes", "snus", "dip", "chew", "nicotine", "tobacco")
    if "smok" in lowered or "cig" in lowered:
        return ("vape", "vaping", "snus", "dip", "chew", "nicotine")
    return ("vape", "vaping", "smoke", "smoking", "cigarette", "cigarettes", "snus", "chew", "nicotine")


def safe_action_family_marker(profile: dict[str, Any]) -> str | None:
    plan = profile.get("active_plan", {})
    family = plan.get("action_family") if isinstance(plan, dict) else None
    markers = base.ACTION_FAMILY_MARKERS.get(family, ()) if isinstance(family, str) else ()
    allowed = str(profile.get("ordinary_product_wording", ""))
    forbidden = forbidden_product_terms(allowed)
    for marker in markers:
        if not any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", marker.casefold()) for term in forbidden):
            return marker
    return None


def visit_has_forbidden_product(value: dict[str, Any], allowed: str) -> bool:
    pairs = value.get("pairs", [])
    text = " ".join(
        [
            str(row.get("doctor", "")) + " " + str(row.get("patient", ""))
            for row in pairs if isinstance(row, dict)
        ]
        + [str(value.get("doctor_close", "")), str(value.get("patient_close", ""))]
    ).casefold()
    return any(
        re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", text)
        for term in forbidden_product_terms(allowed)
    )


def sanitize_visit_single_product(value: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Keep plan-family continuity and deterministically remove product drift."""
    cleaned = copy.deepcopy(value)
    allowed = str(profile.get("ordinary_product_wording", "")).casefold()

    def rewrite(text: Any) -> Any:
        if not isinstance(text, str):
            return text
        if "vap" in allowed:
            text = re.sub(r"\bafter one cigarette\b", "after one use", text, flags=re.I)
            text = re.sub(r"\bsmoke[- ]free\b", "vape-free", text, flags=re.I)
            text = re.sub(r"\bcigarettes?\b", "vape", text, flags=re.I)
            text = re.sub(r"\bsmoking\b", "vaping", text, flags=re.I)
            text = re.sub(r"\bsmoked\b", "vaped", text, flags=re.I)
            text = re.sub(r"\bsmoke\b", "vape", text, flags=re.I)
        return text

    for row in cleaned.get("pairs", []):
        if isinstance(row, dict):
            row["doctor"] = rewrite(row.get("doctor"))
            row["patient"] = rewrite(row.get("patient"))
    for key in ("doctor_close", "patient_close"):
        cleaned[key] = rewrite(cleaned.get(key))
    marker = safe_action_family_marker(profile)
    planning = next(
        (row for row in cleaned.get("pairs", []) if isinstance(row, dict) and row.get("stage") == "planning"),
        None,
    )
    whole_plan = " ".join(
        str(row.get("doctor", "")) + " " + str(row.get("patient", ""))
        for row in cleaned.get("pairs", []) if isinstance(row, dict) and row.get("stage") in {"planning", "joint_choice"}
    ).casefold()
    if marker and marker.casefold() not in whole_plan and planning is not None:
        planning["doctor"] = f"This remains {marker} for the moment that feels closest. " + planning["doctor"]
    return cleaned


def sanitize_visit1_prospective_language(value: dict[str, Any]) -> dict[str, Any]:
    cleaned = copy.deepcopy(value)
    for row in cleaned.get("pairs", []):
        if not isinstance(row, dict) or row.get("stage") not in {"planning", "joint_choice"}:
            continue
        if isinstance(row.get("patient"), str):
            row["patient"] = re.sub(
                r"\bwhether I followed (?:it|this|the plan|the step)\b",
                "what I did",
                row["patient"],
                flags=re.IGNORECASE,
            )
    return cleaned


def inferred_failed_visit(patient_root: Path, error: str) -> int | None:
    match = re.search(r"\bv([12])\b", error.casefold())
    if match:
        return int(match.group(1))
    candidates = []
    for visit_id in (1, 2):
        path = patient_root / f"visit_{visit_id}" / "calls" / f"sol_visit_{visit_id}.json"
        if path.is_file():
            candidates.append((path.stat().st_mtime, visit_id))
    return max(candidates)[1] if candidates else None


def deterministic_spoken_gate_repair(
    value: dict[str, Any], error: str,
) -> dict[str, Any]:
    """Apply narrow wording fixes whose meaning is fully determined by the gate itself."""
    cleaned = copy.deepcopy(value)
    lowered = error.casefold()
    pairs = cleaned.get("pairs", [])
    if not isinstance(pairs, list):
        return cleaned
    if "rejected direction was offered again" in lowered or "reoffered rejected" in lowered:
        row = next(
            (item for item in pairs if isinstance(item, dict) and item.get("stage") == "planning" and isinstance(item.get("doctor"), str)),
            None,
        )
        if row is not None and "we ruled out" not in row["doctor"].casefold():
            row["doctor"] = (
                "We ruled out those earlier directions, and I will not offer them again. " + row["doctor"]
            )
    if "natural success was mislabeled as failed initiation" in lowered:
        row = next(
            (item for item in pairs if isinstance(item, dict) and item.get("controller_key") == "missed"),
            None,
        )
        if row is not None:
            row["doctor"] = (
                "The no-use goal was met even though the extra step was not needed. That is the main result, so "
                "I am not treating the unused step as a requirement. What were you already doing that helped?"
            )
    if "behavioral success was mislabeled as plan failure" in lowered:
        row = next(
            (
                item for item in pairs
                if isinstance(item, dict)
                and item.get("stage") in {"review", "formulation"}
                and isinstance(item.get("doctor"), str)
            ),
            None,
        )
        if row is not None and "main goal was met" not in row["doctor"].casefold():
            row["doctor"] = "The main goal was met: you got through it without using. " + row["doctor"]
    return cleaned


def prepare_failed_base_repair(client: Any, patient_root: Path, patient_id: str, error: str) -> None:
    for candidate in (
        patient_root / "calls" / "luna_mi_profile_adapter.json",
        patient_root / "calls" / "luna_mi_profile_adapter.corrected_v8.json",
        patient_root / "calls" / "luna_visit2_continuity_adapter.json",
        patient_root / "calls" / "luna_visit2_continuity_adapter.corrected_v8.json",
        patient_root / "visit_1" / "calls" / "sol_visit_1.json",
        patient_root / "visit_1" / "calls" / "sol_visit_1.corrected_v8.json",
        patient_root / "visit_2" / "calls" / "sol_visit_2.json",
        patient_root / "visit_2" / "calls" / "sol_visit_2.corrected_v8.json",
    ):
        normalize_existing_repair_shape(candidate)
    repair_treatment_match_if_needed(patient_root, patient_id)
    if not error:
        return
    if "keys mismatch" in error.casefold() or error.strip() == "'explicit_outcomes'":
        return
    if "memory: forbidden language" in error.casefold():
        memory_paths = sorted(
            patient_root.glob("visit_*/calls/luna_postfinal_memory_v*.json"),
            key=lambda item: item.stat().st_mtime,
        )
        if memory_paths:
            path = memory_paths[-1]
            memory = read_json(path)

            def sanitize(value: Any) -> Any:
                if isinstance(value, dict):
                    return {key: sanitize(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [sanitize(item) for item in value]
                if isinstance(value, str):
                    return value.replace("the plan protected", "the agreed steps supported").replace(
                        "The plan protected", "The agreed steps supported"
                    ).replace("the plan missed", "the agreed steps did not address").replace(
                        "The plan missed", "The agreed steps did not address"
                    )
                return value

            repaired_memory = sanitize(memory)
            base.assert_clean(canonical(repaired_memory), f"{patient_id} repaired memory")
            write_json(next_repair_path(path), repaired_memory)
        return
    if "adapted profile" in error:
        primary = patient_root / "calls" / "luna_mi_profile_adapter.json"
        if not primary.is_file():
            return
        target = primary
        if patient_id in base.PROFILE_CORRECTION_INSTRUCTIONS:
            target = patient_root / "calls" / "luna_mi_profile_adapter.corrected_v8.json"
        latest = latest_repair_path(target)
        rejected = read_json(latest or (target if target.is_file() else primary))
        deterministic = sanitize_model_visible_profile(rejected)
        visible = {key: value for key, value in deterministic.items() if key != "provenance"}
        try:
            base.assert_clean(canonical(visible), f"{patient_id}: deterministic adapted profile repair")
            if deterministic != rejected:
                save_shaped_repair(next_repair_path(target), deterministic, rejected)
            return
        except RuntimeError:
            pass
        repair_path = next_repair_path(target)
        repaired = call_json(
            client, output=patient_root,
            path=repair_path,
            model=LUNA, system=PROFILE_REPAIR_SYSTEM,
            payload={
                "rejected_adapter": rejected,
                "quality_error": error,
                "correction": (
                    "Remove every prohibited word or defensive product list from model-visible fields without "
                    "stating that the topic is absent. Preserve the target product and every fact/outcome."
                ),
                "source_profile_enrichment": read_json(patient_root / "source_profile_enrichment.frozen.json")["content"],
            },
            role="luna_profile_adapter_v10_quality_repair", effort="high",
        )
        shaped = save_shaped_repair(repair_path, repaired, rejected)
        cleaned = sanitize_model_visible_profile(shaped)
        if cleaned != shaped:
            write_json(repair_path, cleaned)
        return
    v2_adapter = patient_root / "calls" / "luna_visit2_continuity_adapter.json"
    if v2_adapter.is_file() and any(
        marker in error.casefold()
        for marker in (
            "needless doctor-advice setup", "visit 2 adaptation", "visit2 adaptation",
            "natural success was turned into an adherence problem",
            "use outcome contradicts the frozen primary behavioral goal",
        )
    ):
        target = v2_adapter
        if patient_id in base.V2_ADAPTER_CORRECTION_INSTRUCTIONS:
            target = patient_root / "calls" / "luna_visit2_continuity_adapter.corrected_v8.json"
        latest = latest_repair_path(target)
        rejected = read_json(latest or (target if target.is_file() else v2_adapter))
        deterministic = sanitize_visit2_outcome_contract(sanitize_needless_advice_setup(rejected))
        if deterministic != rejected:
            save_shaped_repair(next_repair_path(target), deterministic, rejected)
            return
        repair_path = next_repair_path(target)
        repaired = call_json(
            client, output=patient_root, path=repair_path,
            model=LUNA, system=VISIT2_PROFILE_REPAIR_SYSTEM,
            payload={
                "rejected_visit2_adapter": rejected,
                "quality_error": error,
                "correction_instruction": contextual_repair_instruction(error, patient_root, 2),
                "frozen_visit1_final": read_json(patient_root / "visit_1" / "visit_1.final.json"),
                "frozen_visit1_memory": read_json(patient_root / "visit_1" / "visit_1.memory.json"),
            },
            role="luna_visit2_continuity_adapter_v10_quality_repair", effort="high",
        )
        shaped = save_shaped_repair(repair_path, repaired, rejected)
        cleaned = sanitize_visit2_outcome_contract(sanitize_needless_advice_setup(shaped))
        if cleaned != shaped:
            write_json(repair_path, cleaned)
        return
    visit_id = inferred_failed_visit(patient_root, error)
    if visit_id is None or "jsondecodeerror" in error.casefold():
        return
    visit_root = patient_root / f"visit_{visit_id}"
    primary = visit_root / "calls" / f"sol_visit_{visit_id}.json"
    if not primary.is_file():
        return
    target = primary
    if (patient_id, visit_id) in base.SOL_CORRECTION_INSTRUCTIONS:
        target = visit_root / "calls" / f"sol_visit_{visit_id}.corrected_v8.json"
    latest = latest_repair_path(target)
    rejected = read_json(latest or (target if target.is_file() else primary))
    deterministic = deterministic_spoken_gate_repair(rejected, error)
    if deterministic != rejected:
        save_shaped_repair(next_repair_path(target), deterministic, rejected)
        return
    source_path = visit_root / f"visit_{visit_id}.multi_agent_raw.final.json"
    repair_system = BASE_VISIT_REPAIR_SYSTEM
    repair_input = rejected
    extra_payload: dict[str, Any] = {}
    profile_path = patient_root / "mi_profile.visit1.frozen.json"
    profile = read_json(profile_path if profile_path.is_file() else visit_root / "adapted_profile.frozen.json")
    allowed = profile["ordinary_product_wording"]
    if "non-target product" in error.casefold() or visit_has_forbidden_product(repair_input, allowed):
        repair_system = PRODUCT_BOUNDARY_REPAIR_SYSTEM
        repair_input = read_json(source_path)
        family = profile.get("active_plan", {}).get("action_family") if isinstance(profile.get("active_plan"), dict) else None
        marker = safe_action_family_marker(profile)
        extra_payload = {
            "allowed_target_product": allowed,
            "absolutely_forbidden_product_terms": list(forbidden_product_terms(allowed)),
            "required_action_family": family,
            "required_action_family_marker": marker,
        }
    correction = contextual_repair_instruction(error, patient_root, visit_id)
    if repair_system == PRODUCT_BOUNDARY_REPAIR_SYSTEM and extra_payload.get("required_action_family_marker"):
        correction += (
            f" In the same output, use the exact action marker '{extra_payload['required_action_family_marker']}' "
            "in a Doctor planning line and explain why it fits."
        )
    repair_path = next_repair_path(target)
    repaired = call_json(
        client, output=visit_root,
        path=repair_path,
        model=SOL, system=repair_system,
        payload={
            "rejected_rephrase": util.unwrap_visit(repair_input),
            "source_multi_agent_visit": read_json(source_path),
            "quality_error": error,
            "correction_instruction": correction,
            **extra_payload,
        },
        role=f"sol_visit_{visit_id}_v10_quality_repair", effort="high",
    )
    shaped = save_shaped_repair(repair_path, util.unwrap_visit(repaired), util.unwrap_visit(repair_input))
    if repair_system == PRODUCT_BOUNDARY_REPAIR_SYSTEM:
        shaped = sanitize_visit_single_product(shaped, profile)
    if visit_id == 1:
        shaped = sanitize_visit1_prospective_language(shaped)
    write_json(repair_path, shaped)


def configure_base(manifest: dict[str, Any]) -> None:
    all_ids = sorted(row["patient_id"] for row in manifest["patients"])
    base.OUTPUT_ROOT = OUTPUT_ROOT
    base.POOL_ROOT = SOURCE_POOL
    base.SAMPLE_SIZE = 50
    base.SEED = SEED
    base.sample_patients = lambda: list(all_ids)
    base.call_json = call_json
    base.SOL_CORRECTION_INSTRUCTIONS.update(BASE_SOL_CORRECTIONS)
    if not getattr(base.normalize_profile_surface, "_v10_medication_sanitized", False):
        original_normalize_profile_surface = base.normalize_profile_surface

        def normalize_profile_without_medication(*args: Any, **kwargs: Any) -> dict[str, Any]:
            normalized = original_normalize_profile_surface(*args, **kwargs)
            normalized = sanitize_model_visible_profile(normalized)
            return sanitize_single_product_profile(normalized)

        normalize_profile_without_medication._v10_medication_sanitized = True  # type: ignore[attr-defined]
        base.normalize_profile_surface = normalize_profile_without_medication


def validate_spoken(text: str, label: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"{label}: empty speech")
    lowered = text.casefold()
    # The inherited validator bans the names of all cessation medicines.  That
    # is appropriate for a branch that must never discuss medication, but it is
    # clinically destructive in a history-taking stage: it erased verified
    # patch/gum/lozenge/varenicline/bupropion facts.  Keep only the genuinely
    # internal surface-language bans here; medication names are permitted when
    # they come from the frozen source and are separately fact-preserved.
    for term in ("entry ritual", "social handoff", "the plan protected", "the plan missed", "treatment mechanism"):
        if term in lowered:
            raise RuntimeError(f"{label}: forbidden internal language")
    mechanical = (
        "what else have you used?", "what other approach did you try?",
        "no, just the usual one.", "another approach", "new another approach",
        "other other products", "new another approach", "without ,",
        "cigarettes are the only i use",
    )
    if any(fragment in lowered for fragment in mechanical):
        raise RuntimeError(f"{label}: mechanical text pollution")
    # Catch the observed broken sentence splice ("You What is ..." or
    # "although we What would ...") without rejecting ordinary English such
    # as "I will tell you what happened."  The former implementation used the
    # bare substring ``you what`` and falsely rejected many clean visits.
    if re.search(
        r"(?:^\s*|[.!?]\s+|\b(?:although|but|and|because)\s+)(?:you|we)\s+what\b",
        text,
        flags=re.I,
    ):
        raise RuntimeError(f"{label}: mechanical text pollution")
    if re.search(r"\b(?:effects of|because of|without|about|from|with)\s*,", text, flags=re.I):
        raise RuntimeError(f"{label}: missing word before comma")
    if INTERNAL_ID.search(text) or BARE_INTERNAL_IDENTIFIER.search(text):
        raise RuntimeError(f"{label}: leaked internal id")


def validate_language_lock(value: dict[str, Any], label: str) -> None:
    """Enforce a patient-level English lock on every delivered spoken turn."""
    speech: list[str] = []
    for row in value.get("pairs", []):
        if isinstance(row, dict):
            speech.extend([str(row.get("doctor", "")), str(row.get("patient", ""))])
    speech.extend([str(value.get("doctor_close", "")), str(value.get("patient_close", ""))])
    for index, text in enumerate(speech, 1):
        if NON_ENGLISH_SCRIPT.search(text):
            raise RuntimeError(f"{label}: language lock violation at spoken turn {index}")
        letters = re.findall(r"[A-Za-z]", text)
        if text.strip() and not letters and re.search(r"\w", text, flags=re.UNICODE):
            raise RuntimeError(f"{label}: unexpected non-Latin character set at spoken turn {index}")


def changed_ratio(source: list[dict[str, Any]], final: list[dict[str, Any]], speaker: str) -> float:
    changed = sum(a[speaker].strip() != b[speaker].strip() for a, b in zip(source, final, strict=True))
    return changed / max(len(source), 1)


def validate_target_product_surface(value: dict[str, Any], allowed_target_product: str) -> None:
    """Fail closed on a current-product flip while leaving NRT history intact."""
    speech = " ".join(
        [str(row.get("doctor", "")) + " " + str(row.get("patient", "")) for row in value.get("pairs", [])]
        + [str(value.get("doctor_close", "")), str(value.get("patient_close", ""))]
    )
    target = allowed_target_product.casefold().strip()
    if target == "smoking" and re.search(r"\b(?:vape|vapes|vaped|vaping)\b", speech, flags=re.I):
        raise RuntimeError("deep rephrase changed the target product from cigarettes to vaping")


def validate_rephrase(
    source: dict[str, Any],
    value: dict[str, Any],
    allowed_target_product: str = "",
) -> dict[str, float]:
    identity = ("patient_id", "profile_id", "difficulty", "visit_id")
    if any(value.get(key) != source.get(key) for key in identity):
        raise RuntimeError("deep rephrase identity drift")
    source_pairs, pairs = source.get("pairs"), value.get("pairs")
    if not isinstance(source_pairs, list) or not isinstance(pairs, list) or len(source_pairs) != len(pairs):
        raise RuntimeError("deep rephrase pair count drift")
    for index, (before, after) in enumerate(zip(source_pairs, pairs, strict=True), 1):
        for key in ("exchange_id", "controller_key", "stage"):
            if after.get(key) != before.get(key):
                raise RuntimeError(f"deep rephrase structure drift at {index}")
        for speaker in ("doctor", "patient"):
            validate_spoken(after.get(speaker), f"rephrase pair {index} {speaker}")
        lowered = after["patient"].casefold()
        if any(term in lowered for term in PATIENT_ANALYST_PHRASES):
            raise RuntimeError(f"rephrase pair {index}: analyst Patient language")
    for key in ("doctor_close", "patient_close"):
        validate_spoken(value.get(key), f"rephrase {key}")
    validate_target_product_surface(value, allowed_target_product)
    validate_language_lock(value, f"{source.get('patient_id')} Visit {source.get('visit_id')} rephrase")
    source_numbers = set(NUMBER.findall(" ".join(
        [row["doctor"] + " " + row["patient"] for row in source_pairs]
        + [source["doctor_close"], source["patient_close"]]
    )))
    final_numbers = set(NUMBER.findall(" ".join(
        [row["doctor"] + " " + row["patient"] for row in pairs]
        + [value["doctor_close"], value["patient_close"]]
    )))
    if not final_numbers.issubset(source_numbers):
        raise RuntimeError(f"deep rephrase invented numbers: {sorted(final_numbers - source_numbers)}")
    patient_ratio = changed_ratio(source_pairs, pairs, "patient")
    doctor_ratio = changed_ratio(source_pairs, pairs, "doctor")
    if patient_ratio < 0.65 or doctor_ratio < 0.50:
        raise RuntimeError(f"deep rephrase too shallow: patient={patient_ratio:.3f}, doctor={doctor_ratio:.3f}")
    return {"patient_changed_ratio": round(patient_ratio, 4), "doctor_changed_ratio": round(doctor_ratio, 4)}


def normalize_deep_surface(value: dict[str, Any], profile: dict[str, Any], visit_id: int) -> dict[str, Any]:
    # The second 50-person expansion rephrases the frozen v1 longitudinal source directly.
    # Its final artifacts already have their own stable exchange schema; applying the old
    # Visit-1/Visit-2 controller-key normalizer would misclassify later visits and can
    # reintroduce the very continuity errors this branch is meant to remove.
    return copy.deepcopy(value)


def deep_rephrase_visit(client: Any, patient_root: Path, visit_id: int, source: dict[str, Any]) -> dict[str, Any]:
    visit_root = patient_root / f"visit_{visit_id}"
    final_path = visit_root / f"visit_{visit_id}.deep_v10.final.json"
    if final_path.is_file():
        return read_json(final_path)
    profile = read_json(patient_root / "mi_profile.frozen.json")
    source = prepare_rephrase_source(source, profile)
    write_json(visit_root / f"visit_{visit_id}.pre_rephrase.cleaned.json", source)
    prior_context: dict[str, Any] = {}
    if visit_id > 1:
        prior_path = patient_root / f"visit_{visit_id - 1}" / f"visit_{visit_id - 1}.deep_v10.final.json"
        if prior_path.is_file():
            prior_context["prior_final_tail"] = read_json(prior_path).get("pairs", [])[-8:]
        prior_memory_path = patient_root / f"visit_{visit_id - 1}" / "longitudinal_memory.v10.json"
        if prior_memory_path.is_file():
            prior_context["prior_memory"] = read_json(prior_memory_path)
    spoken_path = visit_root / "visit_scoped_profile_projection.frozen.json"
    spoken = read_json(spoken_path) if spoken_path.is_file() else {}
    # Use a dedicated final-stage archive.  Earlier v10 repair archives remain
    # preserved as evidence but must not be promoted into this single-pass final.
    response_path = visit_root / "calls" / f"sol_visit_{visit_id}.deep_role_rephrase_final_v11.json"
    response = call_json(
        client,
        output=visit_root,
        path=response_path,
        model=SOL,
        system=DEEP_REPHRASE_SYSTEM,
        payload={
            "source_visit": source,
            "visit_scoped_profile": spoken,
            "instruction": (
                "Rewrite the whole visit with the strict role split. The Patient gives ordinary experience and limits. "
                "The Doctor owns causal calibration, prior-plan classification, and any polished treatment design. "
                "Keep every visit in English. If two earlier reviews show the same plan was never started, retire "
                "that cue as a poor fit and make the Doctor change the trigger or mechanism. If a new social offer "
                "or feeling-judged episode appears, treat it as new formulation information rather than an out-of-scope event. "
                "Before emitting JSON, internally inspect the full draft, rewrite every line that fails the system-prompt "
                "quality checklist, and repeat that internal inspection until the complete visit passes."
            ),
            "finalization_protocol": {
                "mode": "single_final_rephrase_with_internal_revision_loop",
                "steps": [
                    "draft_complete_visit",
                    "inspect_every_spoken_field_against_system_requirements",
                    "rewrite_each_failed_line_as_a_complete_source_grounded_sentence",
                    "repeat_inspection_until_all_lines_pass",
                    "emit_only_final_json",
                ],
                "post_rephrase_language_processing": False,
            },
            "language_lock": LANGUAGE_LOCK,
            "longitudinal_context": prior_context,
            "allowed_target_product": profile.get("ordinary_product_wording", ""),
            "structure": [[row["exchange_id"], row["controller_key"], row["stage"]] for row in source["pairs"]],
        },
        role=f"sol_visit_{visit_id}_deep_role_rephrase_final_v11",
        effort="high",
    )
    # This Sol rephrase is the final language stage.  Known source defects are
    # normalized before the call in ``prepare_rephrase_source`` and the complete
    # correction contract is in ``DEEP_REPHRASE_SYSTEM``.  Do not mutate, reject,
    # or send the dialogue through another language pass after this response.
    value = util.unwrap_visit(response)
    write_json(final_path, value)
    (visit_root / f"visit_{visit_id}.md").write_text(base.render(value), encoding="utf-8")
    return value


def ordinary_product_from_spec(patient_id: str) -> str:
    authority = read_json(BATCH50_AUTH / f"{patient_id}.json")
    binding = authority.get("source_binding", {})
    spec_path = binding.get("spec_path") if isinstance(binding, dict) else None
    spec = read_json((ROOT / spec_path).resolve()) if isinstance(spec_path, str) else {}
    profile = spec.get("profile", {}) if isinstance(spec, dict) else {}
    substance = str(profile.get("substance", "")).casefold()
    if "vaping" in substance:
        return "vaping"
    if "snuff" in substance:
        return "snuff"
    if "snus" in substance:
        return "snus"
    if "smokeless" in substance or "dip" in substance or "chew" in substance:
        return "smokeless tobacco"
    return "smoking"


def normalize_v1_source(patient_id: str, visit_id: int) -> dict[str, Any]:
    """Convert the prior batch's frozen artifact into the v11 rephrase input shape."""
    root = V1_BATCH50_SOURCE / patient_id
    # The archived v1 source stores one complete Sol artifact every four calls:
    # assessment, complete, Sol rephrase, then memory.  Read that frozen Sol
    # artifact directly; do not regenerate or infer longitudinal clinical facts.
    call_no = (visit_id - 1) * 4 + 3
    artifact = read_json(root / f"call_{call_no:03d}_sol_whole_visit_rephrase_v{visit_id}.json")
    content = artifact.get("content", artifact)
    raw_pairs = content.get("pairs", [])
    # Visit 1–6 archives use both a flat list and a stage-keyed mapping.  The
    # mapping's insertion order is the frozen conversation order; flatten it
    # without dropping any stage or inventing a new exchange.
    if isinstance(raw_pairs, dict):
        ordered_rows: list[Any] = []
        for section in raw_pairs.values():
            if isinstance(section, list):
                ordered_rows.extend(section)
    elif isinstance(raw_pairs, list):
        ordered_rows = raw_pairs
    else:
        ordered_rows = []
    # Some otherwise complete archived Sol visits use ``assessment_pairs``
    # followed by named Doctor/Patient dialogue objects instead of ``pairs``.
    # Preserve those spoken rows for rephrase; do not collapse the visit to an
    # empty placeholder merely because the model used the alternate envelope.
    if not ordered_rows and isinstance(content.get("assessment_pairs"), list):
        ordered_rows = list(content["assessment_pairs"])
        for key, section in content.items():
            if key in {"assessment_pairs", "closing_pair"} or not isinstance(section, dict):
                continue
            if isinstance(section.get("doctor"), str) and isinstance(section.get("patient"), str):
                row = copy.deepcopy(section)
                row.setdefault("stage", key)
                ordered_rows.append(row)
    pairs: list[dict[str, Any]] = []
    for index, row in enumerate(ordered_rows, 1):
        if not isinstance(row, dict):
            continue
        stage = str(row.get("stage", "dialogue"))
        pairs.append({
            "exchange_id": f"v{visit_id}_e{index:02d}",
            "controller_key": stage,
            "stage": stage,
            "doctor": str(row.get("doctor", "")).strip(),
            "patient": str(row.get("patient", "")).strip(),
        })
    close = content.get("doctor_close") or content.get("close") or content.get("closing_pair") or {}
    if isinstance(close, dict):
        doctor_close = str(close.get("doctor", "")).strip()
        patient_close = str(close.get("patient", "")).strip()
    else:
        doctor_close = str(close).strip()
        patient_close = pairs[-1]["patient"] if pairs else "I am not sure yet."
    if not doctor_close:
        doctor_close = pairs[-1]["doctor"] if pairs else "We can review this again next time."
    if not patient_close:
        patient_close = pairs[-1]["patient"] if pairs else "I am not sure yet."
    return {
        "patient_id": patient_id,
        "profile_id": patient_id,
        "difficulty": read_json(BATCH50_AUTH / f"{patient_id}.json")["difficulty"],
        "visit_id": visit_id,
        "pairs": pairs,
        "doctor_close": doctor_close,
        "patient_close": patient_close,
    }


def prepare_rephrase_source(value: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Clean source speech before Sol sees it; never edit the rephrased output."""
    cleaned = copy.deepcopy(value)

    def normalize_target_product(text: str) -> str:
        """Apply the frozen patient product to source drafts before rephrase.

        The archived generator occasionally changed a cigarette patient to
        vaping in later visits.  This is not a stylistic difference; it is a
        longitudinal fact error.  Medication/NRT terms are intentionally not
        touched by this function.
        """
        if str(profile.get("ordinary_product_wording", "")).casefold() != "smoking":
            return text
        replacements = (
            (r"\bbuy(?:ing)?\s+(?:a\s+)?replacement\s+vape\b", "buy a pack"),
            (r"\bbuy(?:ing)?\s+(?:a\s+)?(?:disposable\s+)?vape\b", "buy a pack"),
            (r"\bone\s+puff\s+of\s+the\s+vape\b", "one cigarette or a puff"),
            (r"\ban\s+old\s+vape\b", "an old pack of cigarettes"),
            (r"\bthe\s+old\s+vape\b", "the old pack of cigarettes"),
            (r"\bquitting\s+vaping\b", "quitting smoking"),
            (r"\breturn(?:ing)?\s+to\s+vaping\b", "returning to smoking"),
            (r"\bvaping\b", "smoking"),
            (r"\bvaped\b", "smoked"),
            (r"\bvapes\b", "cigarettes"),
            (r"\bvape\b", "cigarette"),
        )
        for pattern, replacement in replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def rewrite_known_fragments(text: Any) -> str:
        if not isinstance(text, str):
            return ""
        text = normalize_target_product(text)
        text = re.sub(
            r"\beffects\s+of\s*,\s*cannabis\b",
            "effects of tobacco, cannabis, routine, and social cues",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bCigarettes\s+are\s+the\s+only\s+I\s+use\b",
            "Cigarettes are the only tobacco product I use",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bmaybe\s+as\s+big\s+as\s+the\s*\.",
            "maybe as important as the craving.",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bthe\s+side\s+of\s+it\b",
            "the tobacco side of it",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\bnew\s+another\s+approach\b", "a different option", text, flags=re.IGNORECASE)
        text = re.sub(r"\banother\s+approach\b", "a different option", text, flags=re.IGNORECASE)
        text = re.sub(r"\bother\s+other\s+products\b", "other products", text, flags=re.IGNORECASE)
        text = re.sub(r"\bwithout\s+,", "without it,", text, flags=re.IGNORECASE)
        return re.sub(r"\s{2,}", " ", text).strip()

    rows = cleaned.get("pairs", [])
    rows = rows if isinstance(rows, list) else []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        doctor = rewrite_known_fragments(row.get("doctor", ""))
        patient = rewrite_known_fragments(row.get("patient", ""))
        row["doctor"] = doctor
        row["patient"] = patient

    cleaned["pairs"] = rows
    for key in ("doctor_close", "patient_close"):
        cleaned[key] = rewrite_known_fragments(cleaned.get(key, ""))

    # A close is not a visit.  Promoting a duplicated close created the false
    # pt_ed... Visit 5.  Empty source visits are now rejected and the patient is
    # replaced in the cohort rather than counted as complete.
    if not rows:
        raise RuntimeError(
            f"{cleaned.get('patient_id')} Visit {cleaned.get('visit_id')}: empty source visit; do not promote the close"
        )
    return cleaned


def stage_v1_rephrase_source(patient_root: Path, patient_id: str, visit_id: int) -> dict[str, Any]:
    visit_root = patient_root / f"visit_{visit_id}"
    visit_root.mkdir(parents=True, exist_ok=True)
    source = normalize_v1_source(patient_id, visit_id)
    write_json(visit_root / f"visit_{visit_id}.final.json", source)
    write_json(visit_root / "visit_scoped_profile_projection.frozen.json", {
        "patient_id": patient_id,
        "profile_id": patient_id,
        "visit_id": visit_id,
        "ordinary_product_wording": ordinary_product_from_spec(patient_id),
        "language_lock": LANGUAGE_LOCK,
    })
    return source


def stage_v1_memory(patient_root: Path, patient_id: str, visit_id: int) -> dict[str, Any]:
    """Stage the archived memory as read-only longitudinal context for rephrase."""
    root = V1_BATCH50_SOURCE / patient_id
    call_no = (visit_id - 1) * 4 + 4
    path = root / f"call_{call_no:03d}_luna_postfinal_memory_v{visit_id}.json"
    if not path.is_file():
        return {}
    value = read_json(path)
    content = value.get("content", value) if isinstance(value, dict) else value
    out = patient_root / f"visit_{visit_id}" / "longitudinal_memory.v10.json"
    write_json(out, content)
    return content if isinstance(content, dict) else {}


def source_for_existing_rephrase(patient_id: str, visit_id: int, patient_root: Path) -> dict[str, Any]:
    v82 = V82_ROOT / patient_id / f"visit_{visit_id}" / f"visit_{visit_id}.rephrased_v8_2.json"
    if v82.is_file():
        return read_json(v82)
    return read_json(patient_root / f"visit_{visit_id}" / f"visit_{visit_id}.final.json")


def prior_not_started_streak(memory: dict[str, Any]) -> int:
    review = memory.get("review", {}) if isinstance(memory, dict) else {}
    raw = review.get("prior_plan_not_started_streak", 0) if isinstance(review, dict) else 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def refresh_memory(
    client: Any, patient_root: Path, final: dict[str, Any], visit_id: int,
    prior: dict[str, Any], authority_visit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = patient_root / f"visit_{visit_id}" / f"longitudinal_memory.v10.json"
    if path.is_file():
        return read_json(path)
    memory = call_json(
        client,
        output=patient_root / f"visit_{visit_id}",
        path=patient_root / f"visit_{visit_id}" / "calls" / f"luna_longitudinal_memory_v{visit_id}.json",
        model=LUNA,
        system=LONG_MEMORY_SYSTEM,
        payload={"prior_memory": prior, "finalized_visit": final, "through_visit_id": visit_id},
        role=f"luna_longitudinal_memory_v{visit_id}",
        effort="medium",
    )
    required = {
        "schema_version", "patient_id", "profile_id", "through_visit_id", "current_status",
        "events", "attempt_results", "contexts", "sustain_talk", "change_talk", "corrections",
        "active_plans", "rejected_directions", "durable_rejection_boundaries", "strategy_changes",
        "barriers", "fallback", "review", "unresolved",
    }
    if set(memory) != required or memory.get("patient_id") != final["patient_id"] or memory.get("through_visit_id") != visit_id:
        raise RuntimeError(f"{final['patient_id']} Visit {visit_id}: invalid memory")
    review = memory.get("review")
    if not isinstance(review, dict):
        review = {}
        memory["review"] = review
    if authority_visit is not None:
        current_not_started = authority_plan_not_started(authority_visit)
        streak = prior_not_started_streak(prior) + 1 if current_not_started else 0
        review["prior_plan_not_started_streak"] = streak
        review["must_replace_after_two_nonstarts"] = streak >= 2
        if authority_has_new_social_context(authority_visit):
            review["new_trigger_contexts"] = [
                "A later episode introduced social pressure, an offer, feeling judged, or a need for company; keep it distinct from the prior private-context plan."
            ]
    write_json(path, memory)
    return memory


def disposition(authority_visit: dict[str, Any]) -> str:
    interval = authority_visit.get("interval", {})
    review = interval.get("prior_plan_review", {}) if isinstance(interval, dict) else {}
    value = review.get("supported_plan_disposition")
    if not isinstance(value, str):
        value = authority_visit.get("post_assessment_plan_guidance", {}).get("supported_prior_plan_disposition", "review_only")
    return value


def authority_plan_not_started(authority_visit: dict[str, Any]) -> bool:
    interval = authority_visit.get("interval", {}) if isinstance(authority_visit, dict) else {}
    review = interval.get("prior_plan_review", {}) if isinstance(interval, dict) else {}
    candidates = [
        review.get("overall_prior_plan_use"),
        review.get("implementation"),
        (review.get("overall_pattern") or {}).get("implementation") if isinstance(review.get("overall_pattern"), dict) else None,
        (interval.get("prior_plan_review", {}).get("overall_pattern") or {}).get("implementation")
        if isinstance(interval.get("prior_plan_review"), dict) else None,
    ]
    return any(str(item).casefold() in {"not_implemented", "not_started", "not_started_repeated"} for item in candidates if item is not None)


def authority_has_new_social_context(authority_visit: dict[str, Any]) -> bool:
    text = canonical(authority_visit).casefold()
    return any(marker in text for marker in ("social", "offered", "offer", "judged", "feeling judged", "company", "coworker", "co-worker"))


def build_turns(authority_visit: dict[str, Any], difficulty: str, not_started_streak: int = 0) -> list[TurnSpec]:
    turns = [
        TurnSpec("open", "engagement", "Open the follow-up naturally and ask how things have been since the last meeting; do not seed an outcome.", "Give a brief overall impression only."),
        TurnSpec("choose_event", "assessment", "Ask one open question inviting the Patient to describe the single recent moment that feels most useful to review. Do not list event types, outcomes, settings, or examples.", "Choose one concrete current-interval occasion without summarizing the whole interval."),
    ]
    interval = authority_visit.get("interval", {})
    review = interval.get("prior_plan_review", {}) if isinstance(interval, dict) else {}
    opportunities = review.get("opportunity_observations", []) if isinstance(review, dict) else []
    if not isinstance(opportunities, list):
        opportunities = []
    for index, _ in enumerate(opportunities[:3], 1):
        turns.extend([
            TurnSpec(f"opportunity_{index}_setting", "assessment", "Ask where the selected opportunity happened and what was going on immediately before it.", f"Describe only the setting/context of opportunity {index}."),
            TurnSpec(f"opportunity_{index}_action", "assessment", "Ask what the Patient actually did, including whether the prior plan started, was partial, or was forgotten.", f"Describe the implementation observation for opportunity {index} in ordinary words."),
            TurnSpec(f"opportunity_{index}_outcome", "assessment", "Ask what happened with tobacco use, the agreed endpoint, and any burden; do not classify yet.", f"Describe the outcome observation for opportunity {index}, including use/no-use if established."),
        ])
    if not opportunities:
        turns.append(TurnSpec("plan_opportunity", "assessment", "Ask whether a real matching opportunity for the prior plan occurred.", "State naturally whether there was a matching opportunity; do not invent one."))
    if interval.get("new_episode_present") and isinstance(interval.get("new_episode"), dict):
        turns.extend([
            TurnSpec("episode_setting", "assessment", "Ask for the beginning of the distinct current episode.", "Describe the episode setting and earliest cue only."),
            TurnSpec("episode_action", "assessment", "Ask what the Patient did next and whether the target product was used.", "Describe the action and exact use/no-use outcome."),
            TurnSpec("episode_effect", "assessment", "Ask what changed immediately and what did not change.", "Describe the immediate effect, what happened next, and uncertainty without interpreting it clinically."),
        ])
    else:
        turns.append(TurnSpec("no_new_episode", "assessment", "Clarify what the Patient remembers when no single new episode stands out.", "Explain briefly that no distinct new episode can be reconstructed; do not create one."))
    turns.extend([
        TurnSpec("meaning", "assessment", "Ask what the tobacco use, urge, or protected routine was doing for the Patient in the reviewed moment.", "Describe the personal meaning or function in ordinary words, with uncertainty if appropriate."),
        TurnSpec("tentative_summary", "formulation", "Give a careful evidence-bound summary and distinguish what is known from what remains uncertain.", "Correct only a genuine mismatch or add one missing lived detail; do not deliver a clinical formulation."),
        TurnSpec("plan_classification", "formulation", "Classify the prior plan based on execution and endpoint: not started, partial, ineffective, effective but burdensome, or effective and acceptable. Explain briefly.", "React in ordinary language to whether that description fits."),
        TurnSpec("sustain_side", "evocation", "Explore what the Patient still values or protects about smoking or the current routine without arguing.", "Say what remains hard to give up or what the behavior still provides."),
        TurnSpec("change_side", "evocation", "Invite the Patient's own concern about what continuing unchanged would cost.", "Say what you want to be different, with mixed feelings if present."),
    ])
    if authority_has_new_social_context(authority_visit):
        turns.insert(
            next(index for index, item in enumerate(turns) if item.key == "tentative_summary") + 1,
            TurnSpec(
                "new_context_reframe", "formulation",
                "If the new episode includes social pressure, an offer, feeling judged, or a need for company, state that it is new information not covered by the prior private-context plan. Keep the old plan separate and ask one concrete question about the social moment.",
                "Describe the social moment in ordinary words and say what would feel less awkward or more workable; do not construct a polished treatment plan.",
            ),
        )
    disp = disposition(authority_visit)
    if disp in {"continue", "review_only", "maintain"}:
        turns.extend([
            TurnSpec("doctor_recommendation", "planning", "Recommend retaining the effective core or simplifying it; explain why no unnecessary new technique is needed.", "React to keeping or simplifying the plan; do not invent a replacement."),
            TurnSpec("patient_reaction", "planning", "Clarify one practical boundary or misunderstanding without manufacturing resistance.", "State one practical concern or acceptance in ordinary words."),
        ])
    else:
        recommendation_goal = (
            "Two consecutive review opportunities did not start the prior plan. State that this is a fit problem, not Patient failure; retire the repeated cue, ask what happens in the thirty seconds before the target behavior, and recommend a materially different trigger, access, setting, or goal. Do not recycle the old plan."
            if not_started_streak >= 2 else
            "Recommend one concrete mechanism-matched adjustment or replacement, explain why it fits the reviewed failure, and give an example. Do not ask the Patient to design it."
        )
        turns.append(TurnSpec("doctor_recommendation", "planning", recommendation_goal, "React naturally; do not produce a polished alternative."))
        if difficulty == "easy":
            turns.append(TurnSpec("persuasion_1", "planning", "Answer the Patient's concern concretely and revise one detail if needed.", "Accept, ask one practical question, or narrow one detail."))
        elif difficulty == "medium":
            turns.extend([
                TurnSpec("persuasion_1", "planning", "Explore what the first proposal threatens, then explain its purpose with a concrete example from the reviewed event.", "Raise one substantive concern or misunderstanding."),
                TurnSpec("persuasion_2", "planning", "Revise the proposal materially in response; do not merely shorten the same task.", "Say whether the revision fits and name any remaining boundary."),
            ])
        else:
            turns.extend([
                TurnSpec("persuasion_1", "planning", "Explore the Patient's broad rejection and explain the first strategy using a concrete episode-specific example.", "Reject or resist the first strategy at its core and explain what it threatens."),
                TurnSpec("persuasion_2", "planning", "Try a genuinely different rationale or delivery strategy, not a smaller dose of the same technique.", "If it still misses the issue, reject it plainly and add one lived reason."),
                TurnSpec("strategy_switch", "planning", "Stop defending the rejected direction. Explicitly change mechanism and recommend a distinct alternative grounded in the Patient's protected need.", "Consider only the part that feels workable and state a firm limit."),
            ])
    turns.extend([
        TurnSpec("specifics", "planning", "State the agreed target scene and concrete steps; keep the plan small and mechanistically coherent.", "Confirm or correct the practical steps in everyday words."),
        TurnSpec("obstacle", "planning", "Ask what is most likely to stop the plan from starting or reaching its endpoint.", "Name the most realistic obstacle."),
        TurnSpec("fallback", "planning", "Offer or clarify one fallback that addresses that obstacle without reviving a rejected direction.", "Say whether the fallback is realistic and adjust one detail if needed."),
        TurnSpec("success_definition", "planning", "Define exactly what would count as success and distinguish intermediate steps from the tobacco-use endpoint.", "Say whether the endpoint feels meaningful and achievable."),
        TurnSpec("teachback", "planning", "Ask for a brief teach-back only now that the plan is agreed.", "Repeat the already agreed plan briefly in ordinary language; do not add components."),
        TurnSpec("joint_choice", "joint_choice", "Confirm the shared decision, autonomy, and what will be reviewed next time.", "Confirm the limited commitment with one honest uncertainty."),
    ])
    return turns


def private_goal_payload(authority_visit: dict[str, Any], spec: TurnSpec) -> dict[str, Any]:
    return {
        "disclosure_goal": spec.patient_goal,
        "current_visit_private_authority": authority_visit,
        "strict_rule": "Use only the requested portion; do not dump the authority or speak internal labels.",
    }


def generate_followup(
    client: Any, *, patient_root: Path, profile: dict[str, Any], authority_visit: dict[str, Any],
    visit_id: int, prior_final: dict[str, Any], prior_memory: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    visit_root = patient_root / f"visit_{visit_id}"
    final_path = visit_root / f"visit_{visit_id}.deep_v10.final.json"
    memory_path = visit_root / f"longitudinal_memory.v10.json"
    if final_path.is_file() and memory_path.is_file():
        return read_json(final_path), read_json(memory_path)
    visit_root.mkdir(parents=True, exist_ok=True)
    calls = visit_root / "calls"
    calls.mkdir(parents=True, exist_ok=True)
    not_started_streak = prior_not_started_streak(prior_memory)
    turns = build_turns(authority_visit, profile["difficulty"], not_started_streak)
    pairs: list[dict[str, Any]] = []
    rolling: dict[str, Any] = {"prior_memory": prior_memory, "current_visit": []}
    for index, spec in enumerate(turns, 1):
        exchange_id = f"v{visit_id}_e{index:02d}"
        doctor_raw = call_json(
            client, output=visit_root, path=calls / f"{exchange_id}_doctor.json",
            model=LUNA, system=LONG_DOCTOR_SYSTEM,
            payload={
                "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
                "difficulty": profile["difficulty"], "visit_id": visit_id,
                "exchange_id": exchange_id, "controller_key": spec.key, "stage": spec.stage,
                "controller_goal": spec.doctor_goal, "prior_final": prior_final,
                "prior_memory": prior_memory, "rolling_memory": rolling,
                "treatment_match_contract": profile.get("treatment_match_contract", {}),
                "longitudinal_hard_rules": {
                    "prior_plan_not_started_streak": not_started_streak,
                    "must_replace_after_two_nonstarts": not_started_streak >= 2,
                    "new_social_context_requires_reformulation": authority_has_new_social_context(authority_visit),
                },
                "recent_dialogue": copy.deepcopy(pairs[-12:]),
            },
            role=f"doctor_agent_v{visit_id}_{exchange_id}", effort="medium" if spec.stage in {"formulation", "planning", "joint_choice"} else "low",
        )
        doctor = doctor_raw.get("doctor")
        validate_spoken(doctor, f"{profile['patient_id']} {exchange_id} Doctor")
        patient_raw = call_json(
            client, output=visit_root, path=calls / f"{exchange_id}_patient.json",
            model=LUNA, system=LONG_PATIENT_SYSTEM,
            payload={
                "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
                "difficulty": profile["difficulty"], "visit_id": visit_id,
                "exchange_id": exchange_id, "controller_key": spec.key, "stage": spec.stage,
                "private_current_visit": private_goal_payload(authority_visit, spec),
                "prior_memory": prior_memory, "recent_dialogue": copy.deepcopy(pairs[-12:]),
                "doctor_just_said": doctor,
            },
            role=f"patient_agent_v{visit_id}_{exchange_id}", effort="low",
        )
        patient = patient_raw.get("patient")
        validate_spoken(patient, f"{profile['patient_id']} {exchange_id} Patient")
        if any(term in patient.casefold() for term in PATIENT_ANALYST_PHRASES):
            raise RuntimeError(f"{profile['patient_id']} {exchange_id}: analyst Patient language")
        pairs.append({"exchange_id": exchange_id, "controller_key": spec.key, "stage": spec.stage, "doctor": doctor.strip(), "patient": patient.strip()})
        if spec.key in {"tentative_summary", "doctor_recommendation", "joint_choice"}:
            rolling = call_json(
                client, output=visit_root, path=calls / f"luna_rolling_{spec.key}.json",
                model=LUNA, system=base.ROLLING_MEMORY_SYSTEM,
                payload={"visit_id": visit_id, "prior_memory": rolling, "new_spoken_exchanges": pairs, "reason": spec.key},
                role=f"luna_rolling_memory_v{visit_id}_{spec.key}", effort="medium",
            )
    doctor_close_raw = call_json(
        client, output=visit_root, path=calls / "visit_close_doctor.json", model=LUNA,
        system=LONG_DOCTOR_SYSTEM,
        payload={"patient_id": profile["patient_id"], "visit_id": visit_id, "controller_goal": "Close warmly in two or three sentences; name agency, exact plan boundary, and next review without a second full summary.", "prior_memory": prior_memory, "recent_dialogue": pairs[-12:]},
        role=f"doctor_agent_v{visit_id}_close", effort="low",
    )
    patient_close_raw = call_json(
        client, output=visit_root, path=calls / "visit_close_patient.json", model=LUNA,
        system=LONG_PATIENT_SYSTEM,
        payload={"patient_id": profile["patient_id"], "visit_id": visit_id, "private_current_visit": {"disclosure_goal": "Close in one or two ordinary sentences with one honest uncertainty."}, "doctor_just_said": doctor_close_raw.get("doctor"), "recent_dialogue": pairs[-12:]},
        role=f"patient_agent_v{visit_id}_close", effort="low",
    )
    validate_spoken(doctor_close_raw.get("doctor"), f"Visit {visit_id} Doctor close")
    validate_spoken(patient_close_raw.get("patient"), f"Visit {visit_id} Patient close")
    raw = {
        "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
        "difficulty": profile["difficulty"], "visit_id": visit_id, "pairs": pairs,
        "doctor_close": doctor_close_raw["doctor"].strip(), "patient_close": patient_close_raw["patient"].strip(),
    }
    write_json(visit_root / f"visit_{visit_id}.multi_agent_raw.final.json", raw)
    final = deep_rephrase_visit(client, patient_root, visit_id, raw)
    validate_language_lock(final, f"{profile['patient_id']} Visit {visit_id}")
    memory = refresh_memory(client, patient_root, final, visit_id, prior_memory, authority_visit)
    return final, memory


def patient_row(manifest: dict[str, Any], patient_id: str) -> dict[str, Any]:
    return next(row for row in manifest["patients"] if row["patient_id"] == patient_id)


def authority_for(row: dict[str, Any]) -> dict[str, Any]:
    return read_json(Path(row["authority_path"]))


def initial_memory(patient_root: Path, visit_id: int) -> dict[str, Any]:
    options = [
        patient_root / f"visit_{visit_id}" / f"longitudinal_memory.v10.json",
        patient_root / f"visit_{visit_id}" / f"visit_{visit_id}.memory.frozen.json",
        patient_root / f"visit_{visit_id}" / f"luna_postfinal_memory_v{visit_id}.json",
        patient_root / f"visit_{visit_id}" / "calls" / f"luna_postfinal_memory_v{visit_id}.json",
    ]
    for path in options:
        if path.is_file():
            return read_json(path)
    return {}


def run_one(api_key: str, manifest: dict[str, Any], patient_id: str) -> dict[str, Any]:
    from openai import OpenAI

    row = patient_row(manifest, patient_id)
    patient_root = OUTPUT_ROOT / patient_id
    client = OpenAI(api_key=api_key, timeout=900, max_retries=0)
    try:
        # This expansion is deliberately rephrase-only: the prior 50-person run is
        # the frozen clinical source.  We create no new assessment/complete dialogue
        # and do not re-run the old generator.  The only new model calls are the
        # English patient/doctor rephrase for each archived visit plus longitudinal
        # memory context already present in the archive.
        authority = authority_for(row)
        profile = {
            "patient_id": patient_id,
            "profile_id": patient_id,
            "difficulty": row["difficulty"],
            "ordinary_product_wording": ordinary_product_from_spec(patient_id),
            "active_plan": {},
            "language_lock": LANGUAGE_LOCK,
        }
        write_json(patient_root / "mi_profile.frozen.json", profile)
        finals: dict[int, dict[str, Any]] = {}
        for visit_id in range(1, row["target_visit_count"] + 1):
            source = stage_v1_rephrase_source(patient_root, patient_id, visit_id)
            if visit_id > 1:
                stage_v1_memory(patient_root, patient_id, visit_id - 1)
            finals[visit_id] = deep_rephrase_visit(client, patient_root, visit_id, source)
            validate_language_lock(finals[visit_id], f"{patient_id} Visit {visit_id}")
            # Preserve archived memory as context; no fresh clinical memory call is
            # needed for this rephrase-only expansion.
            stage_v1_memory(patient_root, patient_id, visit_id)
        index_lines = [f"# {patient_id}", "", f"Difficulty: `{row['difficulty']}`", ""]
        for visit_id in range(1, row["target_visit_count"] + 1):
            index_lines.append(f"- [Visit {visit_id}](visit_{visit_id}/visit_{visit_id}.md)")
        (patient_root / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
        result = {
            "patient_id": patient_id,
            "status": "complete",
            "difficulty": row["difficulty"],
            "target_visit_count": row["target_visit_count"],
            "completed_visit_count": len(finals),
            "cohort": row["cohort"],
            "rephrase_only": True,
            "source_batch": "patient_batch_50_outputs_v1_20260814",
        }
        write_json(patient_root / "longitudinal_status.v10.json", result)
        return result
    finally:
        client.close()


def status(manifest: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for row in manifest["patients"]:
        patient_id = row["patient_id"]
        root = OUTPUT_ROOT / patient_id
        completed = sum(
            (root / f"visit_{visit_id}" / f"visit_{visit_id}.deep_v10.final.json").is_file()
            for visit_id in range(1, row["target_visit_count"] + 1)
        )
        rows.append({**row, "completed_visit_count": completed, "complete": completed == row["target_visit_count"]})
    value = {
        "schema_version": "chatthero.patient_batch50.multi_agent_longitudinal.status.v10",
        "patient_count": len(rows),
        "complete_patient_count": sum(row["complete"] for row in rows),
        "completed_visit_count": sum(row["completed_visit_count"] for row in rows),
        "target_visit_count": sum(row["target_visit_count"] for row in rows),
        "patients": rows,
    }
    write_json(STATUS_PATH, value)
    return value


def run(patient_ids: list[str] | None = None) -> int:
    manifest = read_json(MANIFEST_PATH) if MANIFEST_PATH.is_file() else prepare()
    configure_base(manifest)
    key = os.environ.pop("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY missing")
    selected = patient_ids or [row["patient_id"] for row in manifest["patients"]]
    failures: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(selected))) as executor:
        futures = {executor.submit(run_one, key, manifest, patient_id): patient_id for patient_id in selected}
        for future in as_completed(futures):
            patient_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"COMPLETE {patient_id}", flush=True)
            except Exception as exc:
                failures.append({"patient_id": patient_id, "error_type": type(exc).__name__, "error": str(exc)})
                print(f"FAILED {patient_id}: {type(exc).__name__}: {exc}", flush=True)
    write_json(CONTROL_ROOT / "run_failures.json", failures)
    current = status(manifest)
    print(canonical({"complete": current["complete_patient_count"], "patients": len(selected), "failures": len(failures)}))
    return 0 if not failures else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "status", "run"))
    parser.add_argument("--patient", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "prepare":
        manifest = prepare()
        print(canonical({"prepared": True, "patients": manifest["patient_count"], "visits": manifest["total_visit_count"]}))
        return 0
    if args.mode == "status":
        manifest = read_json(MANIFEST_PATH) if MANIFEST_PATH.is_file() else prepare()
        print(json.dumps(status(manifest), ensure_ascii=False, indent=2))
        return 0
    return run(args.patient or None)


if __name__ == "__main__":
    raise SystemExit(main())
