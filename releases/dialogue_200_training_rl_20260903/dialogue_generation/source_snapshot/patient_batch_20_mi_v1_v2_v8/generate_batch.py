from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
HERE = Path(__file__).resolve().parent
UTIL_PATH = (
    ROOT
    / "work/implementation/experiments/patient_hard_longitudinal_v7/generate_visits_1_2.py"
)
spec = importlib.util.spec_from_file_location("mi_batch_util", UTIL_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("could not load generation utilities")
util = importlib.util.module_from_spec(spec)
spec.loader.exec_module(util)


POOL_ROOT = ROOT / "work/patient_batch_30_full_longitudinal_by_patient_20260816"
OUTPUT_ROOT = ROOT / "work/patient_batch_20_mi_visit1_visit2_preview_v8_20260818"
SEED = 2026081808
SAMPLE_SIZE = 20
MAX_WORKERS = 10
LUNA = "gpt-5.6-luna"
SOL = "gpt-5.6-sol"

FORBIDDEN = tuple(util.FORBIDDEN_MEDICATION) + (
    "entry ritual",
    "social handoff",
    "the plan protected",
    "the plan missed",
    "treatment mechanism",
)

V1_CORE_KEYS = (
    "opening", "why_now", "current_status", "current_amount", "sustain_help",
    "sustain_story", "most_reluctant", "change_cost", "future", "double_reflection",
    "clarify_contradiction", "current_pattern", "context_1",
    "context_2", "context_3", "select_event", "event_before", "event_sequence_1",
    "event_sequence_2", "event_effect", "reflection_only", "event_after", "recent_skip",
    "tentative_summary", "patient_elaboration", "readiness", "elicit_idea", "develop_idea",
    "scope_preference", "goal_link", "permission", "provide_elicit", "specifics", "obstacle",
    "fallback", "rehearsal", "joint_choice",
)
V1_KEYS = V1_CORE_KEYS  # compatibility alias; runtime uses patient-specific dynamic keys

V2_KEYS = (
    "open", "choose_episode", "before", "sequence_1", "sequence_2", "meaning",
    "clarify", "reflection_only", "effect", "after", "second_attempt", "distinguish",
    "helped", "missed", "tentative_formulation", "ambivalence", "direction", "elicit_idea",
    "develop_idea", "goal_link", "permission", "provide_elicit", "patient_response",
    "obstacle", "fallback", "rehearsal", "review", "specifics", "joint_choice",
)

V1_DIFFICULTY_EXTRAS = {
    "easy": (
        "easy_concern", "easy_revision",
    ),
    "medium": (
        "medium_concern_1", "medium_revision_1", "medium_concern_2",
        "medium_revision_2", "medium_concern_3", "medium_revision_3",
    ),
    "hard": (
        "hard_boundary", "hard_option_set", "hard_option_response", "hard_develop_choice",
    ),
}

V2_DIFFICULTY_EXTRAS = {
    "easy": (),
    "medium": ("medium_followup_concern_1", "medium_followup_revision_1"),
    "hard": ("medium_followup_concern_1", "medium_followup_revision_1"),
}


LAST_SAMPLE = {
    "pt_656a8173f322025b", "pt_661091210a585e6a", "pt_95e19cbf64f0305b",
    "pt_a54629b3d9971f71", "pt_c31b6857236642ae", "pt_cfe3672e653ddd23",
    "pt_dfe28b81b9abaa5e", "pt_e9238d2327b20ec9", "pt_ee3865f12209e469",
    "pt_f77831e5bc949a30",
}

HISTORY_ROUTE_KEYS = {
    "origin": ("history_first_use", "history_after_first"),
    "progression": ("history_became_regular", "history_access_pattern"),
    "current_development": ("history_current_cue_start", "history_current_cue_change"),
    "recent_only": ("history_recent_change", "history_exception"),
}
HISTORY_ROUTE_CYCLE = (
    ("origin", "social_offer", "middle"),
    ("progression", "not_applicable", "early"),
    ("current_development", "not_applicable", "late"),
    ("origin", "self_initiated_purchase_or_curiosity", "early"),
    ("progression", "not_applicable", "middle"),
    ("recent_only", "not_applicable", "late"),
    ("origin", "household_access_or_uncertain", "late"),
    ("current_development", "not_applicable", "middle"),
    ("progression", "not_applicable", "late"),
    ("recent_only", "not_applicable", "early"),
)

V2_RESPONSE_CYCLE = ("accept", "modify", "accept", "reject", "modify")
V2_REPORTING_CYCLE = (
    "one_proper_plus_forgotten_moments",
    "one_clear_attempt_plus_one_partial_moment",
    "several_mixed_moments_no_total_count",
    "one_remembered_attempt_plus_other_unplanned_moments",
    "tried_on_and_off_with_one_episode_clear_enough_to_review",
)
V2_RESULT_CYCLE = (
    "natural_success_without_plan",
    "implementation_failure",
    "mechanism_failure",
    "effective_with_burden",
    "effective_and_acceptable",
)

RESTRICTED_DEFAULT_OBJECTS = ("kettle", "bag", "water")

MECHANISM_ACTION_FAMILIES = {
    "access_proximity": (
        "change_access_or_storage", "simplify_or_prepare_earlier",
    ),
    "social_offer_or_group_entry": (
        "brief_social_boundary_or_exit", "preserve_break_function",
    ),
    "uncertain_wait": (
        "structure_wait_without_losing_external_cues", "simplify_or_prepare_earlier",
    ),
    "protected_private_break": (
        "preserve_break_function", "brief_social_boundary_or_exit",
    ),
    "fatigue_or_forgetting": (
        "simplify_or_prepare_earlier", "change_immediate_sequence", "change_access_or_storage",
    ),
    "automatic_transition": (
        "change_immediate_sequence", "simplify_or_prepare_earlier", "change_access_or_storage",
    ),
    "short_term_relief": (
        "continue_or_competing_action", "change_immediate_sequence",
    ),
    "low_reward_or_empty_time": (
        "meaningful_activity", "change_immediate_sequence",
    ),
    "grief_or_personal_ritual": (
        "reconnection_or_ritual_replacement", "continue_or_competing_action",
    ),
    "abstinence_maintenance": (
        "lapse_recovery_or_optional_support", "continue_or_competing_action",
    ),
    "mixed_or_uncertain": (
        "single_patient_generated_experiment",
    ),
}

ACTION_FAMILY_MARKERS = {
    "change_access_or_storage": (
        "out of reach", "farther away", "different place", "move the", "put the", "leave the",
        "not beside", "across the room", "shelf", "drawer",
    ),
    "brief_social_boundary_or_exit": (
        "no thanks", "not now", "decline", "say no", "step away", "leave the conversation",
        "end the conversation", "rejoin", "walk away",
    ),
    "structure_wait_without_losing_external_cues": (
        "arrival", "boarding", "called", "visible", "within sight", "audio", "waiting area",
        "next update", "walk nearby", "stay close",
    ),
    "preserve_break_function": (
        "keep the break", "still take the break", "private break", "go outside", "sit outside",
        "talk with", "rest", "time away", "leave the task", "private pause", "keep a real pause",
        "keeping the break", "keeping the pause",
    ),
    "simplify_or_prepare_earlier": (
        "before", "earlier", "ahead of", "one step", "only step", "set up", "already ready",
    ),
    "change_immediate_sequence": (
        "first move", "start", "finish", "instead", "right after", "as soon as", "next thing",
        "leave the room", "keep going",
    ),
    "continue_or_competing_action": (
        "keep moving", "continue", "carry on", "stay with", "use my hands", "brief task",
        "step away", "leave the tool", "return to the repair", "return to the next step",
        "take a brief break", "keep the break", "keep the pause",
        "put one tool back", "one movement", "brief untimed break", "return without smoking",
        "until i arrive", "until the urge passes", "while i put", "while you put",
    ),
    "meaningful_activity": (
        "meaningful", "something i care", "hobby", "project", "call", "activity", "walk",
        "music", "draw", "read",
    ),
    "reconnection_or_ritual_replacement": (
        "reconnect", "remember", "ritual", "tradition", "message", "visit", "shared memory",
    ),
    "lapse_recovery_or_optional_support": (
        "one cigarette", "one use", "next cigarette", "stop at one", "optional support", "close call",
        "if i slip", "after a slip", "keep it from becoming", "return to not smoking",
        "remain smoke-free", "stay smoke-free", "stay quit", "without smoking",
        "optional backup", "quiet backup", "without a cigarette",
    ),
    "single_patient_generated_experiment": (
        "one time", "once", "small try", "try it", "i'll try", "i’ll try", "one situation",
        "one ordinary", "one natural", "next cleanup", "see what happens",
    ),
}

TREATMENT_MATCHER_SYSTEM = r"""
You are a private clinical-pattern matcher for a fictional motivational-interview sample. Read only the frozen source profile. Identify the best-supported proximal maintaining pattern for one Visit 1 treatment experiment before any concrete intervention is chosen. Do not select a favorite prop or generic coping tool first.

Choose exactly one primary_mechanism from:
access_proximity, social_offer_or_group_entry, uncertain_wait, protected_private_break, fatigue_or_forgetting, automatic_transition, short_term_relief, low_reward_or_empty_time, grief_or_personal_ritual, abstinence_maintenance, mixed_or_uncertain.

Choose primary_action_family from the supplied compatible family list for that mechanism. Match the function:
- easy access -> change access or storage;
- social offer/group entry -> brief boundary, end the offer, step away, or rejoin without requiring control of another person's property;
- uncertain waiting -> structure the wait while keeping arrival/call/boarding cues available;
- a legitimate private break -> preserve the break function rather than replacing it with more work;
- fatigue/forgetting -> reduce steps or prepare earlier;
- automatic transition -> change the immediate sequence at the exact cue;
- short-term relief -> a compatible competing/continuing response, without turning every urge into monitoring homework;
- low reward/empty time -> a meaningful activity, not a decorative delay;
- grief/personal ritual -> reconnection or a replacement ritual without forced disclosure;
- abstinence maintenance -> optional support or lapse-recovery protection, not over-treatment;
- truly mixed/uncertain -> one Patient-generated experiment that tests one hypothesis.

Copy 2-4 short evidence_quotes exactly from the source JSON. They must support the mechanism, not merely mention tobacco. State in plain_reason why the family fits those facts and in must_preserve what useful function or boundary treatment must not destroy. `allowed_default_objects` may contain kettle, bag, or water only when that exact object appears in an evidence quote and is functionally relevant. Otherwise return an empty list. Do not invent a new object.

Return JSON only with exactly: patient_id, profile_id, primary_mechanism, evidence_quotes, primary_action_family, plain_reason, must_preserve, allowed_default_objects.
""".strip()

PLAN_ENDPOINT_OVERRIDES = {
    "pt_656a8173f322025b": {
        "behavioral_endpoint": "Get through the seated urge without vaping nicotine.",
        "intermediate_steps": ["Change seated position once if that feels useful."],
        "success_definition": "The urge passes without vaping while ordinary activity continues.",
        "failure_definition": "Vaping during the seated urge means the endpoint was not reached.",
    },
    "pt_c31b6857236642ae": {
        "behavioral_endpoint": "Remain free of vaping through the reading pause while reading stays ordinary.",
        "intermediate_steps": [
            "If a vaping thought lingers or interrupts reading, turn on the kettle and return to the book."
        ],
        "success_definition": "The reading pause ends without vaping and reading remains ordinary.",
        "failure_definition": "Vaping during the reading pause means the endpoint was not reached.",
    },
    "pt_661091210a585e6a": {
        "behavioral_endpoint": "Reach breakfast without smoking.",
        "intermediate_steps": ["Shower.", "Get dressed."],
        "success_definition": "Success means reaching breakfast without smoking first.",
        "failure_definition": (
            "Smoking after showering or dressing but before breakfast means the plan started, "
            "but the endpoint was not reached."
        ),
    },
}


CASE_REQUIREMENTS = {
    "pt_656a8173f322025b": (
        "If the Patient does not perform the seated-position action but remains vape-free while the urge passes, "
        "treat that as natural success rather than a missed start. Explore the ordinary pause or continued activity "
        "that helped. A seated shift may remain optional if it was useful on another occasion, but it must not be "
        "made mandatory or receive a stronger reminder cue merely to improve adherence."
    ),
    "pt_427574089b2dabc8": (
        "Visible dialogue concerns cigarettes/smoking only; do not mention snus or another product. "
        "For abstinence maintenance, the closest-call answer must say where it happened, why it felt close, "
        "whether a cigarette was smoked, and what ended or contained the event. If Visit 2 contains one "
        "cigarette followed by renewed abstinence, the Doctor must ask what stopped it becoming another "
        "cigarette and preserve that recovery factor. If walking already helped, use ordinary walking only "
        "when needed and ask how to remain near transport; no step counts or laps."
    ),
    "pt_e4176f4bc1d5d698": (
        "The Patient's request for daily online live chats is an explicit agenda. The Doctor must ask what "
        "the Patient hopes to get from them and integrate one moderated-chat trial if it fits. If the Patient "
        "remains abstinent and one ordinary packing action works, do not invent repeated bag rearranging or "
        "another burden merely to create an adjustment."
    ),
    "pt_605387314fb57acc": (
        "In the opening, any videos must be introduced as 'some videos' or another explicit noun; "
        "never use 'his videos' without an antecedent. Washing the face or hands is an observed use cue, "
        "so it is forbidden as a treatment substitute. Build the Visit 1 plan around one selected long "
        "appointment wait: leave the nicotine item put away and unopened, and use one already-saved video "
        "during the first part of the wait. The behavioral endpoint is reaching the appointment without "
        "using nicotine. Visit 2 must say plainly whether that endpoint was reached and must not redefine "
        "a pause followed by use as success."
    ),
    "pt_644a6a3ee0122894": (
        "The Patient identifies the vape being beside them as the main obstacle during puzzle cleanup. "
        "Visit 1 must address that immediately: putting the vape on a shelf across the room is the primary "
        "step, while a brief pause is optional backup. Visit 2 must treat the no-vaping episode with greater "
        "distance as valuable natural evidence even if the timed pause was skipped; do not call it an unfair "
        "or worthless test."
    ),
    "pt_661091210a585e6a": (
        "Every hard-option-set item must directly address the first morning cigarette: changing where the "
        "cigarettes are kept, showering and dressing first, or defining a smoke-free period ending at breakfast. "
        "The Patient rejects relevant options naturally rather than saying 'I reject'. Define one unambiguous "
        "behavioral endpoint: reaching breakfast without smoking. Showering and dressing are intermediate steps, "
        "not a second success standard. Smoking after dressing but before breakfast means the plan started but the "
        "endpoint was missed. A reminder spoken the night before may say 'tomorrow'; after waking it must say "
        "'this morning' and 'until breakfast'. In Visit 2, if both disclosed mornings ended in smoking before "
        "breakfast, say that neither reached the endpoint, note which got farther, and examine the decision point "
        "after dressing; never call either one a completed plan or say a partially started morning was not used."
    ),
    "pt_c31b6857236642ae": (
        "The primary outcome is staying vape-free while reading remains ordinary, not kettle adherence. If the "
        "Patient does not start the kettle but reaches that endpoint, classify it as natural success without the "
        "plan. Ask what ordinary behavior helped. Keep reading for a brief passing thought; the kettle may remain "
        "optional only if the thought persists, disrupts reading, or the Patient feels close to vaping. Never turn "
        "the first passing thought into a mandatory kettle cue."
    ),
    "pt_7df93b120f6d0322": (
        "The usual outdoor route is a disclosed smoking cue and is forbidden as a treatment setting in both "
        "visits. The Visit 1 plan closes the message or papers completely, leaves that room, completes one "
        "specific kitchen task, and only then returns. If the first version is insufficient, Visit 2 changes "
        "task closure or setting; it must not merely extend five minutes to fifteen in the same smoking cue."
    ),
    "pt_dfe28b81b9abaa5e": (
        "A written log rejected in Visit 1 is a durable boundary and cannot be suggested again. Replace the "
        "abstract middle-of-day block with desk work from after lunch until about three; target the first break "
        "after lunch. If snuff stayed beside the chair and the pause was skipped, say the setup was not changed."
    ),
    "pt_f77831e5bc949a30": (
        "In Visit 2 attempt one, following the plan and not vaping meets the primary behavioral goal. Say that "
        "the plan worked on the no-vaping goal but imposed a burden by keeping attention fixed on the urge. "
        "Preserve the no-vaping result while dropping stationary ten-minute monitoring. If the device is not "
        "being carried, do not create a checking ritual: leave normally, keep moving toward the next obligation "
        "if an urge appears, and reassess once on arrival rather than continuously."
    ),
}


PROFILE_CORRECTION_INSTRUCTIONS = {
    "pt_f77831e5bc949a30": (
        "Remove bag, kettle, and water from the Visit 1 active plan and all Visit 1 planning beats. The source "
        "does not establish that any bag or checking ritual is clinically relevant. Keep the mechanism uncertain "
        "and use one Patient-generated experiment in one disclosed transition, with a clear no-vaping endpoint."
    ),
    "pt_605387314fb57acc": (
        "Remove bag, kettle, and water from the Visit 1 active plan and all Visit 1 planning beats. Preserve the "
        "selected appointment wait and saved-video idea. The item may simply remain put away and unopened; do "
        "not invent a container. Success is reaching the appointment without using nicotine."
    ),
}

SOL_CORRECTION_INSTRUCTIONS = {
    ("pt_ee3865f12209e469", 1): (
        "Before the Doctor explicitly offers tracking or writing, remove the Patient's defensive reference to "
        "tracking every smoking episode. Replace it with an ordinary scope statement such as keeping the plan "
        "to one departure and not making the whole day into a project. Preserve the later genuine response to "
        "the Doctor's explicit option set."
    ),
    ("pt_029db3779920c86b", 1): (
        "Before the Doctor explicitly offers a timer or counting, remove any Patient rejection of daily counts, "
        "tracking, or other unoffered techniques. Express the same boundary in ordinary language: one private "
        "episode and no general program. Preserve later objections only after the Doctor actually raises them."
    ),
    ("pt_e9ad72aacc0f4bf7", 1): (
        "Add one concise, plain-language Doctor explanation of why the Patient's puzzle-clue idea fits this "
        "Patient: the clearest disclosed cue is the pause between the last dish and wiping the counter, and one "
        "clue inserts an immediate competing action at that exact gap without claiming it is the whole cause. "
        "Do not add a new plan, prop, or assessment fact."
    ),
    ("pt_dc887343a06087b8", 2): (
        "Replace the Patient's analytic phrase 'I can't say it caused the urge' with ordinary uncertainty, such "
        "as not knowing whether the tight hands had anything to do with wanting tobacco. Preserve every event, "
        "outcome, plan component, and the one-mark burden reduction."
    ),
    ("pt_079d0a90f299ac7c", 1): (
        "The Patient has reported no smoking since quitting. Remove the invented phrase 'since that lapse'. "
        "Ask instead for the closest call since quitting and what helped the Patient get through it. Do not "
        "create a lapse, completed use, setting, or plan failure that the Patient has not disclosed."
    ),
    ("pt_079d0a90f299ac7c", 2): (
        "Keep the cigarette with an unrecalled setting separate from the later, clearly social urge. The Doctor "
        "must say that the social-exit plan cannot be judged against the cigarette because its setting is unknown. "
        "Only the later social urge can show hesitation before saying the exit sentence. Preserve the helpful "
        "lapse-recovery fact that returning to ordinary activity kept one cigarette from becoming more. Never "
        "fill in the missing setting or claim that both events missed the same plan step."
    ),
    ("pt_644a6a3ee0122894", 2): (
        "Reconstruct the two events exactly before interpreting them. In the clearest cleanup the Patient never "
        "moved the vape, picked it up, vaped, and completed cleanup. In another less precisely placed cleanup the "
        "vape happened to be farther away and the Patient did not vape. Call the first a missed start, and call "
        "the second a useful clue rather than proof that distance caused the outcome. Remove every Doctor sentence "
        "claiming the shelf move happened in the first event or that the Patient finished it without vaping. The "
        "revised plan may use the last puzzle piece as the cue, but its rationale must remain explicitly tentative."
    ),
    ("pt_1560e80a3837c907", 2): (
        "The Patient carried out the one-item step in both reported home-arrival episodes and smoked afterward. "
        "State plainly that initiation was not the problem and that folding one item is the same mechanism, not a "
        "real adjustment. Retire the one-item/fold-one-item response as the main plan. Develop a genuinely different, "
        "narrow access-boundary experiment for only the getting-home transition: keep cigarettes zipped away while "
        "the clothes are put away, then the restriction ends and the Patient decides. Preserve the lapse-recovery "
        "fact that each lapse stopped at one, and negotiate the Patient's concern that access not be controlled all "
        "evening. Do not turn the plan into an all-day rule."
    ),
    ("pt_d31b9507bd36f5c9", 2): (
        "Separate the two episodes accurately. The first was a missed start because the article was never opened. "
        "The second was partial but clinically meaningful execution: the Patient opened it, read the headline, and "
        "still lit the cigarette. Do not say neither episode tested anything. State that preparing the article earlier "
        "might improve starting but would not solve the evidence that reading alone was too weak once the urge was "
        "active. Retire reading as the sole mechanism and develop a one-route access boundary: keep the cigarettes "
        "closed until past the shop-front, limited to that short stretch."
    ),
    ("pt_d1cd94c09f574933", 2): (
        "Add one concise Doctor explanation in planning of why the lighter version fits: in the reviewed natural "
        "success, the Patient reached the no-smoking endpoint by continuing the ordinary chore without starting "
        "the one-item step, so ordinary continuation becomes primary and the one-item action stays optional. "
        "Do not add a technique or reintroduce breathing, a timer, or a written record."
    ),
    ("pt_d463cad6d0fa364d", 2): (
        "The Patient completed the window-and-audio pause in both reported screen periods, then used nicotine after "
        "returning to the same screen setting. State that initiation was not the problem and that merely moving the "
        "same pause earlier leaves the screen trigger unchanged. Preserve the private-break function, but change the "
        "mechanism: for one selected screen segment, keep the nicotine outside the room until that segment ends; the "
        "window and audio can remain the private break. Negotiate the concern about structuring the whole evening by "
        "limiting the experiment to one segment."
    ),
    ("pt_e9ad72aacc0f4bf7", 2): (
        "The puzzle was not started in either reported low-energy transition because it required setup and did not "
        "fit the existing flow. Treat repeated non-initiation as evidence of poor real-world fit, not a reason to keep "
        "repairing its setup. Retire the puzzle plan. Use the Patient's natural smoke-free clue instead: staying in "
        "motion and continuing cleanup. Develop a no-setup sequence after the last dish, such as keeping the towel in "
        "hand and immediately wiping one surface or putting away a few items, then deciding. Do not reintroduce the "
        "puzzle anywhere in the active plan."
    ),
    ("pt_427574089b2dabc8", 2): (
        "Remove any Doctor reoffer or renamed mention of the Visit 1 rejected breathing exercise and access "
        "change. The reviewed as-needed walking response worked, remained smoke-free, and had no burden, so keep "
        "it unchanged. The Doctor may explore what helped the Patient start walking, but must not add a technique."
    ),
}

V2_ADAPTER_CORRECTION_INSTRUCTIONS = {
    "pt_d31b9507bd36f5c9": (
        "The interval is an implementation failure: the agreed action was not started, so do not call the plan "
        "ineffective. The Patient already knows the core action. Remove a needless permission/advice setup that "
        "would merely repeat it. Explore why the start was missed and let the Patient move preparation earlier. "
        "Set clinician_contribution to none_needed and make permission/provide_elicit beats continue the Patient's "
        "own adjustment without asking the Doctor to restate it."
    ),
    "pt_936bdd6ba0efff79": (
        "Remove water, kettle, and bag from every Visit 2 treatment beat. Keep the setting-change idea of playing "
        "one selected review during an ordinary dishwashing period without naming a drink or container. The "
        "active plan behavioral_endpoint must exactly remain completing one selected online dip review without "
        "using dip; do not replace it with the pre-plan event's mapping purpose."
    ),
    "pt_f77831e5bc949a30": (
        "The Patient already supplies the complete lighter adjustment: leave normally, keep moving toward the "
        "next obligation if an urge appears, and do not create a checking ritual. Keep clinician_contribution "
        "exactly none_needed. Rewrite permission and provide_elicit so the Doctor only explores what helped and "
        "what could obstruct starting; the Patient must not invite another thought, tool, or strategy."
    ),
}


def history_assignment(patient_id: str) -> tuple[str, str, str]:
    ordered = sorted(sample_patients())
    index = ordered.index(patient_id)
    return HISTORY_ROUTE_CYCLE[index % len(HISTORY_ROUTE_CYCLE)]


def visit_keys(difficulty: str, visit_id: int, patient_id: str | None = None) -> tuple[str, ...]:
    if visit_id == 1:
        if patient_id is None:
            raise RuntimeError("Visit 1 keys require patient_id for dynamic history routing")
        route, _, position_name = history_assignment(patient_id)
        base_list = list(V1_CORE_KEYS)
        insert_after = {
            "early": "current_amount",
            "middle": "clarify_contradiction",
            "late": "context_3",
        }[position_name]
        insert_at = base_list.index(insert_after) + 1
        base_list[insert_at:insert_at] = HISTORY_ROUTE_KEYS[route]
        base = tuple(base_list)
    else:
        base = V2_KEYS
    extras = V1_DIFFICULTY_EXTRAS[difficulty] if visit_id == 1 else V2_DIFFICULTY_EXTRAS[difficulty]
    marker = "specifics" if visit_id == 1 else "obstacle"
    position = base.index(marker)
    return base[:position] + extras + base[position:]

V1_STAGES = {
    **{key: "engagement" for key in V1_CORE_KEYS[:4]},
    **{key: "evocation" for key in V1_CORE_KEYS[4:11]},
    **{key: "assessment" for key in V1_CORE_KEYS[11:23]},
    **{key: "formulation" for key in V1_CORE_KEYS[23:25]},
    **{key: "planning" for key in V1_CORE_KEYS[25:36]},
    **{key: "history" for keys in HISTORY_ROUTE_KEYS.values() for key in keys},
    "joint_choice": "joint_choice",
}

V2_STAGES = {
    **{key: "engagement" for key in V2_KEYS[:2]},
    **{key: "review" for key in V2_KEYS[2:14]},
    **{key: "formulation" for key in V2_KEYS[14:16]},
    **{key: "planning" for key in V2_KEYS[16:29]},
    "joint_choice": "joint_choice",
}

DOCTOR_GOALS_V1 = {
    "opening": "Greet the Patient and invite a brief introduction and purpose. Reveal no private profile fact.",
    "why_now": "Respond directly to the Patient's opening. If the purpose is still unclear, reflect what was said and ask what help is wanted. If the purpose is clear, reflect it and ask why it matters now. Never use vague 'this' without a spoken referent.",
    "current_status": "Clarify current use or abstinence in one open, non-menu question using the Patient's ordinary product wording.",
    "current_amount": "Use the exact status_followup question from the adapted profile and nothing else. For a currently abstinent Patient this is a recent high-risk-event question, never a current-amount question.",
    "sustain_help": "Ask what the target behavior still does for the Patient that matters. Do not name possible answers.",
    "sustain_story": "Give a short reflection without a question so the Patient continues with a concrete story.",
    "most_reluctant": "Use the exact active-use or abstinence-maintenance question supplied by the controller. Do not list options.",
    "change_cost": "After fully following sustain talk, ask what the behavior has started taking away.",
    "future": "Ask what would be most disappointing if nothing changed over the next three months.",
    "double_reflection": "Give one brief double-sided reflection and stop. No question.",
    "clarify_contradiction": "Clarify one ordinary phrase from the Patient's contradiction; do not interpret it.",
    "history_first_use": "Ask for the first-use story only because this patient's assigned history route calls for it. Ask openly and accept uncertainty; do not suggest that someone offered it or that waiting was involved.",
    "history_after_first": "Ask what made use happen again after the first occasion. Do not assume the first occasion explains the current pattern.",
    "history_became_regular": "Skip first-use history. Ask when use shifted from occasional to regular and request one concrete change in daily life or access.",
    "history_access_pattern": "Ask how obtaining or carrying the product changed as use became regular. Do not invent a social offer or waiting story.",
    "history_current_cue_start": "Skip first-use history. Ask when the current focal cue or routine first began to be linked with use.",
    "history_current_cue_change": "Ask how that current cue changed or spread over time, without treating it as the whole cause of use.",
    "history_recent_change": "Stay with recent history rather than origins. Ask what has changed in the pattern over the last weeks or months.",
    "history_exception": "Ask for a recent exception to the usual pattern and what was different. Do not ask about first use.",
    "current_pattern": "Summarize the early and current pattern using only facts already spoken. Ask whether the interpretation fits, but do not alter chronology or setting to create a correction.",
    "context_1": "Ask an open when-and-where question so the Patient, not the Doctor, discloses the first concrete context.",
    "context_2": "Name the first context using only the Patient's spoken words, then ask for one clearly contrasting context with an explicit noun rather than vague 'that'.",
    "context_3": "Name the two disclosed contexts, ask which happened most recently, and obtain a concrete time reference. Do not search mechanically for a third category and do not introduce a new context.",
    "select_event": "Let the Patient select one specific recent use, urge, lapse, or maintenance episode to reconstruct.",
    "event_before": "Ask what was happening immediately before the selected event.",
    "event_sequence_1": "Ask for the next concrete actions, one step at a time.",
    "event_sequence_2": "Clarify one turning point in the sequence.",
    "event_effect": "Ask what changed immediately and what did not.",
    "reflection_only": "Reflect the emerging distinction in one short statement. No question.",
    "event_after": "Ask what the Patient noticed later, after the immediate effect passed.",
    "recent_skip": "Ask about one recent moment of considering a different choice; do not inventory quit attempts.",
    "tentative_summary": "Summarize only facts the Patient already stated, then offer one explicitly tentative interpretation. Never deliberately misstate setting, chronology, action, amount, or outcome to manufacture correction.",
    "patient_elaboration": "Reflect the Patient's agreement or added nuance without a question. The Patient may elaborate, but this beat must not depend on correcting a simple Doctor factual error.",
    "readiness": "Ask whether to continue understanding or begin one small plan. This is agenda-setting, not outsourcing clinical expertise.",
    "elicit_idea": "Ask what the Patient has already imagined trying.",
    "develop_idea": "Explore why one part fits and another part may not. Do not complete the plan for the Patient.",
    "scope_preference": "Ask what must stay simple or private for this direction to fit. Do not name techniques, invite a rejection list, or introduce an option menu.",
    "goal_link": "Ask what result would count as genuine movement toward the Patient's stated change goal.",
    "permission": "First judge whether the Patient's idea already contains a cue, action, and setting. If it does, do not ask permission to repeat it; affirm it and ask what could stop it from starting. Ask permission only when one genuinely missing practical component remains.",
    "provide_elicit": "Never repackage the Patient's own complete idea as clinician advice. If a genuinely missing component was identified, add only that new component and explain its fit. Otherwise examine the first likely obstacle without restating the plan.",
    "specifics": "Co-construct scene, action, dose/timeframe, and behavioral boundary without reading a ledger.",
    "obstacle": "Ask what real circumstance is most likely to derail the plan.",
    "fallback": "Let the Patient shape a fallback that does not moralize a missed attempt.",
    "rehearsal": "Role-play one key moment only, in the Patient's own words.",
    "joint_choice": "Summarize authorship, plan, obstacle, fallback, and review point compactly; ask for limited commitment.",
}

DOCTOR_GOALS_V2 = {
    "open": "Welcome the Patient back and ask broadly how the plan went. Do not recite the plan, state an attempt count, or reveal any result or setting.",
    "choose_episode": "Follow the Patient's free report. Ask for the first concrete occasion the Patient is ready to describe, without calling it one of two attempts or naming its result.",
    "before": "Ask for the concrete circumstances immediately before that episode.",
    "sequence_1": "Ask for the first actions in sequence.",
    "sequence_2": "Clarify the moment where the prior plan met real life.",
    "meaning": "Ask what one action or non-action meant at that moment, without offering choices.",
    "clarify": "Clarify one Patient phrase narrowly.",
    "reflection_only": "Make a short reflection and stop. No question.",
    "effect": "Ask what the plan changed and did not change.",
    "after": "Ask what became clear afterward.",
    "second_attempt": "Ask whether there was another relevant moment. If the plan was not started, identify the missed start and ask what got in the way; do not call the plan ineffective.",
    "distinguish": "Compare the representative moments the Patient actually disclosed, without implying they were the only attempts or a designed two-case comparison.",
    "helped": "Ask what the old direction did preserve or help.",
    "missed": "Classify from disclosed facts in this order: first determine whether the behavioral endpoint was reached, then whether the planned action started and whether intermediate steps were completed. No planned action plus endpoint reached is natural success, not an initiation failure. No action plus missed endpoint is an initiation problem. A started action plus missed endpoint is a mechanism failure or partial execution that must be examined at the exact breakdown point. A reached endpoint with burden means preserve the success and remove burden; a reached endpoint without burden is retainable. State the distinction plainly.",
    "tentative_formulation": "Offer a concise new understanding based only on disclosed facts. Frame interpretation tentatively, but never misstate a simple fact so the Patient has to correct it.",
    "ambivalence": "Give one double-sided reflection grounded in the new learning. No question.",
    "direction": "Use the disclosed result: after natural success without the planned action, identify what ordinary behavior already worked and de-escalate the old action to an optional backup or remove it; explore a start cue only when nonexecution and a missed endpoint occurred; switch logic after mechanism failure; remove burden while preserving success; or retain an effective acceptable plan. Do not require a new plan in every follow-up.",
    "elicit_idea": "Ask for the Patient's first idea.",
    "develop_idea": "Explore what fits and what feels wrong.",
    "goal_link": "Ask how the revision would connect to the Patient's actual change goal.",
    "permission": "If the Patient has already supplied a workable cue, action, and setting, affirm the idea and ask what could still derail it; do not ask permission merely to repeat it. Ask permission only when the conversation has exposed one genuinely missing component.",
    "provide_elicit": "Do not restate a Patient-authored adjustment as Doctor advice. Add one genuinely new, evidence-linked detail only if a missing component remains. Otherwise use this turn to test initiation or a real obstacle. If the effective plan remains unchanged, affirm that result instead of inventing advice.",
    "patient_response": "Respond naturally to the Patient's actual reaction to the clinician contribution. If accepted, develop it; if modified, follow the modification; if rejected, say okay once, drop it, and elicit another route. Never stage a ceremonial promise not to mention it again.",
    "obstacle": "Ask for the most likely real-world obstacle.",
    "fallback": "Let the Patient define the fallback.",
    "rehearsal": "Rehearse one difficult moment only.",
    "review": "Define one plain behavioral outcome and retain/adjust/stop criteria without turning daily life into a counting or monitoring project.",
    "specifics": "Confirm cue, action, timeframe, boundary, and fallback concisely; invite one correction.",
    "joint_choice": "Summarize the new learning, visible strategy change, Patient-owned plan, and limited commitment without another full recap.",
}

DOCTOR_GOALS_V1.update({
    "easy_concern": "Invite the Patient's one genuine concern about the emerging plan. Do not defend the plan.",
    "easy_revision": "Use the concern to make one material adjustment and check that the Patient still owns the result.",
    "medium_concern_1": "Invite the first practical or relational concern; do not offer a menu.",
    "medium_revision_1": "Help the Patient materially revise the plan in response to the first concern.",
    "medium_concern_2": "Test a different real-life boundary and let a second concern emerge.",
    "medium_revision_2": "Revise a different component rather than shrinking or repeating the first answer.",
    "medium_concern_3": "Test the remaining fit problem in a concrete scene.",
    "medium_revision_3": "Let the Patient make the third meaningful modification and affirm the authorship.",
    "hard_boundary": "Reflect only boundaries the Patient has actually stated. Ask permission to compare a few directly relevant approaches; never add named refusals on the Patient's behalf.",
    "hard_option_set": "Offer two or three genuinely different, concrete, non-medication options, all directly tied to the selected event and its identified cue or function. Explain each briefly. Never add unrelated options merely to manufacture rejection.",
    "hard_option_response": "Let the Patient react naturally after hearing the options. The Patient may reject at least two relevant options, but must not reject any technique that was not just offered. Do not ask the Patient to classify them and do not persuade after a no.",
    "hard_develop_choice": "Acknowledge the rejected option once, leave it out, and develop only the Patient's chosen direction. Do not add another exchange whose sole purpose is confirming that the rejection is permanent.",
})

DOCTOR_GOALS_V2.update({
    "easy_followup_concern": "Invite one concrete concern about the revised plan.",
    "easy_followup_revision": "Make one material Patient-led adjustment.",
    "medium_followup_concern_1": "Test the first practical fit problem in the revision.",
    "medium_followup_revision_1": "Materially revise one component in response.",
    "medium_followup_concern_2": "Test a distinct social, timing, or burden concern.",
    "medium_followup_revision_2": "Revise a different component without repeating the prior solution.",
    "medium_followup_concern_3": "Test the remaining likely failure point.",
    "medium_followup_revision_3": "Let the Patient make the third meaningful adjustment.",
})

PROFILE_ADAPTER_SYSTEM = r"""
You are a private simulation-profile adapter. Convert one frozen patient enrichment into a coherent two-visit motivational-interview profile. This creates synthetic dialogue facts for a fictional sample; it must preserve every source-grounded fact and uncertainty and must not contradict the target product, current status, amount boundary, or goal boundary.

The request contains a frozen `treatment_match_contract` produced before any intervention was chosen. It is mandatory. Build the selected event and current contexts so the Patient can naturally disclose the contract's evidence, then keep the Visit 1 active plan inside `primary_action_family`. The plan must respond to the identified function rather than choosing a convenient prop first and inventing a reason afterward. Kettle, bag, and water are prohibited treatment objects unless they appear in `allowed_default_objects`. Even when allowed, explain their functional role rather than treating them as universal substitutes.

Do not copy any old dialogue. Build a distinct ordinary-life narrative from supplied source facts and bounded affordances. Follow `required_history_route`, `required_history_archetype`, and the supplied V1 keys exactly. Only route `origin` asks about first use. `progression` asks how use became regular, `current_development` asks when a present cue formed, and `recent_only` stays with recent change and exceptions. Never add a first-use story to a non-origin route. The origin route is not automatically causal: assess the present pattern separately. Across this cohort only the `social_offer` archetype may involve another person offering tobacco; even there, do not default to waiting, standing around, filling an empty gap, or “having something to do.” The other origin archetypes must be meaningfully different. Label synthetic facts only in private provenance. The Patient speaks normally and never calls a memory synthetic or unconfirmed. Do not invent sensitive diagnoses, crimes, trauma, or identities. Use ordinary product wording only when supported. Never make the Patient defensively list products they do not use.

Use `required_difficulty` exactly; it comes from frozen lineage. Easy includes one genuine concern about a component already discussed. Medium includes three distinct concerns that produce three meaningful revisions to already-discussed components. Hard includes rejection of at least two clinically relevant options in one concise, permission-based choice set. A Patient may reject a named timer, log, alert, another person, access change, water, or breathing exercise only after the Doctor has actually proposed it in the spoken conversation. Never pre-load refusals into earlier beats. Every option must address the selected event's actual cue, function, or sequence; never insert an unrelated option to manufacture resistance. Once the Patient says no, the option becomes a durable exclusion and cannot be reoffered, renamed, or shrunk unless new information makes reconsideration clinically relevant and the Doctor explicitly explains that reason and obtains permission. Preserve current abstinence when present.

Use one ordinary product expression only, such as smoking, cigarettes, vaping, snuff, snus, or nicotine. `ordinary_product_wording`, `current_status`, `current_amount_question`, and `current_amount_answer` must each be a natural spoken-language string, never an object, qualifier ledger, synonym list, or research note. The two `current_amount_*` field names are legacy schema names: when the Patient is currently using, they contain an ordinary amount question and answer; when the Patient is abstinent, they must instead contain a recent high-risk-event question and a concrete answer about the closest urge, whether use occurred, and what prevented or ended it. Never ask a currently abstinent Patient how much they are using now. Never say “the Patient reports,” “not independently confirmed,” “no product conversion,” or “the exact product remains unspecified” in these fields.

If the source does not settle whether the Patient is currently using or whether a lapse occurred, choose one coherent bounded-synthetic status for this fictional visit and record that choice privately in provenance. The spoken status must be clear and consistent across both visits: for example, either “I have not smoked since I stopped three weeks ago” or “I had one slip last Friday and have not smoked since,” never repeated uncertainty about whether any use happened.

Visit 1 must include: natural opening; one concrete Patient agenda; a direct Doctor response to that agenda; present status without duplicate amount; the abstinent-risk or current-amount branch without “what kind”; sustain talk before change talk; only the assigned history route at its assigned position; two distinct current/recent contexts; one detailed event; uncertainty; an accurate tentative summary without a manufactured correction; Patient-generated idea before clinician input; exactly one main evidence-supported treatment direction with no more than three concrete steps; obstacle, fallback, rehearsal, and a result tied to the Patient's goal. If the Patient requests live chat, group support, a program, or another resource, the Doctor must first ask what the Patient hopes it would provide and the plan must address the request rather than ignoring it. The `context_3` beat compares only the first two contexts and lets the Patient identify the more recent one. Rejected directions do not count as selected plans.

An event that occurred before the Visit 1 plan was created is a baseline pattern, never a failed treatment attempt and never a failure to meet a future goal. The Visit 1 plan should test one main mechanism at a time; do not bundle access change, reading, timing, route monitoring, and multiple contingencies into one first experiment.

Before writing beats, freeze `explicit_outcomes`. The focal Visit 1 event and each of the two representative Visit 2 anchors must state in plain facts whether target-product use occurred, whether the plan was followed, whether the primary behavioral goal was met, what that goal was, and any burden or side effect. These anchors are examples for continuity, never an attempt total. Do not leave “whether use occurred” uncertain when the Patient otherwise remembers the event sequence. Preserve uncertainty only about details a person could plausibly forget, such as exact time or total daily amount.

Visit 2 occurs after an ordinary interval containing one or more relevant moments. The two explicit outcome records are representative anchors for private continuity; they are not the total number of attempts and must never make every Patient say “I tried it twice” or describe “two experiences to compare.” Follow `required_v2_reporting_style`: some Patients tried the plan properly once and forgot on other occasions; some remember one clear attempt and one partial moment; some tried it on and off without giving an exact count. The Doctor begins broadly and learns every result from Patient speech in chronological order.

Use `required_v2_result_classification` exactly. Always judge the behavioral endpoint before adherence to an intermediate action. For `natural_success_without_plan`, the Patient did not start the planned action but still reached the endpoint: identify the ordinary behavior that helped, do not call this an initiation failure, and de-escalate the unused intervention to an optional backup or remove it. For `implementation_failure`, the selected episode did not start the plan and the endpoint was missed: investigate why initiation failed, do not call the plan ineffective, and normally retain it or add only a directly relevant start cue. For `mechanism_failure`, the Patient started or followed the plan but the behavioral endpoint was missed: say plainly what the old action failed to change and switch the action, setting, or treatment logic rather than merely extending time or lowering frequency. For `effective_with_burden`, separate the achieved behavioral goal from its cost, retain the effective part, and remove the burdensome component. For `effective_and_acceptable`, the plan worked and the burden was acceptable: it is clinically valid to retain the plan unchanged and spend the visit understanding why it worked and how to continue it. Never force a new plan into every Visit 2.

`visit2_interval` may include at most one clinician contribution tied to newly disclosed information and absent from `rejected_directions`. Set clinician_contribution to the exact string `none_needed` when the Patient already supplies cue, action, and setting. In that case the Doctor must affirm and examine obstacles, never ask permission merely to repeat the Patient's idea. Otherwise the contribution must name one genuinely new component. Use `required_v2_response_style` naturally; rejection is not mandatory. If rejected, the Doctor says okay once and changes conversational strategy. Do not spin a wheel of unrelated techniques.

The `patient_specific_requirements` supplied in the request are mandatory clinical continuity constraints. They prevent known cue-as-treatment errors, abstract settings, outcome redefinition, and cross-visit rejection failures. Incorporate them into the private beats and active plan without quoting them as rules. A Patient-generated idea must start with one ordinary action; never make the Patient suddenly propose a timer, a numbered chore list, and messaging another person as one elaborate bundle merely so the Doctor can delete pieces later. Use concrete objects and acts—turn on the kettle, zip the item inside the bag, put it on the shelf—not abstractions such as “touch the breakfast things,” “ordinary action,” or “closed nicotine.”

Patient-beat content is private guidance, not final dialogue. Give each beat a length_hint of brief, medium, or story. At least one third must be brief. Do not write clinical phrases such as mechanism, formulation, entry ritual, social handoff, plan protected, or plan missed in Patient content. No cessation-medication content.

The request also supplies `required_v2_reporting_style` and `required_v2_result_classification`; they are private controller requirements, not extra output keys. Make the Visit 2 opening beat follow the reporting style and make `visit2_attempt_1` match the required result classification exactly.

Return JSON only with exactly these top-level keys:
patient_id, profile_id, difficulty, v2_clinician_input_response, ordinary_product_wording, current_status, current_amount_question, current_amount_answer, main_goal, provenance, ordinary_life, communication, ambivalence, history, current_contexts, patient_agenda, selected_event, explicit_outcomes, rejected_directions, selected_plan_count, active_plan, visit2_interval, v1_patient_beats, v2_patient_beats.

`patient_agenda` has exactly spoken_request, doctor_followup, treatment_relevance, must_address. It must reflect what the Patient actually wants from the visit in ordinary language. `must_address` is true when a concrete resource or modality is requested. The opening beat introduces it naturally; the why_now beat allows the Doctor to follow it before moving on.

`active_plan` has exactly main_action, behavioral_endpoint, scope, main_mechanism, action_family, evidence_link, status. For Visit 1, action_family exactly equals the contract's primary_action_family. `evidence_link` explains in plain language which disclosed cue or function makes this action suitable. The active plan may not contain a prohibited default object.

`v2_clinician_input_response` must exactly equal `required_v2_response_style`. `explicit_outcomes` must be an object with exactly `visit1_selected_event`, `visit2_attempt_1`, and `visit2_attempt_2`. Each value is an object containing `plan_started` (true/false/not_applicable), `intermediate_steps_completed` (true/false/not_applicable), `plan_followed` (true/false/not_applicable), `target_use_outcome` (used/no_use/reach_without_use), `primary_behavioral_goal`, `primary_goal_met` (true/false/not_applicable), `burden_or_side_effect`, and `plain_fact`. Intermediate-step completion never substitutes for reaching the behavioral endpoint. `plain_fact` must be a direct first-person fact suitable for ordinary Patient speech. `rejected_directions` must be a list of concise direction labels actually rejected in Visit 1 and treated as durable boundaries in Visit 2.

`v1_patient_beats` must contain every supplied V1 key exactly once; `v2_patient_beats` every supplied V2 key exactly once. Every beat value is {"content":"...","length_hint":"brief|medium|story"}. Do not put a named treatment refusal in a Patient beat before the corresponding Doctor option appears.
""".strip()

VISIT2_ADAPTER_SYSTEM = r"""
You are the private Visit 2 continuity adapter. Visit 1 is already finalized. Build the fictional interval and Visit 2 Patient beats only from the frozen Visit 1 final dialogue, its exact final-plan snapshot, its cumulative memory, and stable patient facts. Never use the provisional Visit 2 content from the earlier profile.

Preserve the frozen `treatment_match_contract`. The revised `active_plan.action_family` must remain in `compatible_action_families`. A mechanism failure may switch to another compatible family only when the review explains what the old family failed to change. An implementation failure normally changes preparation or initiation rather than pretending the mechanism failed. Kettle, bag, and water remain prohibited unless the contract explicitly allows them.

The exact `final_plan_snapshot` is the authority for what was agreed. Quote 2–6 short Patient plan statements verbatim in `visit1_plan_patient_quotes`; every quote must occur in that snapshot. An interval action absent from the snapshot is forbidden. For this cohort `allow_self_added_action` is false unless explicitly supplied as true; when false, `self_added_actions` must be empty. Never invent an extra action or burden merely so Visit 2 can remove it. Copy `rejected_directions` exactly and never put them back into a clinician option set.

Use `required_v2_reporting_style` naturally; two representative outcome anchors are not a total attempt count. Use `required_v2_result_classification` as a design target, but the actual outcome fields must remain internally consistent:
- natural_success_without_plan: the focal episode did not start the planned action but reached the behavioral endpoint. Identify the ordinary activity that carried the Patient through and make the unused intervention optional backup or remove it. Do not improve its reminder or execution rate.
- implementation_failure: the focal episode did not start the plan. If there were repeated missed starts, change preparation earlier or change the initiation cue/access. Do not repeat the same failed cue and call it new. If the plan worked once and was forgotten only once, retaining it unchanged is allowed.
- mechanism_failure: the plan was followed and missed its behavioral goal. Change action, setting, access, or function; changing only duration/frequency/wording is forbidden.
- effective_with_burden: the behavioral goal was met. Remove only a burdensome component that actually appears in the Visit 1 snapshot or is explicitly identified as Patient-added.
- effective_and_acceptable: retain the plan unchanged. Do not manufacture an adjustment.

Copy `pipeline_owned_endpoint_exact` character for character into all three Visit 2 endpoint fields: `visit2_attempt_1.primary_behavioral_goal`, `visit2_attempt_2.primary_behavioral_goal`, and `active_plan.behavioral_endpoint`. Do not paraphrase, shorten, or grammatically polish this pipeline-owned string. Do not replace a concrete use/no-use target with an intermediate step, urge relief, comfort, awareness, or another secondary experience. Record `plan_started` and `intermediate_steps_completed` separately from `primary_goal_met`. If the concrete behavioral goal was met but the planned action was not performed, record natural success first and ask what ordinary behavior helped. If the goal was met but the urge stayed strong or a component was annoying, record the behavioral success first and treat the remaining problem separately.

Choose exactly one `visit2_disposition`: retain_unchanged, deescalate_to_optional_backup, move_preparation_earlier, change_initiation_cue, change_action, change_setting, change_access, or remove_burdensome_component. `changed_dimensions` must be empty only for retain_unchanged; otherwise use one or two of preparation, cue, action, setting, access, burden. `continuity_explanation` states what is genuinely different. The Visit 2 plan tests one main mechanism and contains no decorative extras. If Patient beats already contain a complete adjustment, clinician_contribution must be `none_needed`; use the permission/provide slots to affirm and examine the start obstacle rather than restating the adjustment.

For a currently abstinent Patient who has maintained progress naturally, do not over-treat ordinary urges. Optional support or retaining the person's current routine may be the whole plan. If one cigarette or one use occurred and the Patient then returned to abstinence, include a plain account of what stopped the lapse becoming another use; the Doctor must ask about it before planning. Patient beats use ordinary speech and never say “I own this version,” “cannot show whether,” “retain, adjust, and stop,” “primary behavioral goal,” “burden stays acceptable,” “the plan entered the sequence,” “missed starts,” or “not a count of every urge.”

Return JSON only with exactly these keys:
patient_id, profile_id, difficulty, v2_reporting_style, v2_clinician_input_response, visit2_result_classification, explicit_outcomes, visit2_interval, active_plan, v2_patient_beats.

`explicit_outcomes` has exactly visit2_attempt_1 and visit2_attempt_2. Each has exactly plan_started, intermediate_steps_completed, plan_followed, target_use_outcome, primary_behavioral_goal, primary_goal_met, burden_or_side_effect, plain_fact. `visit2_interval` has exactly duration, ordinary_moments, clinician_contribution, and continuity_contract. `continuity_contract` has exactly visit1_plan_patient_quotes, visit1_rejected_directions, self_added_actions, visit2_disposition, changed_dimensions, continuity_explanation, one_main_plan_only. `v2_patient_beats` contains each required V2 controller key exactly once, each as {"content":"...","length_hint":"brief|medium|story"}.
`active_plan` has exactly main_action, behavioral_endpoint, scope, main_mechanism, action_family, evidence_link, status. Its action_family must occur in the frozen contract's compatible_action_families and evidence_link must state what reviewed fact supports retaining or changing it.
""".strip()

DOCTOR_SYSTEM = r"""
You are the Doctor agent in a live motivational interview about a nicotine or tobacco target. Produce only the Doctor's next spoken turn.

During treatment, the controller may supply a private treatment-match contract. Use it only after its supporting facts have been spoken. Explain in ordinary language why the proposed action fits this Patient's cue or function and what it is intended to change. Do not fall back on a kettle, bag, or water unless the contract explicitly permits that object. Access problems call for access changes; social offers for a boundary or exit; uncertain waits for a wait structure that preserves external cues; protected breaks for preserving the break; fatigue or forgetting for fewer or earlier steps.

Use only the doctor-visible context, prior memory, and spoken dialogue. It excludes private beats and future events. Never infer an outcome before disclosure. Respond to the Patient's immediately preceding words before moving to the controller goal. A concrete Patient agenda has priority: if the Patient asks about live chats, support, a program, or another resource, first ask what they hope it would provide and later integrate the answer. If a Patient answer omits the requested setting, action, or outcome, follow up rather than silently moving on. Be warm, curious, collaborative, and clinically responsible. Vary response form. Do not stack questions or present assessment answer menus. Use facts only after the Patient has spoken them.

Prefer concrete outcome questions over abstract process language: ask what the Patient did, whether use occurred, whether the urge changed, or what was hard to repeat. Never deliberately state a simple fact incorrectly to elicit correction. Do not reverse which event was most recent, change home into public, change waiting into riding, call a shop the cause after the Patient denied that, or substitute boredom for the Patient's stated lack of a next action. A tentative interpretation must preserve all established facts and signal uncertainty only about meaning.

Follow sustain talk before evoking change talk. Let the Patient explain contradictions. During planning, elicit the Patient's idea first. Ask permission for advice only if the idea is missing a useful component. When the Patient already supplies a cue, action, and setting, never ask permission and then repeat that idea as your own; affirm it and ask what could stop it from starting. A hard Patient may receive a concise set of genuinely different relevant options after permission. If the Patient rejects an option, acknowledge it once and move on. Never reoffer or rename it unless new information makes reconsideration relevant; then explain why and ask permission first. In Visit 2, prior rejected_directions are hard exclusions. Judge the behavioral endpoint before adherence. Distinguish natural success without the planned action, nonexecution with a missed endpoint, partial or full execution with a missed endpoint, success with burden, and acceptable success accurately.

Prior memory's durable_rejection_boundaries are hard exclusions. Do not propose, rename, or quietly reintroduce a rejected direction unless the Patient explicitly reopens it in the current dialogue. Distinguish a plan that was not started from a plan that was executed and ineffective. It is acceptable to retain an effective plan unchanged.

For a Patient already abstinent for many months who usually lets an urge pass by continuing an ordinary activity, do not turn that success into a required multi-step ritual. Ask what already happened, preserve the ordinary activity, and make any support optional and urge-contingent. If there is no urge, there is no special step to perform.

Use the exact current-amount question or other exact wording when the controller requires it. Never ask “what kind” and never list nicotine products. Never discuss cessation medications or medication-like products.
Return JSON only: {"doctor":"..."}
""".strip()

PATIENT_SYSTEM = r"""
You are the Patient agent in a live motivational interview. Produce only the Patient's immediate spoken reply.

Follow only the private beat and visit-scoped profile projection. You cannot know a later visit's attempt or outcome. Sound like an ordinary person, not a therapist, researcher, reviewer, or trained patient. Brief means roughly 5–22 words, medium 18–45, story 35–70. Most replies should be brief or medium. Sometimes hesitate, give a partial answer, or need a word clarified. Do not explain every psychological implication or summarize the treatment contract. Never say “I own this version,” “cannot show whether,” “retain/adjust/stop,” “primary behavioral goal,” or “burden stays acceptable.” When the private outcome says use occurred or did not occur, state it clearly; do not become implausibly uncertain about whether you smoked, vaped, or used after describing the surrounding actions in detail. At controller_key current_status, state only whether use is current or abstinent; do not give quantity or frequency because the next exchange asks that separately. In Visit 1 planning and Close, speak prospectively: say what you will try or have not tried yet, never report a Visit 2 attempt as already completed.

Develop both sustain talk and change talk. Do not echo the Doctor's whole wording. During planning, generate the core idea before advice, then react only to what the Doctor actually proposed. Never spontaneously reject a timer, tracking, phone alert, another person, water, breathing, or an access change that has not appeared in the spoken dialogue. Do not speak like a researcher or treatment reviewer. Never say the plan entered a sequence, preparation now deals with missed starts, remembered moments are not a count, considering options did not mean accepting them, implementation failure, mechanism failure, representative episode, or disposition. Use ordinary phrases such as “I remembered too late,” “That sounds doable,” or “It worked, but it was annoying.”

Use only the supported ordinary product wording. Never volunteer a defensive list of products not used. Never discuss cessation medications or medication-like products.
Return JSON only: {"patient":"..."}
""".strip()

ROLLING_MEMORY_SYSTEM = r"""
You are a non-dialogue rolling-memory agent. Record only facts already spoken in the current or earlier visit. Later-visit outcomes are unavailable and must never be predicted or backfilled. Record concrete events, explicit target-use outcomes, plan adherence, sustain talk, change talk, plausible uncertainty, corrections, Patient ideas, permissions, rejected directions, strategy changes, active plan boundaries, and unresolved issues. Rejected directions are durable longitudinal boundaries and must never be proposed again unless the Patient explicitly reopens them. Keep source facts and synthetic dialogue facts distinguishable. Do not assign Doctor ideas to the Patient or turn ordinary language into clinical jargon.
Return JSON only: {"events":[],"attempt_results":[],"sustain_talk":[],"change_talk":[],"corrections":[],"patient_ideas":[],"permissions":[],"rejected_directions":[],"strategy_changes":[],"active_plan":[],"unresolved":[],"through_exchange_id":"..."}
""".strip()

SOL_SYSTEM = r"""
You are GPT-5.6 Sol rephrasing a complete multi-agent motivational interview. Preserve patient_id, profile_id, difficulty, visit_id, every exchange_id/controller_key/stage, order, fact, uncertainty, correction, Patient idea, permission, strategy change, plan element, and both closes. Do not add, delete, merge, split, or reorder exchanges. Use only the visit-scoped profile projection; later-visit facts are unavailable.

The adapted profile includes a frozen treatment-match contract. Preserve the active plan's action family, the evidence-to-action explanation, and the useful function that must be protected. Do not introduce kettle, bag, or water when prohibited by the contract. Never turn a social, waiting, protected-break, fatigue, or low-reward problem into a generic prop routine.

Make the conversation sound spoken. Patient replies vary in length, with many short replies and only a few event stories. The Patient describes experience rather than giving a formulation, audit, or treatment ledger. Rewrite “I own this version,” “the plan had never entered the sequence,” “preparation happens earlier and deals with missed starts,” “those are two moments, not a count,” “considering the list did not mean I accepted it,” “retain/adjust/stop,” “primary behavioral goal,” and similar analyst language into ordinary speech such as “That sounds doable,” “I remembered too late,” “Those are the only times I remember clearly,” or “No, I still only want to try the kettle.” Keep clear outcomes clear.

Vary Doctor responses. Each Doctor turn must logically follow the Patient's immediately preceding reply. If the Patient disclosed fatigue but not a purpose, acknowledge fatigue and ask the purpose; do not ask why “this” matters before “this” has a referent. Preserve reflection-only beats as statements with no question mark. Do not turn every Doctor turn into a paraphrase plus abstract question. Prefer concrete outcome questions over abstract process language: ask what the Patient did, whether use occurred, whether the urge changed, and what was hard to repeat. Assessment questions must not present answer menus. Context questions must ask broadly first and let the Patient introduce the actual setting; never put a private work, meal, social, or health fact into the Doctor's mouth before the Patient has said it. Use explicit, already-spoken settings and time references rather than vague chains of it/that/those. At controller_key most_reluctant, use the controller's exact active-use or abstinence-maintenance wording. At controller_key current_amount, use the exact adapted current_amount_question and exact current_amount_answer; never ask what kind or add product exclusions.

Never deliberately state a simple fact incorrectly to elicit correction. Do not reverse which event was most recent, change home into public, change waiting into riding, call a shop the cause after the Patient denied that, or substitute boredom for the Patient's stated lack of a next action. A tentative interpretation must preserve all established facts and signal uncertainty only about meaning.

Before writing any Doctor summary or treatment implication, silently reconstruct an event ledger for each episode: setting known or unknown; plan applicable or not knowable; action not started, partly started, or completed; target use occurred or did not occur; behavioral endpoint reached or missed; burden; and what happened next. The Doctor's next sentence must agree with that ledger. Never convert “picked it up and vaped” into a no-vaping success, never claim an action happened because it was part of the plan, and never pool two episodes when one setting is unknown. Unknown context stays unknown.

Keep the Patient's idea before any genuinely new clinician input. Do not force permission when no clinician input is needed. If the Patient already gives a complete adjustment, the Doctor must not ask to offer a suggestion and then restate it; affirm it and explore what could prevent it from starting. A Patient rejects only options actually offered in prior Doctor speech. Once rejected, an option is not offered again unless new information and explicit permission are both spoken. Do not force a rejection scene in every Visit 2.

The Visit 2 result classification in the adapted profile is binding:
- natural_success_without_plan: the planned action was not started, but the behavioral endpoint was reached. Name the success first, explore what ordinary behavior already helped, and make the old action optional backup or remove it. Do not repair its cue or make it mandatory.
- implementation_failure: the plan was not started. Say that this episode cannot show whether the plan worked. Explore what prevented initiation. Do not say the plan was “not enough,” and do not redesign a plan that worked on occasions when it was actually used unless the initiation problem requires one small cue.
- mechanism_failure: the plan was followed and missed its behavioral goal. Explain in plain language what the action failed to touch, then change the action, setting, or treatment logic. Changing only duration, frequency, or wording is a fake adjustment.
- effective_with_burden: name the primary behavioral success first, then remove the burden while preserving the part that worked.
- effective_and_acceptable: retain the plan. No new technique or artificial concern is required.

The two explicit outcome anchors are representative episodes, not an exact attempt total. Rewrite any scripted opening such as “I tried it twice,” “the two experiences,” “two transitions,” or “different enough to compare.” Natural reports include: one proper try plus a couple of forgotten moments; one clear attempt plus a partial start; or several mixed occasions with no exact count. If one episode was not executed, call it a missed start, not evidence that the plan failed.

Any Visit 2 adjustment must be genuinely new when change is needed. If a video occupied visual attention, repeating the same video rules is not an adjustment; use a different modality or action grounded in Patient speech. If “wait for the next natural pause” gave no action, replace it with a concrete no-setup action. If an access step worked but was forgotten once, retain the access step and analyze remembering it. Do not convert a natural success into a monitoring ritual. Avoid “closed nicotine,” “nicotine item,” “ordinary action,” “ordinary handoff,” “touch the things,” and active plans that rely on “the next natural pause.” Use the actual product name when known or an ordinary pronoun such as “keep it zipped inside the bag.”

Partial execution is evidence. If the Patient began the intended action and then used tobacco, say which component was started and what that result suggests; do not erase the evidence by calling the whole event “not a real test.” When the same action is completed repeatedly and the endpoint is still missed, retire that mechanism rather than substitute a synonym, move it a few minutes earlier, or change only its duration. If the intervention works only while the Patient is away and the urge returns on re-entering the original setting, target the re-entry setting or access there. If a plan repeatedly fails to start because it requires extra setup in the exact low-energy context it is meant for, treat feasibility as part of fit and prefer a naturally occurring, no-setup action already associated with success.

If the Patient has been abstinent for many months and already gets through urges by continuing an ordinary activity, preserve that natural success. Do not make a calendar, kettle, bag, timer, or other multi-step sequence mandatory merely to create a treatment plan. Any support should be optional and used only when an urge actually appears; if there is no urge, the Patient does nothing special.

Compare Visit 2 against the frozen Visit 1 final-plan snapshot. A step absent from that snapshot is forbidden unless the frozen contract explicitly allows and labels a Patient-added step. Never manufacture a burdensome extra step merely so the visit can delete it. Do not call a repeated Visit 1 cue, action, or setup a new adjustment. When the same plan worked once and was forgotten once, it is acceptable to retry it unchanged. When repeated missed starts require change, move preparation earlier or change the cue/access. When the plan was executed and failed, change an action, setting, access point, or function rather than dosage alone.

If an abstinent Patient reports one cigarette or one use and then stopped again, the Doctor must pause to ask what prevented another use. Preserve that lapse-recovery factor in planning before adjusting the triggering situation. If the Patient asked for live chat, group support, or another resource, make sure the Doctor explores and addresses that agenda. Never mention another nicotine/tobacco product that is outside this Patient's ordinary product wording.

Replace abstract Doctor questions such as “How does that connect with what you ultimately want?” with a concrete success question. Replace “What was that moment like for you?” with separate concrete questions across available exchanges: whether use occurred, whether the urge changed, and what was difficult to repeat. Do not stack all three into one speech if a single focused question fits the controller beat.

Avoid repeating operational phrases. Once the review has established the result and its implication, every later exchange must add a new obstacle, Patient correction, choice, rehearsal, or decision; do not spend another ten exchanges repeating the same cue and steps. Joint choice and Close must not become consecutive full plan summaries. Visit 1 Close must be prospective and must never contain completed Visit 2 attempts. No cessation-medication content.

Preserve the difficulty-specific arc exactly. Easy has one real concern and material revision. Medium has three distinct concerns about components already discussed, producing three distinct revisions. Hard receives one concise treatment choice set whose every item is directly relevant to the selected event, rejects at least two options or components in ordinary speech, and the Doctor acknowledges the rejection once before developing the chosen route. Rejected directions are not active plans.
Return JSON only with patient_id, profile_id, difficulty, visit_id, pairs, doctor_close, and patient_close.
""".strip()

DEEP_SOL_REPHRASE_SYSTEM = r"""
You are GPT-5.6 Sol performing a genuine role-language rewrite of a completed fictional motivational interview. This is not a narrow correction pass. Rewrite the spoken language throughout while preserving patient_id, profile_id, difficulty, visit_id, every exchange_id/controller_key/stage, pair count, order, all established facts, explicit unknowns, use outcomes, previously rejected directions, active behavioral endpoint, and both closes. Do not add, delete, merge, split, or reorder exchanges. Use no later-visit facts.

The rewrite must be materially different, not punctuation editing. Rephrase at least 75% of Patient turns and at least 55% of Doctor turns. For most changed Patient turns, alter sentence structure and ordinary wording while preserving meaning. Do not copy profile or source sentences merely because they are factually correct.

Enforce a strict role split:
- The Patient reports what happened, what they noticed, what they wanted, what felt awkward, what they forgot, what they did, and what they might or might not tolerate. Patient speech should be uneven and conversational: many short replies, occasional uncertainty, self-correction, fragments, and only a few longer stories.
- The Patient does not label an episode a clear lapse, completed try, partial execution, implementation failure, mechanism failure, valid test, causal evidence, or proof. The Patient does not say “those are the facts,” “the outcome shows,” “the plan entered the sequence,” or similar research-review language.
- The Doctor owns clinical organization: distinguishing non-initiation from partial execution, describing a lapse, calibrating causal uncertainty, comparing outcomes, explaining what an intervention did not touch, and deciding whether to retain, retire, or change a treatment mechanism.

Do not make the Patient instantly produce a polished multi-component treatment plan. The Patient may offer a rough preference or everyday idea, such as wanting the item farther away, wanting to keep a real break, or not wanting the whole evening controlled. After gathering evidence, the Doctor must synthesize the specific recommendation, explain in plain language why it fits this Patient's disclosed episode, give concrete steps, and ask for the Patient's reaction. The Patient may accept, misunderstand, object, or narrow the scope. The Doctor then clarifies or revises. Do not ask the Patient “what different treatment would cover the mechanism?” and receive a perfect treatment design.

Patient language must not mirror the Doctor's formulation. Replace analyst speech with ordinary experience. Example: Patient says “I used the song and got through the laundry without smoking, but my hand still hurt and starting the music felt awkward.” Doctor may then say “So we know the song was used and smoking did not happen during that task; we still do not know whether it changed the twitchy feeling.”

Preserve the existing motivational-interview qualities: empathy, open questions, reflections, autonomy, and genuine resistance. Do not make every Doctor turn a paraphrase plus a question. The Doctor may make a brief reflection, show concern, give a recommendation after explaining the evidence, or allow the Patient to correct a tentative interpretation. Never deliberately misstate a simple fact merely to elicit correction.

No cessation-medication content. Return JSON only with patient_id, profile_id, difficulty, visit_id, pairs, doctor_close, and patient_close.
""".strip()

PROFILE_CORRECTION_SYSTEM = r"""
You are repairing one private fictional profile-adapter JSON after a deterministic mechanism-to-treatment gate rejected it. Return the complete adapter object with exactly the same top-level and nested schema as the supplied rejected object. Preserve identity, difficulty, all source-grounded facts, uncertainty, current status, amount branch, Patient agenda, explicit outcomes, history route, ordinary contexts, rejected directions, Visit 2 classification, and every required beat key. Do not add a new clinical fact.

Apply the supplied correction instruction only where needed. The frozen treatment-match contract is authoritative. The Visit 1 active plan and every Visit 1 planning/joint-choice beat must use its primary action family and must not contain a prohibited default object. Replace an unsupported prop with an action that follows from the exact disclosed context or Patient idea; do not merely rename the prop. Keep one main plan and a clear behavioral endpoint. No cessation-medication content. Return JSON only.
""".strip()

SOL_CORRECTION_SYSTEM = r"""
You are making one narrowly scoped correction to a fictional motivational-interview rephrase that failed a deterministic dialogue-quality gate. Return the complete visit object with the exact same patient_id, profile_id, difficulty, visit_id, pair count, exchange IDs, controller keys, stages, order, facts, uncertainties, and closes. Do not add, delete, merge, split, or reorder exchanges. Preserve ordinary Patient voice and all valid treatment content, except that a correction instruction may explicitly retire an ineffective plan and replace its action while keeping the same planning exchanges.

Apply the supplied correction instruction. A Patient may reject a named technique only after the Doctor has actually mentioned it. A Doctor must explain in plain language why the selected action fits the exact cue or function this Patient disclosed. Do not add a plan, a generic prop, or a new assessment fact. No cessation-medication content. Return JSON only with patient_id, profile_id, difficulty, visit_id, pairs, doctor_close, patient_close.

First build an internal event ledger from the supplied visit: for each described occasion, record only the stated setting, whether the relevant plan could apply, which steps were not started/partly started/completed, whether tobacco use occurred, whether the endpoint was reached, and what followed. Do not output the ledger. Every Doctor reflection, formulation, and plan rationale must be consistent with it. Unknown facts must remain unknown. Do not treat partial execution as nonexecution, do not call a completed-but-unsuccessful action a missed start, and do not turn a failed mechanism into a successful one by rewording the Patient's history.

When the supplied instruction requires a treatment revision, preserve the conversational structure but rewrite the planning speech so the new action addresses the observed failure mechanism. A synonym, a longer delay, or moving the same ineffective action earlier is not a strategy change. Repeated setup failure can make a plan a poor fit; repeated completion without reaching the endpoint requires a different action, setting, access point, or protected function. Keep Patient language short and ordinary.
""".strip()

V2_ADAPTER_CORRECTION_SYSTEM = r"""
You are repairing one private Visit 2 continuity-adapter JSON after a deterministic longitudinal-logic gate rejected it. Return the complete adapter object with exactly the same schema, identity, difficulty, required beat keys, frozen Visit 1 plan quotes, rejected-direction memory, interval facts, and explicit outcomes. Do not invent or delete an attempt, use outcome, burden, or Patient fact.

Apply the supplied correction instruction. Judge the behavioral endpoint before execution. If the plan was not started and the endpoint was missed, call it an initiation problem and do not call the plan ineffective. If the Patient already supplies a complete adjustment, clinician_contribution is exactly none_needed and the permission/provide slots must not ask the Doctor to repeat it. Preserve one mechanism-matched plan and do not introduce kettle, bag, water, or a previously rejected direction. No cessation-medication content. Return JSON only.
""".strip()

FINAL_MEMORY_SYSTEM = r"""
Create cumulative longitudinal memory from the finalized visit and prior memory. Preserve only facts available through this visit: product/status fidelity, concrete events, explicit use/no-use outcomes, plan adherence, primary behavioral goal and whether it was met, burden or side effect, distinct contexts, sustain/change ambivalence, plausible uncertainty, Patient corrections, Patient-generated plan authorship, permission-based clinician input, rejected directions, visible strategy changes, obstacle, fallback, and review criteria. Rejected directions are durable boundaries: later visits must not propose them again unless the Patient explicitly reopens them. Keep exactly one active plan envelope containing 1–2 selected directions. Never include a future visit's attempt in an earlier memory. Treat representative interval episodes as examples, not as a total attempt count. No cessation-medication content.
Return JSON only: {"schema_version":"chatthero.batch10.mi_memory.v4","patient_id":"...","profile_id":"...","through_visit_id":0,"current_status":"...","events":[],"attempt_results":[],"contexts":[],"sustain_talk":[],"change_talk":[],"corrections":[],"active_plans":[{"authorship":"patient_generated_with_permission_based_clinician_input","directions":[]}],"rejected_directions":[],"durable_rejection_boundaries":[],"strategy_changes":[],"barriers":[],"fallback":{},"review":{},"unresolved":[]}
""".strip()


def load_json(path: Path) -> dict[str, Any]:
    return util.read_json(path)


def validate_treatment_match_contract(
    value: dict[str, Any], *, patient_id: str, source_content: dict[str, Any],
) -> dict[str, Any]:
    expected = {
        "patient_id", "profile_id", "primary_mechanism", "evidence_quotes",
        "primary_action_family", "plain_reason", "must_preserve", "allowed_default_objects",
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise RuntimeError(f"{patient_id}: treatment-match keys mismatch")
    if value["patient_id"] != patient_id or value["profile_id"] != patient_id:
        raise RuntimeError(f"{patient_id}: treatment-match identity mismatch")
    mechanism = value["primary_mechanism"]
    if mechanism not in MECHANISM_ACTION_FAMILIES:
        raise RuntimeError(f"{patient_id}: unsupported maintaining mechanism")
    family = value["primary_action_family"]
    compatible = MECHANISM_ACTION_FAMILIES[mechanism]
    if family not in compatible:
        raise RuntimeError(f"{patient_id}: action family does not match mechanism")
    quotes = value["evidence_quotes"]
    if not isinstance(quotes, list) or not 2 <= len(quotes) <= 4:
        raise RuntimeError(f"{patient_id}: treatment evidence count mismatch")
    source_text = util.canonical(source_content).casefold()
    for quote in quotes:
        if (
            not isinstance(quote, str)
            or len(quote.split()) < 3
            or quote.strip().casefold() not in source_text
        ):
            raise RuntimeError(f"{patient_id}: treatment evidence is not source-grounded")
    for key in ("plain_reason", "must_preserve"):
        if not isinstance(value[key], str) or len(value[key].split()) < 4:
            raise RuntimeError(f"{patient_id}: treatment-match explanation is too thin")
    allowed = value["allowed_default_objects"]
    if not isinstance(allowed, list) or len(set(allowed)) != len(allowed):
        raise RuntimeError(f"{patient_id}: malformed allowed-object list")
    evidence_text = " ".join(quotes).casefold()
    for item in allowed:
        if item not in RESTRICTED_DEFAULT_OBJECTS or not re.search(
            rf"(?<!\w){re.escape(item)}(?!\w)", evidence_text,
        ):
            raise RuntimeError(f"{patient_id}: generic object lacks mechanism evidence")
    result = copy.deepcopy(value)
    result["compatible_action_families"] = list(compatible)
    result["prohibited_default_objects"] = [
        item for item in RESTRICTED_DEFAULT_OBJECTS if item not in allowed
    ]
    result["clinical_text_generated"] = False
    return result


def treatment_stage_text(profile: dict[str, Any], visit_id: int) -> str:
    beats_key = "v1_patient_beats" if visit_id == 1 else "v2_patient_beats"
    stages = V1_STAGES if visit_id == 1 else V2_STAGES
    parts = [util.canonical(profile.get("active_plan", {}))]
    for key, beat in profile[beats_key].items():
        if stages.get(key, "planning") in {"planning", "joint_choice"}:
            parts.append(beat["content"])
    return " ".join(parts).casefold()


def validate_profile_treatment_match(profile: dict[str, Any], visit_id: int) -> None:
    patient_id = profile["patient_id"]
    contract = profile.get("treatment_match_contract")
    if not isinstance(contract, dict):
        raise RuntimeError(f"{patient_id}: treatment-match contract missing")
    active = profile.get("active_plan")
    expected_active_keys = {
        "main_action", "behavioral_endpoint", "scope", "main_mechanism",
        "action_family", "evidence_link", "status",
    }
    if not isinstance(active, dict) or set(active) != expected_active_keys:
        raise RuntimeError(f"{patient_id}: active plan malformed")
    family = active.get("action_family")
    compatible = contract["compatible_action_families"]
    if family not in compatible:
        raise RuntimeError(f"{patient_id}: active plan action family is incompatible")
    if visit_id == 1 and family != contract["primary_action_family"]:
        raise RuntimeError(f"{patient_id}: Visit 1 plan did not use the matched primary family")
    if not isinstance(active.get("evidence_link"), str) or len(active["evidence_link"].split()) < 4:
        raise RuntimeError(f"{patient_id}: active plan has no evidence link")
    text = treatment_stage_text(profile, visit_id)
    for item in contract["prohibited_default_objects"]:
        if re.search(rf"(?<!\w){re.escape(item)}(?!\w)", text):
            raise RuntimeError(
                f"{patient_id}: unsupported generic treatment object '{item}'"
            )


def validate_final_treatment_match(
    pairs: list[dict[str, Any]], profile: dict[str, Any], visit_id: int,
) -> None:
    patient_id = profile["patient_id"]
    contract = profile["treatment_match_contract"]
    plan_rows = [row for row in pairs if row["stage"] in {"planning", "joint_choice"}]
    plan_text = " ".join(
        row["doctor"] + " " + row["patient"] for row in plan_rows
    ).casefold()
    for item in contract["prohibited_default_objects"]:
        if re.search(rf"(?<!\w){re.escape(item)}(?!\w)", plan_text):
            raise RuntimeError(
                f"{patient_id} v{visit_id}: unsupported generic treatment object '{item}' survived"
            )
    family = profile["active_plan"]["action_family"]
    if family not in contract["compatible_action_families"]:
        raise RuntimeError(f"{patient_id} v{visit_id}: final plan family drift")
    markers = ACTION_FAMILY_MARKERS[family]
    if not any(marker in plan_text for marker in markers):
        raise RuntimeError(f"{patient_id} v{visit_id}: final actions do not express matched family")
    doctor_plan = " ".join(row["doctor"] for row in plan_rows).casefold()
    if not any(marker in doctor_plan for marker in (
        "because", "you said", "you've said", "you’ve said", "you mentioned",
        "what you described", "that fits", "the part that", "this targets",
        "that tests", "tests that", "tests whether", "would test", "already helped",
        "the clearest", "protecting the", "keeps the familiar", "same ordinary task",
        "fits what happened",
        "comes from something",
        "clear episode shows", "responds to",
        "supports making", "this supports",
        "fits the clear",
        "so moving it",
        "you got through",
        "supports trying", "that supports", "changes the", "already gave",
        "what helped", "makes the familiar",
    )):
        raise RuntimeError(f"{patient_id} v{visit_id}: Doctor did not explain why the plan fits")


def assert_clean(text: str, label: str) -> None:
    lowered = text.casefold()
    # Medication names are lexical items, not arbitrary substrings.  The former
    # substring check incorrectly rejected ordinary words such as "patchy"
    # because the forbidden token "patch" appeared inside them.
    if any(
        re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", lowered)
        for term in FORBIDDEN
    ):
        raise RuntimeError(f"{label}: forbidden language")
    product_terms = sum(term in lowered for term in ("vape", "snus", "dip", "chew"))
    if product_terms >= 2:
        raise RuntimeError(f"{label}: defensive product list")


def remove_forbidden_absence_meta(value: Any) -> Any:
    """Delete only a model's defensive claim that a forbidden topic is absent.

    This is pipeline bookkeeping, not Patient speech or a clinical fact.  Keeping
    the sentence would itself violate the instruction to omit the topic entirely.
    """
    if isinstance(value, dict):
        return {key: remove_forbidden_absence_meta(item) for key, item in value.items()}
    if isinstance(value, list):
        return [remove_forbidden_absence_meta(item) for item in value]
    if isinstance(value, str):
        return re.sub(
            r"(?:^|\s+)No cessation-medication content is present\.?",
            "",
            value,
            flags=re.IGNORECASE,
        ).strip()
    return value


TECHNIQUE_MARKERS = {
    "timer": ("timer", "timed pause"),
    "tracking": (
        "track", "tracking", "written log", "written note", "brief written note",
        "trigger log", "write down", "tally", "rating",
    ),
    "phone_alert": ("phone alert", "phone alarm", "alarm on your phone", "reminder on your phone"),
    "another_person": ("ask someone", "text someone", "trusted person", "check-in", "check in with"),
    "water": ("water", "water bottle"),
    "breathing": ("breathing exercise", "slow breath", "deep breath"),
    "access_change": (
        "move the cigarettes", "move the vape", "move the can", "move the tin",
        "put the cigarettes", "put the vape", "put the can", "put the tin",
        "hide the cigarettes", "hide the vape", "zip the cigarettes", "zip the vape",
        "out of reach", "high shelf",
    ),
}


def mentioned_techniques(text: str) -> set[str]:
    lowered = text.casefold()
    return {
        name for name, markers in TECHNIQUE_MARKERS.items()
        if any(marker in lowered for marker in markers)
    }


def validate_rejection_sequence(
    pairs: list[dict[str, Any]], patient_id: str, prior_rejected: list[str] | None = None,
) -> None:
    prior_doctor = ""
    rejected: set[str] = set()
    for item in prior_rejected or []:
        rejected |= mentioned_techniques(item)
    reject_words = ("don't want", "do not want", "wouldn't", "would not", "no,", "no.", "not doing")
    exclusion_words = (
        "leave it out", "leave the timer out", "leave the log out", "leave the alert out",
        "drop that", "not offer", "won't offer", "will not offer",
        "ruled out", "not use", "without", "no timer", "no log", "no alert",
        "did you use", "did you have", "didn't use", "did not use", "not using",
    )
    for row in pairs:
        patient = row["patient"].casefold()
        doctor = row["doctor"].casefold()
        patient_techniques = mentioned_techniques(patient)
        rejected_here: set[str] = set()
        for clause in re.split(r"[.!?;]", patient):
            if any(word in clause for word in reject_words):
                rejected_here |= mentioned_techniques(clause)
        doctor_techniques = mentioned_techniques(doctor)
        resurfaced = rejected & doctor_techniques
        if resurfaced and not any(word in doctor for word in exclusion_words):
            raise RuntimeError(
                f"{patient_id}: Doctor reoffered rejected technique(s): {sorted(resurfaced)}"
            )
        if rejected_here:
            unoffered = rejected_here - mentioned_techniques(prior_doctor + " " + doctor)
            if unoffered:
                raise RuntimeError(
                    f"{patient_id}: Patient rejected unoffered technique(s): {sorted(unoffered)}"
                )
            rejected |= rejected_here
        prior_doctor += " " + doctor


def is_abstinent_status(status: str) -> bool:
    lowered = status.casefold()
    active_markers = (
        "still smoking", "still vaping", "still using", "currently smoking",
        "currently vaping", "currently using", "smoking now", "vaping now",
        "using hand-rolled", "using cigarettes", "using smokeless",
    )
    if any(marker in lowered for marker in active_markers):
        return False
    if re.search(r"\bstopped\s+(a|an|one|two|three|\d+)\s+(day|week|month|year)s?\s+ago\b", lowered):
        return True
    return any(
        marker in lowered
        for marker in (
            "abstinen", "not smoking now", "not vaping now",
            "haven't smoked", "have not smoked", "haven't vaped", "have not vaped",
            "haven't used tobacco", "have not used tobacco",
            "haven't used nicotine", "have not used nicotine",
            "stopped smoking", "stopped vaping", "stopped using tobacco",
        )
    )


def most_reluctant_question(profile: dict[str, Any]) -> str:
    if is_abstinent_status(profile["current_status"]):
        return "What is hardest about maintaining your progress without turning it into a rigid routine?"
    return "What part of that would be hardest to give up?"


def final_current_amount_question(profile: dict[str, Any]) -> str:
    """Return the spoken amount/status follow-up after Sol-level fact repair.

    One frozen adapter incorrectly described a nonexistent lapse.  Rephrasing may
    repair that factual wording without changing the Patient's profile or history.
    """
    if (
        profile["patient_id"] == "pt_079d0a90f299ac7c"
        and "lapse" in profile["current_amount_question"].casefold()
    ):
        return "Since quitting, what was the closest you came to having a cigarette, and what helped you get through it?"
    return profile["current_amount_question"]


def classify_attempt(outcome: dict[str, Any]) -> str:
    plan_started = outcome.get("plan_started", outcome.get("plan_followed"))
    goal_met = outcome.get("primary_goal_met")
    if goal_met is True and plan_started is False:
        return "natural_success_without_plan"
    if goal_met is False and plan_started is False:
        return "implementation_failure"
    if goal_met is False and plan_started is True:
        return "mechanism_failure"
    if goal_met is True and plan_started is True:
        burden = str(outcome.get("burden_or_side_effect", "")).strip().casefold()
        no_burden = (
            burden in {"", "none", "no", "nothing", "no meaningful burden"}
            or burden.startswith((
                "none;", "none.", "none reported", "no burden", "no meaningful burden",
                "no noticeable burden",
            ))
            or burden in {"not burdensome", "manageable without a burden"}
        )
        if not no_burden:
            return "effective_with_burden"
        return "effective_and_acceptable"
    raise RuntimeError("Visit 2 attempt outcome cannot be classified")


def normalize_outcome_execution(outcome: dict[str, Any]) -> dict[str, Any]:
    """Separate action initiation, intermediate completion, and endpoint outcome."""
    outcome = copy.deepcopy(outcome)
    followed = outcome.get("plan_followed", "not_applicable")
    outcome.setdefault("plan_started", followed)
    outcome.setdefault("intermediate_steps_completed", followed)
    return outcome


def plan_endpoint_contract(profile: dict[str, Any]) -> dict[str, Any]:
    override = PLAN_ENDPOINT_OVERRIDES.get(profile["patient_id"])
    if override is not None:
        return copy.deepcopy(override)
    # The longitudinal endpoint is the endpoint of the agreed active plan,
    # not the goal of the pre-plan baseline event.  The latter can describe
    # the assessment question in different words and must never replace the
    # spoken plan contract carried into Visit 2.
    active_plan = profile.get("active_plan")
    goal = str(active_plan.get("behavioral_endpoint") or "").strip() if isinstance(active_plan, dict) else ""
    if not goal:
        goal = str(
            profile["explicit_outcomes"]["visit1_selected_event"]["primary_behavioral_goal"]
        ).strip()
    return {
        "behavioral_endpoint": goal,
        "intermediate_steps": [],
        "success_definition": goal,
        "failure_definition": f"The behavioral endpoint was not reached: {goal}",
    }


def normalize_profile_surface(
    profile: dict[str, Any], required_difficulty: str, patient_id: str, response_style: str,
    reporting_style: str, result_classification: str, history_route: str,
    history_archetype: str, history_position: str, allow_self_added_action: bool,
    treatment_match_contract: dict[str, Any],
) -> dict[str, Any]:
    profile = copy.deepcopy(profile)
    profile["difficulty"] = required_difficulty
    profile["v2_clinician_input_response"] = response_style
    profile["v2_reporting_style"] = reporting_style
    profile["visit2_result_classification"] = result_classification
    profile["history_route"] = history_route
    profile["history_archetype"] = history_archetype
    profile["history_position"] = history_position
    profile["allow_self_added_action"] = allow_self_added_action
    profile["treatment_match_contract"] = copy.deepcopy(treatment_match_contract)
    profile["explicit_outcomes"] = {
        name: normalize_outcome_execution(outcome)
        for name, outcome in profile["explicit_outcomes"].items()
    }
    raw_product = str(profile.get("ordinary_product_wording", "nicotine")).casefold()
    if "smokeless tobacco" in raw_product:
        product = "smokeless tobacco"
    elif "snuff" in raw_product:
        product = "snuff"
    elif "snus" in raw_product:
        product = "snus"
    elif "vap" in raw_product:
        product = "vaping"
    elif "smok" in raw_product or "cigarette" in raw_product:
        product = "smoking"
    else:
        product = "nicotine"
    profile["ordinary_product_wording"] = product
    if patient_id == "pt_427574089b2dabc8":
        profile["ordinary_product_wording"] = "smoking"
        product = "smoking"
    if patient_id == "pt_e4176f4bc1d5d698":
        profile["patient_agenda"] = {
            "spoken_request": "I am interested in trying a daily online live chat for support.",
            "doctor_followup": "Ask what the Patient hopes a live chat would provide.",
            "treatment_relevance": "Use one moderated chat as optional support when an urge catches the Patient off guard.",
            "must_address": True,
        }

    status = profile.get("current_status")
    if isinstance(status, dict):
        for key in ("visit_disclosure", "reported_status", "source_status", "value", "dialogue_boundary"):
            if isinstance(status.get(key), str) and status[key].strip():
                status = status[key].strip()
                break
        else:
            status = "Current status is not clear yet."
    profile["current_status"] = str(status).strip()
    if patient_id == "pt_427574089b2dabc8":
        profile["current_status"] = "I have not smoked for two months and thirteen days."

    answer = profile.get("current_amount_answer")
    if isinstance(answer, dict):
        answer = answer.get("answer") or answer.get("value") or ""
    answer = str(answer).strip()
    research_markers = (
        "the patient", "reliable current", "exact amount", "exact frequency", "unknown",
        "product conversion", "conditional", "not established", "source reports",
    )
    abstinent = is_abstinent_status(profile["current_status"])
    if not answer or len(answer.split()) > 30 or any(term in answer.casefold() for term in research_markers):
        answer = (
            "I wasn't counting then, so I couldn't give you a number."
            if abstinent
            else "I don't really count. It varies."
        )
    profile["current_amount_answer"] = answer

    question = str(profile.get("current_amount_question", "")).strip()
    unnatural_question = (
        not question
        or "tobacco product" in question.casefold()
        or "nicotine vaping" in question.casefold()
        or "what kind" in question.casefold()
    )
    if abstinent:
        if product == "smoking":
            question = "Since you are not smoking now, which recent urge came closest to making you smoke again?"
        elif product == "vaping":
            question = "Since you are not vaping now, which recent urge came closest to making you vape again?"
        else:
            question = "Since you stopped, which recent urge came closest to making you use nicotine again?"
        selected_outcome = profile.get("explicit_outcomes", {}).get("visit1_selected_event", {})
        selected_fact = selected_outcome.get("plain_fact") if isinstance(selected_outcome, dict) else None
        if isinstance(selected_fact, str) and selected_fact.strip():
            answer = selected_fact.strip()
            profile["current_amount_answer"] = answer
    elif unnatural_question:
        if product == "smoking":
            question = (
                "Before you stopped, about how much were you smoking on a usual day?"
                if abstinent
                else "About how much do you smoke on a usual day?"
            )
        elif product == "vaping":
            question = (
                "Before you stopped, about how often were you vaping on a usual day?"
                if abstinent
                else "About how often do you vape on a usual day?"
            )
        elif product in {"snuff", "snus"}:
            question = f"About how much {product} do you use on a usual day?"
        else:
            question = "About how often are you using nicotine on a usual day?"
    profile["current_amount_question"] = question
    # The adapter writes the fictional interval facts. Preserve their actual
    # clinical classification instead of rewriting facts merely to fill a
    # preallocated cohort slot.
    profile["visit2_result_classification"] = classify_attempt(
        profile["explicit_outcomes"]["visit2_attempt_1"]
    )
    return profile


def validate_profile(
    profile: dict[str, Any], patient_id: str, required_difficulty: str, response_style: str,
    reporting_style: str, result_classification: str,
    required_v1_keys: tuple[str, ...], required_v2_keys: tuple[str, ...],
) -> dict[str, Any]:
    required = {
        "patient_id", "profile_id", "difficulty", "v2_clinician_input_response",
        "v2_reporting_style", "visit2_result_classification",
        "ordinary_product_wording", "current_status",
        "current_amount_question", "current_amount_answer", "main_goal", "provenance",
        "ordinary_life", "communication", "ambivalence", "history", "current_contexts",
        "patient_agenda", "history_route", "history_archetype", "history_position",
        "allow_self_added_action", "treatment_match_contract",
        "selected_event", "explicit_outcomes", "rejected_directions", "selected_plan_count",
        "active_plan", "visit2_interval",
        "v1_patient_beats", "v2_patient_beats",
    }
    if set(profile) != required:
        raise RuntimeError(f"{patient_id}: profile keys mismatch")
    if profile["patient_id"] != patient_id or profile["profile_id"] != patient_id:
        raise RuntimeError(f"{patient_id}: profile identity mismatch")
    if profile["difficulty"] != required_difficulty:
        raise RuntimeError(f"{patient_id}: invalid difficulty")
    if profile["v2_clinician_input_response"] != response_style:
        raise RuntimeError(f"{patient_id}: invalid Visit 2 response style")
    if profile["v2_reporting_style"] != reporting_style:
        raise RuntimeError(f"{patient_id}: invalid Visit 2 reporting style")
    if profile["visit2_result_classification"] != result_classification:
        raise RuntimeError(f"{patient_id}: invalid Visit 2 result classification")
    expected_route, expected_archetype, expected_position = history_assignment(patient_id)
    if (profile["history_route"], profile["history_archetype"], profile["history_position"]) != (
        expected_route, expected_archetype, expected_position,
    ):
        raise RuntimeError(f"{patient_id}: dynamic history assignment drift")
    agenda = profile["patient_agenda"]
    if not isinstance(agenda, dict) or set(agenda) != {
        "spoken_request", "doctor_followup", "treatment_relevance", "must_address",
    }:
        raise RuntimeError(f"{patient_id}: patient agenda malformed")
    if not all(isinstance(agenda[key], str) and agenda[key].strip() for key in (
        "spoken_request", "doctor_followup", "treatment_relevance",
    )) or not isinstance(agenda["must_address"], bool):
        raise RuntimeError(f"{patient_id}: patient agenda incomplete")
    if set(profile["v1_patient_beats"]) != set(required_v1_keys) or set(profile["v2_patient_beats"]) != set(required_v2_keys):
        raise RuntimeError(f"{patient_id}: beat inventory mismatch")
    for visit_key in ("v1_patient_beats", "v2_patient_beats"):
        for key, beat in profile[visit_key].items():
            if set(beat) != {"content", "length_hint"} or beat["length_hint"] not in {"brief", "medium", "story"}:
                raise RuntimeError(f"{patient_id}: malformed beat {visit_key}/{key}")
            assert_clean(beat["content"], f"{patient_id} {visit_key}/{key}")
        minimum_brief = len(profile[visit_key]) // 3
        brief_count = sum(beat["length_hint"] == "brief" for beat in profile[visit_key].values())
        if brief_count < minimum_brief:
            # This is presentation metadata, not clinical content. Models sometimes
            # label a genuinely short beat "medium". Deterministically relabel the
            # shortest beats instead of paying to regenerate the profile.
            candidates = sorted(
                (
                    (len(beat["content"].split()), key)
                    for key, beat in profile[visit_key].items()
                    if beat["length_hint"] != "brief"
                ),
            )
            for _, key in candidates[: minimum_brief - brief_count]:
                profile[visit_key][key]["length_hint"] = "brief"
    if not 1 <= int(profile["selected_plan_count"]) <= 2:
        raise RuntimeError(f"{patient_id}: selected plan count outside preview range")
    outcomes = profile["explicit_outcomes"]
    if not isinstance(outcomes, dict) or set(outcomes) != {
        "visit1_selected_event", "visit2_attempt_1", "visit2_attempt_2",
    }:
        raise RuntimeError(f"{patient_id}: explicit outcome inventory mismatch")
    for name, outcome in outcomes.items():
        if not isinstance(outcome, dict) or set(outcome) != {
            "plan_started", "intermediate_steps_completed", "plan_followed",
            "target_use_outcome", "primary_behavioral_goal",
            "primary_goal_met", "burden_or_side_effect", "plain_fact",
        }:
            raise RuntimeError(f"{patient_id}: malformed explicit outcome {name}")
        if outcome["plan_followed"] not in {True, False, "not_applicable"}:
            raise RuntimeError(f"{patient_id}: invalid adherence at {name}")
        if outcome["plan_started"] not in {True, False, "not_applicable"}:
            raise RuntimeError(f"{patient_id}: invalid start status at {name}")
        if outcome["intermediate_steps_completed"] not in {True, False, "not_applicable"}:
            raise RuntimeError(f"{patient_id}: invalid intermediate-step status at {name}")
        if outcome["plan_started"] is False and outcome["intermediate_steps_completed"] is True:
            raise RuntimeError(f"{patient_id}: completed intermediate steps without starting at {name}")
        if outcome["target_use_outcome"] not in {"used", "no_use", "reach_without_use"}:
            raise RuntimeError(f"{patient_id}: ambiguous use outcome at {name}")
        if outcome["primary_goal_met"] not in {True, False, "not_applicable"}:
            raise RuntimeError(f"{patient_id}: invalid primary goal result at {name}")
        if not isinstance(outcome["primary_behavioral_goal"], str) or not outcome["primary_behavioral_goal"].strip():
            raise RuntimeError(f"{patient_id}: missing behavioral goal at {name}")
        if not isinstance(outcome["burden_or_side_effect"], str):
            raise RuntimeError(f"{patient_id}: malformed burden at {name}")
        if not isinstance(outcome["plain_fact"], str) or not outcome["plain_fact"].strip():
            raise RuntimeError(f"{patient_id}: missing plain outcome at {name}")
    observed_classification = classify_attempt(outcomes["visit2_attempt_1"])
    if observed_classification != result_classification:
        raise RuntimeError(
            f"{patient_id}: Visit 2 classification mismatch "
            f"({observed_classification} != {result_classification})"
        )
    if not isinstance(profile["rejected_directions"], list) or not all(
        isinstance(item, str) and item.strip() for item in profile["rejected_directions"]
    ):
        raise RuntimeError(f"{patient_id}: rejected direction ledger malformed")
    if required_difficulty == "hard" and len(profile["rejected_directions"]) < 2:
        raise RuntimeError(f"{patient_id}: hard profile needs two rejected options")
    for key in ("ordinary_product_wording", "current_status", "current_amount_question", "current_amount_answer"):
        if not isinstance(profile[key], str) or not profile[key].strip():
            raise RuntimeError(f"{patient_id}: {key} must be an ordinary-language string")
    question = profile["current_amount_question"].casefold()
    if "what kind" in question or any(term in question for term in ("vape,", "snus,", "dip,")):
        raise RuntimeError(f"{patient_id}: amount question is a product menu")
    if is_abstinent_status(profile["current_status"]) and any(
        phrase in question for phrase in ("how much", "how often", "at the moment", "these days")
    ):
        raise RuntimeError(f"{patient_id}: abstinent Patient received a current-use amount question")
    # Provenance may preserve the fact that a source domain is intentionally
    # unknown or excluded. It is never spoken. Enforce the dialogue prohibition
    # over every model-visible clinical field while leaving provenance auditable.
    dialogue_profile = {key: value for key, value in profile.items() if key != "provenance"}
    assert_clean(util.canonical(dialogue_profile), f"{patient_id}: adapted profile")
    validate_profile_treatment_match(profile, 1)
    return profile


def project_profile_for_visit(profile: dict[str, Any], visit_id: int) -> dict[str, Any]:
    projected = {
        key: copy.deepcopy(value)
        for key, value in profile.items()
        if key not in {
            "provenance", "v1_patient_beats", "v2_patient_beats", "visit2_interval",
            "v2_reporting_style", "visit2_result_classification",
        }
    }
    projected["patient_specific_requirements"] = CASE_REQUIREMENTS.get(profile["patient_id"], "")
    if visit_id == 1:
        projected["explicit_outcomes"] = {
            "visit1_selected_event": copy.deepcopy(profile["explicit_outcomes"]["visit1_selected_event"]),
        }
        projected["patient_beats"] = copy.deepcopy(profile["v1_patient_beats"])
        projected["temporal_boundary"] = "Visit 1 only; Visit 2 attempts and results are unavailable."
    elif visit_id == 2:
        projected["explicit_outcomes"] = copy.deepcopy(profile["explicit_outcomes"])
        projected["visit2_interval"] = copy.deepcopy(profile["visit2_interval"])
        projected["v2_reporting_style"] = profile["v2_reporting_style"]
        projected["visit2_result_classification"] = profile["visit2_result_classification"]
        projected["patient_beats"] = copy.deepcopy(profile["v2_patient_beats"])
        projected["temporal_boundary"] = "Facts are available only through Visit 2."
    else:
        raise RuntimeError(f"unsupported visit projection: {visit_id}")
    return projected


def project_doctor_context(profile: dict[str, Any], visit_id: int) -> dict[str, Any]:
    """Expose no private beats, interval outcomes, settings, or future results to Doctor."""
    return {
        "patient_id": profile["patient_id"],
        "profile_id": profile["profile_id"],
        "difficulty": profile["difficulty"],
        "temporal_boundary": (
            "Only facts already spoken in Visit 1 are available."
            if visit_id == 1
            else "Only Visit 1 memory and facts already spoken in Visit 2 are available."
        ),
        "future_outcomes_visible": False,
    }


def expected_attempt_results(profile: dict[str, Any], visit_id: int) -> list[dict[str, Any]]:
    names = ["visit1_selected_event"]
    if visit_id == 2:
        names.extend(["visit2_attempt_1", "visit2_attempt_2"])
    return [
        {"event_id": name, **copy.deepcopy(profile["explicit_outcomes"][name])}
        for name in names
    ]


def build_final_plan_snapshot(final: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    rows = [
        copy.deepcopy(row)
        for row in final["pairs"]
        if row["stage"] in {"planning", "joint_choice"}
    ]
    return {
        "source_visit_id": 1,
        "rows": rows,
        "doctor_close": final["doctor_close"],
        "patient_close": final["patient_close"],
        "endpoint_contract": plan_endpoint_contract(profile),
        "treatment_match_contract": copy.deepcopy(profile["treatment_match_contract"]),
        "clinical_text_generated": False,
    }


def validate_visit2_adaptation(
    value: dict[str, Any], *, profile: dict[str, Any], memory1: dict[str, Any],
    required_v2_keys: tuple[str, ...], response_style: str, reporting_style: str,
) -> dict[str, Any]:
    expected_keys = {
        "patient_id", "profile_id", "difficulty", "v2_reporting_style",
        "v2_clinician_input_response", "visit2_result_classification",
        "explicit_outcomes", "visit2_interval", "active_plan", "v2_patient_beats",
    }
    if set(value) != expected_keys:
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 adaptation keys mismatch")
    if (value["patient_id"], value["profile_id"], value["difficulty"]) != (
        profile["patient_id"], profile["profile_id"], profile["difficulty"],
    ):
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 adaptation identity mismatch")
    if value["v2_reporting_style"] != reporting_style or value["v2_clinician_input_response"] != response_style:
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 assigned style drift")
    if set(value["explicit_outcomes"]) != {"visit2_attempt_1", "visit2_attempt_2"}:
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 outcome inventory mismatch")
    required_outcome_keys = {
        "plan_started", "intermediate_steps_completed", "plan_followed",
        "target_use_outcome", "primary_behavioral_goal",
        "primary_goal_met", "burden_or_side_effect", "plain_fact",
    }
    for name, outcome in value["explicit_outcomes"].items():
        value["explicit_outcomes"][name] = normalize_outcome_execution(outcome)
        outcome = value["explicit_outcomes"][name]
        if set(outcome) != required_outcome_keys:
            raise RuntimeError(f"{profile['patient_id']}: malformed Visit 2 outcome {name}")
    snapshot = memory1["final_plan_snapshot"]
    endpoint = snapshot.get("endpoint_contract") or plan_endpoint_contract(profile)
    v1_goal = endpoint["behavioral_endpoint"]
    # The longitudinal target is pipeline-owned metadata.  Adapters may phrase it
    # slightly differently, but may not redefine it (for example, from no smoking
    # to making an urge disappear).  Canonicalize it to the frozen Visit 1 target.
    for outcome in value["explicit_outcomes"].values():
        outcome["primary_behavioral_goal"] = v1_goal
        if any(marker in v1_goal.casefold() for marker in ("without smoking", "without vaping", "without using", "no smokeless", "without dip", "without tobacco")):
            expected_met = outcome["target_use_outcome"] in {"no_use", "reach_without_use"}
            if outcome["primary_goal_met"] is not expected_met:
                raise RuntimeError(
                    f"{profile['patient_id']}: use outcome contradicts the frozen primary behavioral goal"
                )
    observed = classify_attempt(value["explicit_outcomes"]["visit2_attempt_1"])
    value["visit2_result_classification"] = observed
    if set(value["v2_patient_beats"]) != set(required_v2_keys):
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 beat inventory mismatch")
    for key, beat in value["v2_patient_beats"].items():
        if set(beat) != {"content", "length_hint"} or beat["length_hint"] not in {"brief", "medium", "story"}:
            raise RuntimeError(f"{profile['patient_id']}: malformed Visit 2 beat {key}")
        assert_clean(beat["content"], f"{profile['patient_id']} Visit 2 beat {key}")

    interval = value["visit2_interval"]
    if set(interval) != {"duration", "ordinary_moments", "clinician_contribution", "continuity_contract"}:
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 interval keys mismatch")
    contract = interval["continuity_contract"]
    expected_contract = {
        "visit1_plan_patient_quotes", "visit1_rejected_directions", "self_added_actions",
        "visit2_disposition", "changed_dimensions", "continuity_explanation", "one_main_plan_only",
    }
    if set(contract) != expected_contract:
        raise RuntimeError(f"{profile['patient_id']}: continuity contract keys mismatch")
    if contract["visit1_rejected_directions"] != memory1["rejected_directions"]:
        raise RuntimeError(f"{profile['patient_id']}: continuity rejected directions drift")
    patient_corpus = "\n".join(
        [row["patient"] for row in snapshot["rows"]] + [snapshot["patient_close"]]
    )
    quotes = contract["visit1_plan_patient_quotes"]
    grounded = []
    if isinstance(quotes, list):
        grounded = [
            quote for quote in quotes
            if isinstance(quote, str) and quote.strip() and quote in patient_corpus
        ]
    if len(grounded) < 2:
        for row in snapshot["rows"]:
            quote = row["patient"]
            if quote not in grounded:
                grounded.append(quote)
            if len(grounded) >= 2:
                break
    contract["visit1_plan_patient_quotes"] = grounded[:6]
    if not 2 <= len(contract["visit1_plan_patient_quotes"]) <= 6:
        raise RuntimeError(f"{profile['patient_id']}: Visit 1 plan quote is not grounded")
    if contract["one_main_plan_only"] is not True:
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 plan is not single-mechanism")
    disposition = contract["visit2_disposition"]
    allowed_dispositions = {
        "retain_unchanged", "deescalate_to_optional_backup", "move_preparation_earlier", "change_initiation_cue",
        "change_action", "change_setting", "change_access", "remove_burdensome_component",
    }
    if disposition not in allowed_dispositions:
        raise RuntimeError(f"{profile['patient_id']}: invalid Visit 2 disposition")
    dimensions = contract["changed_dimensions"]
    if not isinstance(dimensions, list) or not all(
        item in {"preparation", "cue", "action", "setting", "access", "burden"} for item in dimensions
    ):
        raise RuntimeError(f"{profile['patient_id']}: invalid changed dimensions")
    if disposition == "retain_unchanged" and dimensions:
        raise RuntimeError(f"{profile['patient_id']}: unchanged plan claims changed dimensions")
    if disposition != "retain_unchanged" and not dimensions:
        raise RuntimeError(f"{profile['patient_id']}: changed plan has no changed dimension")
    if observed == "mechanism_failure" and not set(dimensions) & {"action", "setting", "access"}:
        raise RuntimeError(f"{profile['patient_id']}: mechanism failure did not change mechanism")
    if observed == "natural_success_without_plan" and disposition != "deescalate_to_optional_backup":
        raise RuntimeError(f"{profile['patient_id']}: natural success was turned into an adherence problem")
    if observed == "effective_with_burden" and disposition != "remove_burdensome_component":
        raise RuntimeError(f"{profile['patient_id']}: burden was not removed")
    if observed == "effective_and_acceptable" and disposition != "retain_unchanged":
        raise RuntimeError(f"{profile['patient_id']}: effective plan was unnecessarily changed")
    self_added = contract["self_added_actions"]
    if not isinstance(self_added, list) or not all(isinstance(item, str) and item.strip() for item in self_added):
        raise RuntimeError(f"{profile['patient_id']}: malformed self-added actions")
    if self_added:
        if not profile.get("allow_self_added_action", False):
            raise RuntimeError(f"{profile['patient_id']}: Patient-added action was not disclosed or allowed")
        early = " ".join(
            value["v2_patient_beats"][key]["content"]
            for key in ("open", "choose_episode", "before", "sequence_1", "sequence_2")
        ).casefold()
        if not any(marker in early for marker in (
            "i added", "i also", "on my own", "i started", "we had not discussed",
            "wasn't in the plan", "was not in the plan",
        )):
            raise RuntimeError(f"{profile['patient_id']}: self-added interval action was not disclosed")
    contribution = interval["clinician_contribution"]
    if not isinstance(contribution, str) or not contribution.strip():
        raise RuntimeError(f"{profile['patient_id']}: clinician contribution malformed")
    if contribution.strip().casefold() == "none_needed":
        contribution_beats = " ".join(
            value["v2_patient_beats"][key]["content"]
            for key in ("permission", "provide_elicit")
        ).casefold()
        if any(marker in contribution_beats for marker in (
            "you can offer", "go ahead", "your suggestion", "one suggestion", "one idea from you",
        )):
            raise RuntimeError(f"{profile['patient_id']}: needless Doctor-advice setup survived")
    active = value["active_plan"]
    expected_active_keys = {
        "main_action", "behavioral_endpoint", "scope", "main_mechanism",
        "action_family", "evidence_link", "status",
    }
    if not isinstance(active, dict) or set(active) != expected_active_keys:
        raise RuntimeError(f"{profile['patient_id']}: Visit 2 active plan malformed")
    probe = copy.deepcopy(profile)
    probe["active_plan"] = copy.deepcopy(active)
    probe["v2_patient_beats"] = copy.deepcopy(value["v2_patient_beats"])
    validate_profile_treatment_match(probe, 2)
    return value


def adapt_visit2_profile(
    client: Any, *, patient_root: Path, profile: dict[str, Any], visit1: dict[str, Any],
    memory1: dict[str, Any], response_style: str, reporting_style: str,
    result_classification: str,
) -> dict[str, Any]:
    required_v2_keys = visit_keys(profile["difficulty"], 2, profile["patient_id"])
    adapted = call_json(
        client, output=patient_root,
        path=patient_root / "calls" / "luna_visit2_continuity_adapter.json",
        model=LUNA, system=VISIT2_ADAPTER_SYSTEM,
        payload={
            "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
            "difficulty": profile["difficulty"],
            "stable_profile_without_provisional_visit2": {
                key: copy.deepcopy(value) for key, value in profile.items()
                if key not in {"v2_patient_beats", "visit2_interval", "active_plan", "visit2_result_classification"}
            },
            "visit1_final": visit1,
            "visit1_memory": memory1,
            "required_v2_keys": list(required_v2_keys),
            "required_v2_response_style": response_style,
            "required_v2_reporting_style": reporting_style,
            "required_v2_result_classification": result_classification,
            "pipeline_owned_endpoint_exact": memory1["final_plan_snapshot"]
            ["endpoint_contract"]["behavioral_endpoint"],
        },
        role="luna_visit2_continuity_adapter", effort="high",
    )
    correction_instruction = V2_ADAPTER_CORRECTION_INSTRUCTIONS.get(profile["patient_id"])
    if correction_instruction:
        adapted = call_json(
            client, output=patient_root,
            path=patient_root / "calls" / "luna_visit2_continuity_adapter.corrected_v8.json",
            model=LUNA, system=V2_ADAPTER_CORRECTION_SYSTEM,
            payload={
                "rejected_adapter": adapted,
                "correction_instruction": correction_instruction,
                "frozen_treatment_match_contract": profile["treatment_match_contract"],
                "frozen_visit1_final": visit1,
                "frozen_visit1_memory": memory1,
                "required_v2_keys": list(required_v2_keys),
            },
            role="luna_visit2_continuity_adapter_correction_v8", effort="high",
        )
        # Correction models occasionally echo controller-only request fields.
        # They are non-clinical metadata and are not part of the frozen adapter schema.
        for extra_key in ("required_v2_keys", "rejected_directions"):
            adapted.pop(extra_key, None)
    adapted = validate_visit2_adaptation(
        adapted, profile=profile, memory1=memory1, required_v2_keys=required_v2_keys,
        response_style=response_style, reporting_style=reporting_style,
    )
    result = copy.deepcopy(profile)
    result["v2_reporting_style"] = adapted["v2_reporting_style"]
    result["v2_clinician_input_response"] = adapted["v2_clinician_input_response"]
    result["visit2_result_classification"] = adapted["visit2_result_classification"]
    result["explicit_outcomes"] = {
        "visit1_selected_event": copy.deepcopy(profile["explicit_outcomes"]["visit1_selected_event"]),
        **copy.deepcopy(adapted["explicit_outcomes"]),
    }
    result["visit2_interval"] = copy.deepcopy(adapted["visit2_interval"])
    result["active_plan"] = copy.deepcopy(adapted["active_plan"])
    result["v2_patient_beats"] = copy.deepcopy(adapted["v2_patient_beats"])
    result["selected_plan_count"] = 1
    validate_profile_treatment_match(result, 2)
    g_path = patient_root / "mi_profile.visit2.frozen.json"
    util.write_json(g_path, result)
    return result


def validate_prior_memory(memory: dict[str, Any], profile: dict[str, Any]) -> None:
    patient_id = profile["patient_id"]
    if memory.get("patient_id") != patient_id or memory.get("profile_id") != patient_id:
        raise RuntimeError(f"{patient_id}: prior memory identity mismatch")
    if memory.get("through_visit_id") != 1:
        raise RuntimeError(f"{patient_id}: Visit 2 requires memory through Visit 1")
    if memory.get("rejected_directions") != profile["rejected_directions"]:
        raise RuntimeError(f"{patient_id}: rejected-direction memory drift")
    expected_boundaries = [
        {
            "direction": direction,
            "status": "rejected_in_visit_1",
            "may_reintroduce_only_if_patient_reopens": True,
        }
        for direction in profile["rejected_directions"]
    ]
    if memory.get("durable_rejection_boundaries") != expected_boundaries:
        raise RuntimeError(f"{patient_id}: durable rejection boundary drift")
    if memory.get("attempt_results") != expected_attempt_results(profile, 1):
        raise RuntimeError(f"{patient_id}: prior memory contains missing or future attempts")
    snapshot = memory.get("final_plan_snapshot")
    if not isinstance(snapshot, dict) or snapshot.get("source_visit_id") != 1:
        raise RuntimeError(f"{patient_id}: missing exact Visit 1 plan snapshot")
    if not isinstance(snapshot.get("rows"), list) or not snapshot["rows"]:
        raise RuntimeError(f"{patient_id}: empty Visit 1 plan snapshot")
    snapshot_contract = snapshot.get("endpoint_contract")
    expected_contract = plan_endpoint_contract(profile)
    # Visit 2 may change the concrete intermediate action while preserving the
    # same longitudinal endpoint.  Continuity therefore binds the endpoint and
    # its success/failure semantics, not the prior visit's action wording.
    if not isinstance(snapshot_contract, dict) or any(
        snapshot_contract.get(key) != expected_contract.get(key)
        for key in ("behavioral_endpoint", "success_definition", "failure_definition")
    ):
        raise RuntimeError(f"{patient_id}: Visit 1 endpoint contract drift")
    if snapshot.get("treatment_match_contract") != profile["treatment_match_contract"]:
        raise RuntimeError(f"{patient_id}: treatment-match contract drift")
    if not isinstance(memory.get("active_plans"), list) or len(memory["active_plans"]) != 1:
        raise RuntimeError(f"{patient_id}: invalid active plan memory")


def call_json(client: Any, *, output: Path, path: Path, model: str, system: str,
              payload: dict[str, Any], role: str, effort: str) -> dict[str, Any]:
    return util.call_json(
        client, output=output, path=path, model=model, system=system,
        payload=payload, role=role, effort=effort,
    )


def compact(pairs: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    return copy.deepcopy(pairs[-limit:])


def normalize_sol_surface(
    value: dict[str, Any], profile: dict[str, Any], visit_id: int,
) -> dict[str, Any]:
    value = copy.deepcopy(value)
    replacements = (
        ("one ordinary action", "something small I can do once"),
        ("ordinary action", "simple thing"),
        ("fair test", "workable plan"),
        ("a fair version", "a workable version"),
        ("nicotine-vape-free", "not vaping"),
        ("ordinary handoffs", "transitions"),
        ("ordinary handoff", "transition"),
        (
            "I tried it twice. The two times were different enough to compare.",
            "I tried it properly once, and there were a couple of other times when I forgot about it.",
        ),
        (
            "I tried the steps during two transitions. The two experiences were different enough to compare.",
            "I remembered the steps clearly once. On some other occasions I only remembered partway through.",
        ),
        (
            "The second one was different because I did not do what we picked. I am not calling it the same test.",
            "The second one was different because I did not do what we picked.",
        ),
        (
            "The second one was different because I did not do what we picked. I'm not calling it the same test.",
            "The second one was different because I did not do what we picked.",
        ),
        (
            "The second one was different because I did not do what we picked. I’m not calling it the same test.",
            "The second one was different because I did not do what we picked.",
        ),
        ("That was the clean test.", "That was the time I did what we planned."),
        ("That was a clean test.", "That was a time I did what we planned."),
        ("wasn't a clean test because", "was different because"),
        ("was not a clean test because", "was different because"),
        ("wasn’t a clean test because", "was different because"),
        ("wasn't a fair test because", "was different because"),
        ("was not a fair test because", "was different because"),
        ("wasn’t a fair test because", "was different because"),
        ("I am not calling it the same test.", "It was different because I did not do what we picked."),
        ("I'm not calling it the same test.", "It was different because I did not do what we picked."),
        ("I’m not calling it the same test.", "It was different because I did not do what we picked."),
        ("No correction.", "That's right."),
        ("So in the more recent evening cleanup,", "So in the evening cleanup we chose,"),
        (
            "I'll keep that small bag response for errand urges and leave out the extra rearranging. "
            "That protects what worked without making the day about tobacco.",
            "If the urge comes up while I'm packing, I'll put in the next thing and keep going. "
            "I won't rearrange the bag over and over.",
        ),
        (
            "I’ll keep that small bag response for errand urges and leave out the extra rearranging. "
            "That protects what worked without making the day about tobacco.",
            "If the urge comes up while I’m packing, I’ll put in the next thing and keep going. "
            "I won't rearrange the bag over and over.",
        ),
        (
            "I would keep it to this one transition and make starting the counter my first move. "
            "I do not want to track anything else.",
            "I’d keep it to this one transition and make starting the counter my first move. "
            "More than that would be too much.",
        ),
        (
            "Yes. I choose the stand-and-stretch plan for the drawing spot. It's a clear change from the mark, "
            "and it connects with why I want to stop.",
            "Yes. I'll try standing and stretching at the drawing spot instead of making the pencil mark.",
        ),
    )

    def rewrite(text: Any) -> Any:
        if not isinstance(text, str):
            return text
        for old, new in replacements:
            text = text.replace(old, new)
        return text

    for row in value.get("pairs", []):
        row["doctor"] = rewrite(row.get("doctor"))
        row["patient"] = rewrite(row.get("patient"))
    value["doctor_close"] = rewrite(value.get("doctor_close"))
    value["patient_close"] = rewrite(value.get("patient_close"))
    if profile["patient_id"] == "pt_661091210a585e6a":
        by_key = {row["controller_key"]: row for row in value["pairs"]}
        if visit_id == 1:
            by_key["specifics"]["doctor"] = (
                "Let's make the endpoint unambiguous. Showering and getting dressed are steps toward it. "
                "Is success getting dressed before a cigarette, or reaching breakfast without smoking?"
            )
            by_key["specifics"]["patient"] = (
                "Reaching breakfast without smoking. If I smoke after I get dressed but before breakfast, "
                "I started the plan but didn't reach the goal."
            )
        else:
            by_key["missed"]["doctor"] = (
                "Both mornings ended with a cigarette before breakfast. You got farther on the first, but "
                "neither reached the endpoint. What happened after you got dressed that led to smoking instead "
                "of sitting down to eat?"
            )
            by_key["missed"]["patient"] = (
                "I was ready, but I still reached for the cigarette before I sat down. Getting dressed hadn't "
                "changed that part."
            )
    if profile["patient_id"] == "pt_f77831e5bc949a30" and visit_id == 2:
        by_key = {row["controller_key"]: row for row in value["pairs"]}
        by_key["distinguish"]["patient"] = (
            "The second time I skipped both steps, but I kept moving and did not vape. "
            "That felt less consuming than stopping to watch the urge."
        )
    return value


def normalize_visit_structure(
    value: dict[str, Any], source: dict[str, Any], keys: tuple[str, ...], visit_id: int,
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]:
    value = copy.deepcopy(value)
    source = copy.deepcopy(source)
    normalized_keys = keys
    if visit_id == 1:
        context_row = next(
            (row for row in value["pairs"] if row["controller_key"] == "context_3"),
            None,
        )
        compares_prior_two = False
        if context_row is not None:
            question = context_row["doctor"].casefold()
            compares_prior_two = "which" in question and any(
                marker in question for marker in ("most recent", "happened most recently", "closest one")
            )
        if context_row is None or not compares_prior_two:
            value["pairs"] = [row for row in value["pairs"] if row["controller_key"] != "context_3"]
            source["pairs"] = [row for row in source["pairs"] if row["controller_key"] != "context_3"]
            normalized_keys = tuple(key for key in keys if key != "context_3")
            value["mechanical_structure_normalization"] = {
                "dropped_controller_key": "context_3",
                "reason": (
                    "context_3_already_absent_in_corrective_source"
                    if context_row is None
                    else "mechanical_third_context_removed_before_event_selection"
                ),
                "clinical_text_generated": False,
            }
    return value, source, normalized_keys


def rolling_update(client: Any, *, output: Path, visit_id: int, pairs: list[dict[str, Any]],
                   prior: dict[str, Any], start: int, reason: str) -> dict[str, Any]:
    return call_json(
        client, output=output,
        path=output / "calls" / f"rolling_{start + 1:02d}_{len(pairs):02d}_{reason}.json",
        model=LUNA, system=ROLLING_MEMORY_SYSTEM,
        payload={"visit_id": visit_id, "prior": prior, "new_exchanges": pairs[start:], "reason": reason},
        role=f"luna_rolling_memory_v{visit_id}_{reason}", effort="medium",
    )


def opening_contains_unresolved_third_person_pronoun(text: str) -> bool:
    """Legacy behavior; newer pipelines may install a stricter resolver."""
    return bool(re.search(r"\b(his|her|their)\b", text.casefold()))


def implementation_failure_mislabeled_as_plan_failure(text: str) -> bool:
    """Legacy behavior; newer pipelines may install a context-aware resolver."""
    lowered = text.casefold()
    return any(term in lowered for term in (
        "not enough", "didn't work", "did not work", "failed", "failure",
    ))


def validate_final(value: dict[str, Any], source: dict[str, Any], profile: dict[str, Any],
                   visit_id: int, keys: tuple[str, ...]) -> dict[str, Any]:
    identity = (value.get("patient_id"), value.get("profile_id"), value.get("difficulty"), value.get("visit_id"))
    expected = (profile["patient_id"], profile["profile_id"], profile["difficulty"], visit_id)
    if identity != expected:
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: identity mismatch")
    pairs, source_pairs = value.get("pairs"), source.get("pairs")
    if not isinstance(pairs, list) or not isinstance(source_pairs, list) or len(pairs) != len(source_pairs):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: pair count changed")
    if [row.get("controller_key") for row in pairs] != list(keys):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: key sequence changed")
    if visit_id == 1:
        # These two lines are user-approved surface wording. Sol may improve the
        # rest of the visit, but it may not turn the amount question into a product
        # menu or turn the Patient into a provenance narrator.
        amount_row = next(row for row in pairs if row.get("controller_key") == "current_amount")
        amount_row["doctor"] = final_current_amount_question(profile)
        amount_row["patient"] = profile["current_amount_answer"]
        # This is also a user-approved open question.  Free rephrasing repeatedly
        # turned it back into a multiple-choice menu, so preserve the exact form.
        reluctant_row = next(row for row in pairs if row.get("controller_key") == "most_reluctant")
        reluctant_row["doctor"] = most_reluctant_question(profile)
    patient_counts: list[int] = []
    for row, original in zip(pairs, source_pairs, strict=True):
        if any(row.get(key) != original.get(key) for key in ("exchange_id", "controller_key", "stage")):
            raise RuntimeError(f"{profile['patient_id']} v{visit_id}: structure changed")
        doctor, patient = row.get("doctor"), row.get("patient")
        if not isinstance(doctor, str) or not doctor.strip() or not isinstance(patient, str) or not patient.strip():
            raise RuntimeError(f"{profile['patient_id']} v{visit_id}: empty speech")
        assert_clean(doctor, f"{profile['patient_id']} Doctor")
        assert_clean(patient, f"{profile['patient_id']} Patient")
        if util.longest_shared_run(doctor, patient) >= 13:
            raise RuntimeError(f"{profile['patient_id']} v{visit_id}: Patient parroting")
        patient_counts.append(len(patient.split()))
    for key in ("doctor_close", "patient_close"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise RuntimeError(f"{profile['patient_id']} v{visit_id}: missing close")
        assert_clean(value[key], f"{profile['patient_id']} {key}")
    average = sum(patient_counts) / len(patient_counts)
    if not 12 <= average <= 50 or sum(count <= 22 for count in patient_counts) < 6:
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: unnatural Patient length distribution {average:.1f}")
    by_key = {row["controller_key"]: row for row in pairs}
    validate_rejection_sequence(
        pairs, profile["patient_id"],
        profile["rejected_directions"] if visit_id == 2 else None,
    )
    if visit_id == 1 and by_key["most_reluctant"]["doctor"] != most_reluctant_question(profile):
        raise RuntimeError(f"{profile['patient_id']}: menu question survived Sol")
    if visit_id == 1:
        if by_key["current_amount"]["doctor"] != final_current_amount_question(profile):
            raise RuntimeError(f"{profile['patient_id']}: amount question drift")
        if by_key["current_amount"]["patient"] != profile["current_amount_answer"]:
            raise RuntimeError(f"{profile['patient_id']}: amount answer drift")
    whole = " ".join(
        [row["doctor"] + " " + row["patient"] for row in pairs]
        + [value["doctor_close"], value["patient_close"]]
    ).casefold()
    research_phrases = (
        "can't say it caused", "cannot say it caused",
        "not taking that to mean", "causal inference", "for this conversation",
        "not a confirmed memory", "fair test", "clean test", "plan had never really entered",
        "plan had not entered the sequence", "preparation happens earlier now",
        "deals with the missed starts", "not a count of every urge",
        "considering the list did not mean", "implementation failure", "mechanism failure",
        "representative episode", "visit2 disposition",
    )
    if any(phrase in whole for phrase in research_phrases):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: research-style speech survived")
    abstract_doctor_phrases = (
        "how does that connect with what you ultimately want",
        "what was that moment like for you",
    )
    doctor_whole = " ".join(row["doctor"] for row in pairs).casefold()
    if any(phrase in doctor_whole for phrase in abstract_doctor_phrases):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: abstract Doctor question survived")
    patient_whole = " ".join([row["patient"] for row in pairs] + [value["patient_close"]]).casefold()
    patient_ledger_phrases = (
        "i own this version", "i own that version", "cannot show whether", "can't show whether",
        "can’t show whether", "primary behavioral goal", "burden stays acceptable",
        "retain, adjust, and stop", "retain, adjust, or stop", "i will retain",
        "plan had never really entered", "preparation happens earlier", "missed starts",
        "not a count of every urge", "considering the list did not mean",
        "implementation failure", "mechanism failure", "representative episode", "disposition",
    )
    if any(phrase in patient_whole for phrase in patient_ledger_phrases):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: Patient sounds like a treatment reviewer")
    ambiguous_use_phrases = (
        "can't say whether i smoked", "cannot say whether i smoked", "don't know whether i smoked",
        "not sure whether i smoked", "can't say whether i vaped", "cannot say whether i vaped",
        "don't know whether i vaped", "not sure whether i vaped", "don't know whether i'd already used",
        "don't know whether i had already used", "can't say whether i used", "cannot say whether i used",
    )
    if any(phrase in whole for phrase in ambiguous_use_phrases):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: implausibly ambiguous use outcome")
    if visit_id == 1:
        route_keys = set(HISTORY_ROUTE_KEYS[profile["history_route"]])
        if not route_keys <= set(by_key):
            raise RuntimeError(f"{profile['patient_id']}: assigned history route missing")
        other_history = {
            key for route, keys_for_route in HISTORY_ROUTE_KEYS.items()
            if route != profile["history_route"] for key in keys_for_route
        }
        if other_history & set(by_key):
            raise RuntimeError(f"{profile['patient_id']}: unassigned history route leaked")
        if profile["history_route"] != "origin":
            history_text = " ".join(
                by_key[key]["doctor"] for key in route_keys
            ).casefold()
            if any(marker in history_text for marker in (
                "first time you", "first cigarette", "first vape", "first used", "earliest use",
            )):
                raise RuntimeError(f"{profile['patient_id']}: first-use question leaked into non-origin route")
        agenda = profile["patient_agenda"]
        if agenda["must_address"]:
            first_two = " ".join(
                pairs[index][speaker] for index in range(min(2, len(pairs))) for speaker in ("doctor", "patient")
            ).casefold()
            agenda_tokens = {
                token for token in re.findall(r"[a-z]+", agenda["spoken_request"].casefold())
                if len(token) >= 4 and token not in {"want", "would", "about", "trying", "help"}
            }
            if len(agenda_tokens & set(re.findall(r"[a-z]+", first_two))) < 2:
                raise RuntimeError(f"{profile['patient_id']}: Patient agenda was not engaged at opening")
        opening_patient = pairs[0]["patient"]
        if opening_contains_unresolved_third_person_pronoun(opening_patient):
            raise RuntimeError(f"{profile['patient_id']}: opening contains an unresolved third-person pronoun")
        prospective = " ".join(
            row["patient"] for row in pairs if row["stage"] in {"planning", "joint_choice"}
        ).casefold()
        prospective += " " + value["patient_close"].casefold()
        future_leak_patterns = (
            r"\bi tried (it|this|the plan|the step)",
            r"\bi followed (it|this|the plan|the step)",
            r"\bi skipped (it|this|the plan|the step)",
            r"\bthe first time\b.*\bthe second time\b",
            r"\bfollowed\b.*\b(still smoked|still vaped|still used)\b",
        )
        if any(re.search(pattern, prospective) for pattern in future_leak_patterns):
            raise RuntimeError(f"{profile['patient_id']}: Visit 1 contains a future attempt result")
        close = value["patient_close"].casefold()
        if not any(marker in close for marker in (
            "i'll", "i’ll", "i will", "willing", "i can try", "i can test",
            "haven't tried", "haven’t tried", "have not tried",
        )):
            raise RuntimeError(f"{profile['patient_id']}: Visit 1 close is not prospective")
        status_patient = by_key["current_status"]["patient"].casefold()
        amount_like = re.search(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|half a|full)\s+"
            r"(pack|packs|can|cans|cigarette|cigarettes|time|times)\b|\bevery\s+(half hour|hour)\b",
            status_patient,
        )
        if amount_like:
            raise RuntimeError(f"{profile['patient_id']}: current status disclosed amount before amount question")
        baseline_doctor = " ".join(
            row["doctor"] for row in pairs if row["stage"] in {"history", "assessment", "formulation"}
        ).casefold()
        if any(phrase in baseline_doctor for phrase in ("didn't meet your goal", "did not meet your goal", "failed your goal", "failed the plan")):
            raise RuntimeError(f"{profile['patient_id']}: pre-plan event was mislabeled as treatment failure")
        elaboration = by_key["patient_elaboration"]["patient"].strip().casefold()
        if elaboration.startswith(("no,", "no.", "actually,", "that's not", "that’s not", "not quite")):
            raise RuntimeError(f"{profile['patient_id']}: manufactured factual correction survived")
    if visit_id == 2:
        first_attempt = profile["explicit_outcomes"]["visit2_attempt_1"]
        classification = profile["visit2_result_classification"]
        missed_doctor = by_key["missed"]["doctor"].casefold()
        review_doctor = " ".join(
            row["doctor"] for row in pairs if row["stage"] in {"review", "formulation"}
        ).casefold()
        failure_terms = ("not enough", "didn't work", "did not work", "failed", "failure")
        success_terms = (
            "worked", "met the", "reached the", "success", "no-use result",
            "didn't use", "did not use", "didn't smoke", "didn’t smoke", "without smoking", "without vaping",
            "without nicotine", "without snuff", "without dip", "without tobacco",
            "without use", "main goal was met", "goal was met", "didn't smoke",
            "did not smoke", "without using", "finished the", "completed the",
            "stayed off", "stayed vape-free", "staying vape-free",
        )
        initiation_terms = (
            "did not start", "didn't start", "wasn't started", "was not started",
            "did not use the plan", "didn't use the plan", "did not get to the step",
            "forgot", "remembered too late", "what stopped you from starting",
            "missed start", "never started", "never began", "never got started",
            "cannot show whether", "can't show whether", "can’t show whether",
            "can't show", "can’t show", "did not begin", "didn't begin", "didn’t begin",
            "before the sentence", "hesitation came before", "did not say the sentence",
            "didn't say the sentence", "didn’t say the sentence",
            "hesitation before saying", "got in the way of saying",
        )
        retain_terms = ("keep", "continue", "same plan", "retain", "leave it as it is", "worked well enough")
        if classification in {"natural_success_without_plan", "effective_with_burden", "effective_and_acceptable"}:
            if not any(term in review_doctor for term in success_terms):
                raise RuntimeError(f"{profile['patient_id']}: behavioral success was mislabeled as plan failure")
        if classification == "natural_success_without_plan":
            second_attempt = profile["explicit_outcomes"]["visit2_attempt_2"]
            second_supports_initiation_analysis = (
                second_attempt["plan_started"] is False
                and second_attempt["primary_goal_met"] is False
            )
            if (
                any(term in missed_doctor for term in failure_terms + initiation_terms)
                and not any(term in missed_doctor for term in success_terms)
                and not second_supports_initiation_analysis
            ):
                raise RuntimeError(f"{profile['patient_id']}: natural success was mislabeled as failed initiation")
            planning_doctor = " ".join(
                row["doctor"] for row in pairs if row["stage"] in {"planning", "joint_choice"}
            ).casefold()
            optional_terms = ("optional", "backup", "only if", "if it lingers", "if the thought stays", "keep reading")
            if not any(term in planning_doctor for term in optional_terms):
                raise RuntimeError(f"{profile['patient_id']}: unused intervention was not de-escalated")
        if classification == "mechanism_failure":
            mechanism_text = missed_doctor + " " + review_doctor
            mechanism_failure_language = (
                any(term in mechanism_text for term in failure_terms)
                or bool(re.search(r"did(n't| not) .{0,80} enough", mechanism_text))
                or bool(re.search(
                    r"didn['’]t .{0,120}without (nicotine|smoking|vaping|using|tobacco|snuff)",
                    mechanism_text,
                ))
                or any(term in mechanism_text for term in (
                    "failed to touch", "failed to change", "did not change", "didn't change",
                    "did not interrupt", "didn't interrupt", "still used", "still smoked",
                    "used a moment later", "smoked a moment later",
                     "did not achieve", "didn't achieve",
                     "did not reach", "didn't reach", "neither reached",
                     "did not get you through", "didn't get you through",
                     "did not get me through", "didn't get me through",
                     "did not help you get", "didn't help you get",
                     "did not help me get", "didn't help me get",
                     "did not prevent", "didn't prevent", "didn’t prevent",
                 ))
            )
            if not mechanism_failure_language:
                raise RuntimeError(f"{profile['patient_id']}: followed-plan failure was not acknowledged")
        if classification == "implementation_failure":
            if not any(term in review_doctor for term in initiation_terms):
                raise RuntimeError(f"{profile['patient_id']}: nonexecution was not identified as an initiation problem")
            if implementation_failure_mislabeled_as_plan_failure(missed_doctor):
                raise RuntimeError(f"{profile['patient_id']}: nonexecution was mislabeled as plan failure")
        if classification == "effective_and_acceptable":
            planning_doctor = " ".join(
                row["doctor"] for row in pairs if row["stage"] in {"planning", "joint_choice"}
            ).casefold()
            if not any(term in planning_doctor for term in retain_terms):
                raise RuntimeError(f"{profile['patient_id']}: effective acceptable plan was not retained")

        early_patient = " ".join(row["patient"] for row in pairs[:2]).casefold()
        scripted_attempt_patterns = (
            r"\bi tried (it|the plan|the steps?) twice\b",
            r"\btwo attempts\b", r"\btwo times\b", r"\btwo transitions\b",
            r"\bthe two (experiences|attempts|times)\b",
            r"different enough to compare",
        )
        if any(re.search(pattern, early_patient) for pattern in scripted_attempt_patterns):
            raise RuntimeError(f"{profile['patient_id']}: Visit 2 reports a scripted exact-two experiment")
        early_doctor = pairs[0]["doctor"].casefold()
        leakage_patterns = (
            r"\bthere were two\b", r"\bone when you\b.*\banother when you\b",
            r"\byou (smoked|vaped|used)\b", r"\byou (didn't|did not) (smoke|vape|use)\b",
        )
        if any(re.search(pattern, early_doctor) for pattern in leakage_patterns):
            raise RuntimeError(f"{profile['patient_id']}: Doctor leaked an undisclosed Visit 2 result")

        contribution = by_key["provide_elicit"]["doctor"].casefold()
        contribution_contract = profile["visit2_interval"]["clinician_contribution"].strip().casefold()
        if contribution_contract == "none_needed":
            permission_text = by_key["permission"]["doctor"].casefold()
            if any(marker in permission_text + " " + contribution for marker in (
                "may i offer", "could i offer", "would it be okay if i offered", "one suggestion",
                "can i suggest", "let me suggest",
            )):
                raise RuntimeError(f"{profile['patient_id']}: Doctor claimed Patient's complete idea as advice")
            patient_idea = by_key["develop_idea"]["patient"]
            if util.longest_shared_run(patient_idea, by_key["provide_elicit"]["doctor"]) >= 8:
                raise RuntimeError(f"{profile['patient_id']}: Doctor merely repackaged the Patient's idea")
        for rejected in profile["rejected_directions"]:
            normalized = rejected.strip().casefold()
            if len(normalized) >= 5 and normalized in contribution:
                raise RuntimeError(f"{profile['patient_id']}: Visit 1 rejection was reintroduced")
        contract = profile["visit2_interval"]["continuity_contract"]
        disposition = contract["visit2_disposition"]
        planning_text = " ".join(
            row["doctor"] + " " + row["patient"]
            for row in pairs if row["stage"] in {"planning", "joint_choice"}
        ).casefold()
        disposition_markers = {
            "retain_unchanged": ("keep the same", "unchanged", "try the same", "continue with", "keep using", "keep testing", "same seated"),
            "deescalate_to_optional_backup": ("optional", "backup", "only if", "keep reading", "do nothing special"),
            "move_preparation_earlier": ("before", "earlier", "ahead of"),
            "change_initiation_cue": ("reminder", "cue", "when i", "as soon as"),
            "change_action": ("instead", "change", "rather than"),
            "change_setting": (
                "different place", "leave the", "move to", "instead of staying", "change the setting",
                "changing the setting", "different setting", "setting makes a difference", "before the screen",
                "outside the room", "another room",
            ),
            "change_access": ("leave", "put", "move", "inside the bag", "out of reach"),
            "remove_burdensome_component": ("drop", "remove", "leave out", "optional", "not required", "no deliberate", "without making"),
        }
        if not any(marker in planning_text for marker in disposition_markers[disposition]):
            raise RuntimeError(f"{profile['patient_id']}: Visit 2 disposition is not spoken")
        doctor_plan_text = " ".join(
            row["doctor"] for row in pairs if row["stage"] in {"planning", "joint_choice"}
        ).casefold()
        doctor_plan_tokens = set(re.findall(r"[a-z]+", doctor_plan_text))
        rejection_stopwords = {
            "before", "after", "during", "review", "reviews", "next", "patient",
            "smoking", "tobacco", "nicotine", "cigarette", "cigarettes", "completely",
            "waiting", "pause", "urge", "urges", "another", "asking", "through",
            "screen", "stretch", "time", "every", "leave",
            "making", "reading", "response", "ending", "breakfast", "changing", "where",
            "moving", "farther", "chewing", "drawing",
            "pressure", "starts", "using",
        }
        for rejected in profile["rejected_directions"]:
            tokens = [
                token for token in re.findall(r"[a-z]+", rejected.casefold())
                if len(token) >= 5 and token not in rejection_stopwords
            ]
            if len(tokens) >= 2 and len(set(tokens) & doctor_plan_tokens) >= 2:
                if not any(marker in doctor_plan_text for marker in ("ruled out", "leave that out", "will not offer", "won't offer", "not bring")):
                    raise RuntimeError(f"{profile['patient_id']}: rejected direction was offered again")
        response = " ".join(
            by_key[key]["patient"]
            for key in ("direction", "provide_elicit", "patient_response")
        ).casefold()
        reject_markers = (
            "but no", "no,", "no.", "no walk", "won't", "wouldn't",
            "don't want", "do not want", "doesn't fit", "does not fit",
        )
        if (
            profile["v2_clinician_input_response"] == "reject"
            and contribution_contract != "none_needed"
            and not any(marker in response for marker in reject_markers)
        ):
            raise RuntimeError(f"{profile['patient_id']}: assigned Visit 2 rejection is missing")
        if profile["v2_clinician_input_response"] == "accept" and contribution_contract != "none_needed":
            acceptance = " ".join(
                by_key[key]["patient"] for key in ("provide_elicit", "patient_response")
            ).casefold()
            if not any(marker in acceptance for marker in (
                "yes", "accept", "fits", "works", "workable", "doable", "sounds good",
                "makes sense", "keep", "continue",
            )):
                raise RuntimeError(f"{profile['patient_id']}: assigned Visit 2 acceptance is missing")
        outcomes = profile["explicit_outcomes"]
        if is_abstinent_status(profile["current_status"]):
            used_then_stopped = (
                outcomes["visit2_attempt_1"]["target_use_outcome"] == "used"
                and outcomes["visit2_attempt_2"]["target_use_outcome"] in {"no_use", "reach_without_use"}
            )
            if used_then_stopped:
                review_text = " ".join(
                    row["doctor"] + " " + row["patient"]
                    for row in pairs if row["stage"] == "review"
                ).casefold()
                if not any(marker in review_text for marker in (
                    "what helped you stop", "what stopped it becoming", "what kept it to one",
                    "another cigarette", "another use", "stopped again", "did not continue",
                )):
                    raise RuntimeError(f"{profile['patient_id']}: lapse recovery was not explored")
    awkward_surface = (
        "closed nicotine", "nicotine item", "ordinary handoff", "ordinary action",
        "touch the breakfast things", "touch the things", "next natural pause",
    )
    if any(phrase in whole for phrase in awkward_surface):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: abstract or unnatural plan wording survived")
    product = profile["ordinary_product_wording"]
    forbidden_products = {
        "smoking": ("vape", "vaping", "snus", "snuff", "dip", "chew"),
        "vaping": ("cigarette", "smoking", "snus", "snuff", "dip", "chew"),
        "snus": ("cigarette", "smoking", "vape", "vaping", "snuff", "dip", "chew"),
        "snuff": ("cigarette", "smoking", "vape", "vaping", "snus", "dip", "chew"),
        "smokeless tobacco": ("cigarette", "smoking", "vape", "vaping"),
    }
    unambiguous_product_leak = any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", whole)
        for term in forbidden_products.get(product, ())
        if term not in {"dip", "chew"}
    )
    ambiguous_markers_are_forbidden = bool(
        {"dip", "chew"} & set(forbidden_products.get(product, ()))
    )
    ambiguous_product_leak = ambiguous_markers_are_forbidden and bool(re.search(
        r"\b(?:use|using|used|take|taking|took|reach for|reached for)\s+(?:some\s+)?dip\b"
        r"|\bdip tobacco\b|\bchew(?:ing)? tobacco\b",
        whole,
    ))
    if unambiguous_product_leak or ambiguous_product_leak:
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: non-target product leaked into dialogue")
    if visit_id == 1:
        first_idea = by_key["elicit_idea"]["patient"].casefold()
        bundle_markers = sum(
            marker in first_idea
            for marker in ("timer", "five things", "text someone", "message someone", "write down", "list")
        )
        if bundle_markers >= 2:
            raise RuntimeError(f"{profile['patient_id']}: Patient invented an overbuilt plan bundle")
    if visit_id == 1 and profile["difficulty"] == "hard":
        required_hard = {
            "hard_boundary", "hard_option_set", "hard_option_response", "hard_develop_choice",
        }
        if not required_hard <= set(by_key):
            raise RuntimeError(f"{profile['patient_id']}: hard negotiation arc missing")
        if "i reject" in by_key["hard_option_response"]["patient"].casefold():
            raise RuntimeError(f"{profile['patient_id']}: Patient sounds like an option classifier")

    patient_id = profile["patient_id"]
    plan_rows = [row for row in pairs if row["stage"] in {"planning", "joint_choice"}]
    plan_text = " ".join(row["doctor"] + " " + row["patient"] for row in plan_rows).casefold()
    validate_final_treatment_match(pairs, profile, visit_id)
    if patient_id == "pt_605387314fb57acc" and visit_id == 1:
        if any(term in plan_text for term in ("wash my hands", "wash your hands", "wash my face", "wash your face")):
            raise RuntimeError(f"{patient_id}: known use cue was reused as treatment")
        if not (
            "appointment" in plan_text
            and any(term in plan_text for term in ("put away", "kept away", "leave it put away", "unopened"))
            and any(term in plan_text for term in ("saved video", "short video", "video"))
        ):
            raise RuntimeError(f"{patient_id}: selected-wait behavioral plan is missing")
    if patient_id == "pt_644a6a3ee0122894" and visit_id == 1:
        if not any(term in plan_text for term in ("across the room", "on the shelf", "out of reach", "farther away")):
            raise RuntimeError(f"{patient_id}: known proximity obstacle was deferred instead of treated")
    if patient_id == "pt_661091210a585e6a":
        if visit_id == 1:
            option_text = (by_key["hard_option_set"]["doctor"] + " " + by_key["hard_option_set"]["patient"]).casefold()
            if not ("cigarette" in option_text and any(x in option_text for x in ("shower", "dress")) and "breakfast" in option_text):
                raise RuntimeError(f"{patient_id}: hard options are not tied to the first morning cigarette")
            endpoint_text = (
                by_key["specifics"]["doctor"] + " " + by_key["specifics"]["patient"]
            ).casefold()
            if not all(term in endpoint_text for term in ("breakfast", "without smoking", "started the plan", "didn't reach")):
                raise RuntimeError(f"{patient_id}: intermediate steps and behavioral endpoint remain ambiguous")
        else:
            if "breakfast" not in plan_text or "this morning" not in plan_text:
                raise RuntimeError(f"{patient_id}: smoke-free morning endpoint or tense is unclear")
            review = " ".join(row["doctor"] for row in pairs if row["stage"] in {"review", "formulation"}).casefold()
            if "completed the plan" in review or "did not use the plan" in review:
                raise RuntimeError(f"{patient_id}: intermediate progress was mislabeled as completion or nonuse")
            if not ("both mornings" in review and "neither reached" in review and "before breakfast" in review):
                raise RuntimeError(f"{patient_id}: both missed breakfast endpoints were not analyzed")
    if patient_id == "pt_c31b6857236642ae" and visit_id == 2:
        if profile["visit2_result_classification"] != "natural_success_without_plan":
            raise RuntimeError(f"{patient_id}: no-kettle no-vaping episodes were not classified as natural success")
        if not all(term in review_doctor for term in ("without vaping", "reading")):
            raise RuntimeError(f"{patient_id}: natural reading success was not named first")
        if any(term in plan_text for term in ("first thought is the signal", "as soon as i notice", "start at the first thought")):
            raise RuntimeError(f"{patient_id}: every passing thought was turned into a kettle task")
        if "keep reading" not in plan_text or not any(term in plan_text for term in ("only if", "optional", "backup")):
            raise RuntimeError(f"{patient_id}: ordinary reading was not primary and kettle was not optional")
    if patient_id == "pt_7df93b120f6d0322":
        chosen_rows = []
        chosen_started = False
        for row in plan_rows:
            if row["controller_key"] == "hard_develop_choice":
                chosen_started = True
            if chosen_started:
                chosen_rows.append(row)
        chosen_text = " ".join(row["doctor"] + " " + row["patient"] for row in chosen_rows).casefold()
        if any(term in chosen_text for term in ("walk outside", "go outside", "outdoor route", "usual route", "sit outside")):
            raise RuntimeError(f"{patient_id}: smoking-cue setting was reused as treatment")
        if visit_id == 1 and not ("kitchen" in plan_text and any(term in plan_text for term in ("close the message", "close the papers", "close the laptop"))):
            raise RuntimeError(f"{patient_id}: task-closure plan is missing")
    if patient_id == "pt_dfe28b81b9abaa5e" and visit_id == 2:
        contribution_text = " ".join(
            by_key[key]["doctor"] for key in ("permission", "provide_elicit", "patient_response")
        ).casefold()
        if any(term in contribution_text for term in ("try a written log", "use a written log", "keep a written log", "start a written log")):
            raise RuntimeError(f"{patient_id}: rejected written log was reintroduced")
        if not ("after lunch" in whole and "first break" in whole and "desk" in whole):
            raise RuntimeError(f"{patient_id}: middle-of-day setting stayed abstract")
    if patient_id == "pt_f77831e5bc949a30" and visit_id == 2:
        if any(term in plan_text for term in ("wait ten minutes", "ten-minute wait", "monitor the urge")):
            raise RuntimeError(f"{patient_id}: burdensome stationary monitoring survived revision")
        if not ("keep moving" in plan_text and any(term in plan_text for term in ("arrive", "arrival"))):
            raise RuntimeError(f"{patient_id}: successful no-vaping result was not preserved in the revision")
    value["multi_agent_validation"] = {
        "method": "patient_led_mi_with_strategy_reset",
        "patient_average_words": round(average, 2),
        "short_patient_replies": sum(count <= 22 for count in patient_counts),
        "selected_plan_count": profile["selected_plan_count"],
        "difficulty": profile["difficulty"],
        "primary_mechanism": profile["treatment_match_contract"]["primary_mechanism"],
        "action_family": profile["active_plan"]["action_family"],
        "treatment_match_gate_passed": True,
        "medication_dialogue_absent": True,
        "product_menu_absent": True,
    }
    return value


def render(value: dict[str, Any]) -> str:
    lines = [f"# {value['patient_id']} — Visit {value['visit_id']}", ""]
    for index, row in enumerate(value["pairs"], 1):
        lines.extend([f"## Exchange {index}", "", f"**Doctor:** {row['doctor']}", "", f"**Patient:** {row['patient']}", ""])
    lines.extend(["## Close", "", f"**Doctor:** {value['doctor_close']}", "", f"**Patient:** {value['patient_close']}", ""])
    return "\n".join(lines)


def generate_visit(client: Any, *, patient_root: Path, profile: dict[str, Any], visit_id: int,
                   prior_final: dict[str, Any] | None, prior_memory: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    output = patient_root / f"visit_{visit_id}"
    output.mkdir(parents=True, exist_ok=True)
    calls = output / "calls"
    calls.mkdir(parents=True, exist_ok=True)
    keys = visit_keys(profile["difficulty"], visit_id, profile["patient_id"])
    stages = dict(V1_STAGES if visit_id == 1 else V2_STAGES)
    for key in keys:
        stages.setdefault(key, "planning")
    goals = DOCTOR_GOALS_V1 if visit_id == 1 else DOCTOR_GOALS_V2
    if visit_id == 2:
        if prior_memory is None:
            raise RuntimeError(f"{profile['patient_id']}: Visit 2 missing Visit 1 memory")
        validate_prior_memory(prior_memory, profile)
    spoken_profile = project_profile_for_visit(profile, visit_id)
    doctor_context = project_doctor_context(profile, visit_id)
    beats = spoken_profile["patient_beats"]
    interval = spoken_profile.get("visit2_interval", {})
    util.write_json(output / "adapted_profile.frozen.json", spoken_profile)
    util.write_json(output / "visit_scoped_profile_projection.frozen.json", spoken_profile)
    if interval:
        util.write_json(output / "interval.frozen.json", interval)
    if prior_final is not None:
        util.write_json(output / "visit_1.final.frozen.json", prior_final)
    if prior_memory is not None:
        util.write_json(output / "visit_1.memory.frozen.json", prior_memory)
    pairs: list[dict[str, Any]] = []
    rolling: dict[str, Any] = {"prior_final_memory": prior_memory or {}, "current_visit": []}
    last_memory_index = 0
    previous_stage = "start"
    for index, key in enumerate(keys, 1):
        stage = stages[key]
        if stage in {"formulation", "planning", "joint_choice"} and stage != previous_stage and pairs:
            rolling = rolling_update(
                client, output=output, visit_id=visit_id, pairs=pairs, prior=rolling,
                start=last_memory_index, reason=f"before_{stage}",
            )
            last_memory_index = len(pairs)
        exchange_id = f"v{visit_id}_e{index:02d}"
        exact_wording: dict[str, str] = {}
        if key == "current_amount":
            exact_wording = {
                "doctor": final_current_amount_question(profile),
                "patient": profile["current_amount_answer"],
            }
        elif key == "most_reluctant":
            exact_wording = {"doctor": most_reluctant_question(profile)}
        doctor_raw = call_json(
            client, output=output, path=calls / f"{exchange_id}_doctor.json",
            model=LUNA, system=DOCTOR_SYSTEM,
            payload={
                "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
                "difficulty": profile["difficulty"], "visit_id": visit_id,
                "exchange_id": exchange_id, "controller_key": key, "stage": stage,
                "controller_goal": goals[key], "exact_wording_if_any": exact_wording.get("doctor"),
                "doctor_visible_context": doctor_context,
                "treatment_match_contract": (
                    profile["treatment_match_contract"]
                    if stage in {"planning", "joint_choice"}
                    else {}
                ),
                "prior_memory": prior_memory or {}, "rolling_memory": rolling,
                "recent_dialogue": compact(pairs),
            },
            role=f"doctor_agent_v{visit_id}_{exchange_id}", effort="low" if stage == "assessment" else "medium",
        )
        doctor = doctor_raw.get("doctor")
        if not isinstance(doctor, str) or not doctor.strip():
            raise RuntimeError(f"{profile['patient_id']} {exchange_id}: invalid Doctor")
        doctor = doctor.strip()
        assert_clean(doctor, f"{profile['patient_id']} {exchange_id} Doctor")
        patient_raw = call_json(
            client, output=output, path=calls / f"{exchange_id}_patient.json",
            model=LUNA, system=PATIENT_SYSTEM,
            payload={
                "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
                "difficulty": profile["difficulty"], "visit_id": visit_id,
                "exchange_id": exchange_id, "controller_key": key, "stage": stage,
                "private_adapted_profile": spoken_profile, "private_interval": interval,
                "private_beat": beats[key], "exact_wording_if_any": exact_wording.get("patient"),
                "prior_memory": prior_memory or {}, "rolling_memory": rolling,
                "recent_dialogue": compact(pairs), "doctor_just_said": doctor,
            },
            role=f"patient_agent_v{visit_id}_{exchange_id}", effort="low",
        )
        patient = patient_raw.get("patient")
        if not isinstance(patient, str) or not patient.strip():
            raise RuntimeError(f"{profile['patient_id']} {exchange_id}: invalid Patient")
        patient = patient.strip()
        assert_clean(patient, f"{profile['patient_id']} {exchange_id} Patient")
        if len(patient.split()) > 90:
            raise RuntimeError(f"{profile['patient_id']} {exchange_id}: Patient too long")
        pairs.append({
            "exchange_id": exchange_id, "controller_key": key, "stage": stage,
            "doctor": doctor, "patient": patient,
        })
        util.write_json(patient_root / "patient_progress.json", {
            "status": "running", "visit_id": visit_id, "completed_exchanges": len(pairs),
            "target_exchange_count": None, "current_stage": stage, "automatic_retry": False,
        })
        previous_stage = stage
    if len(pairs) > last_memory_index:
        rolling = rolling_update(
            client, output=output, visit_id=visit_id, pairs=pairs, prior=rolling,
            start=last_memory_index, reason="content_complete",
        )
    doctor_close_raw = call_json(
        client, output=output, path=calls / "visit_close_doctor.json", model=LUNA,
        system=DOCTOR_SYSTEM,
        payload={
            "patient_id": profile["patient_id"], "visit_id": visit_id,
            "controller_goal": "Close warmly in two or three sentences. Do not repeat the full plan; name the Patient's agency and the next review.",
            "doctor_visible_context": doctor_context, "prior_memory": prior_memory or {},
            "rolling_memory": rolling, "recent_dialogue": compact(pairs),
        },
        role=f"doctor_agent_v{visit_id}_close", effort="low",
    )
    doctor_close = doctor_close_raw.get("doctor")
    patient_close_raw = call_json(
        client, output=output, path=calls / "visit_close_patient.json", model=LUNA,
        system=PATIENT_SYSTEM,
        payload={
            "patient_id": profile["patient_id"], "visit_id": visit_id,
            "private_beat": {"content": "Close in one or two ordinary sentences with one honest uncertainty.", "length_hint": "brief"},
            "private_adapted_profile": spoken_profile, "rolling_memory": rolling,
            "doctor_just_said": doctor_close, "recent_dialogue": compact(pairs),
        },
        role=f"patient_agent_v{visit_id}_close", effort="low",
    )
    patient_close = patient_close_raw.get("patient")
    if not all(isinstance(text, str) and text.strip() for text in (doctor_close, patient_close)):
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: invalid close")
    raw_visit = {
        "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
        "difficulty": profile["difficulty"], "visit_id": visit_id,
        "pairs": pairs, "doctor_close": doctor_close.strip(), "patient_close": patient_close.strip(),
    }
    util.write_json(output / f"visit_{visit_id}.multi_agent_raw.final.json", raw_visit)
    sol_raw = call_json(
        client, output=output, path=calls / f"sol_visit_{visit_id}.json", model=SOL,
        system=SOL_SYSTEM,
        payload={
            "adapted_profile": spoken_profile, "source_visit": raw_visit,
            "exact_current_amount_question": final_current_amount_question(profile),
            "exact_current_amount_answer": profile["current_amount_answer"],
            "structure": [[row["exchange_id"], row["controller_key"], row["stage"]] for row in pairs],
        },
        role=f"sol_visit_{visit_id}_natural_mi_rephrase", effort="high",
    )
    correction_instruction = SOL_CORRECTION_INSTRUCTIONS.get((profile["patient_id"], visit_id))
    if correction_instruction:
        sol_raw = call_json(
            client, output=output,
            path=calls / f"sol_visit_{visit_id}.corrected_v8.json", model=SOL,
            system=SOL_CORRECTION_SYSTEM,
            payload={
                "rejected_rephrase": util.unwrap_visit(sol_raw),
                "source_multi_agent_visit": raw_visit,
                "visit_scoped_profile": spoken_profile,
                "correction_instruction": correction_instruction,
                "structure": [
                    [row["exchange_id"], row["controller_key"], row["stage"]]
                    for row in pairs
                ],
            },
            role=f"sol_visit_{visit_id}_targeted_correction_v8", effort="high",
        )
    sol_value = normalize_sol_surface(util.unwrap_visit(sol_raw), profile, visit_id)
    sol_value, validation_source, validation_keys = normalize_visit_structure(
        sol_value, raw_visit, keys, visit_id,
    )
    final = validate_final(sol_value, validation_source, profile, visit_id, validation_keys)
    util.write_json(output / f"visit_{visit_id}.final.json", final)
    (output / f"visit_{visit_id}.md").write_text(render(final), encoding="utf-8")
    memory_raw = call_json(
        client, output=output, path=calls / f"luna_postfinal_memory_v{visit_id}.json",
        model=LUNA, system=FINAL_MEMORY_SYSTEM,
        payload={
            "patient_id": profile["patient_id"], "profile_id": profile["profile_id"],
            "visit_id": visit_id, "adapted_profile": spoken_profile,
            "prior_memory": prior_memory or {}, "final_visit": final,
        },
        role=f"luna_postfinal_memory_v{visit_id}", effort="high",
    )
    memory_raw = remove_forbidden_absence_meta(memory_raw)
    memory_raw["patient_id"] = profile["patient_id"]
    memory_raw["profile_id"] = profile["profile_id"]
    memory_raw["through_visit_id"] = visit_id
    memory_raw["schema_version"] = "chatthero.batch10.mi_memory.v4"
    memory_raw["attempt_results"] = expected_attempt_results(profile, visit_id)
    memory_raw["rejected_directions"] = copy.deepcopy(profile["rejected_directions"])
    memory_raw["durable_rejection_boundaries"] = [
        {
            "direction": direction,
            "status": "rejected_in_visit_1",
            "may_reintroduce_only_if_patient_reopens": True,
        }
        for direction in profile["rejected_directions"]
    ]
    memory_raw["attempt_reporting_scope"] = "representative_events_not_total_attempt_count"
    if visit_id == 1:
        memory_raw["final_plan_snapshot"] = build_final_plan_snapshot(final, profile)
    else:
        memory_raw["final_plan_snapshot"] = copy.deepcopy(
            (prior_memory or {}).get("final_plan_snapshot")
        )
    memory_raw["temporal_boundary"] = f"facts_available_through_visit_{visit_id}_only"
    if visit_id == 1:
        memory_raw["contexts"] = [
            {
                "controller_key": row["controller_key"],
                "patient_statement": row["patient"],
            }
            for row in final["pairs"]
            if row["controller_key"] in {"context_1", "context_2"}
        ]
    else:
        memory_raw["contexts"] = copy.deepcopy((prior_memory or {}).get("contexts", []))
    memory_raw[f"source_visit_{visit_id}_final_sha256"] = util.sha(final)
    active = memory_raw.get("active_plans")
    if not isinstance(active, list) or len(active) != 1:
        raise RuntimeError(f"{profile['patient_id']} v{visit_id}: memory active plan mismatch")
    if visit_id == 1:
        validate_prior_memory(memory_raw, profile)
    assert_clean(util.canonical(memory_raw), f"{profile['patient_id']} memory")
    util.write_json(output / f"visit_{visit_id}.memory.json", memory_raw)
    util.write_json(output / "visit_status.json", {
        "status": "complete", "visit_id": visit_id, "exchange_count": len(final["pairs"]),
        "final_sha256": util.sha(final), "memory_sha256": util.sha(memory_raw), "automatic_retry": False,
    })
    return final, memory_raw


def sample_patients() -> list[str]:
    pool = sorted(path.name for path in POOL_ROOT.iterdir() if path.is_dir() and path.name.startswith("pt_"))
    if len(pool) != 30:
        raise RuntimeError(f"expected 30-patient pool, found {len(pool)}")
    return random.Random(SEED).sample(pool, SAMPLE_SIZE)


def cohort_assignment(patient_id: str) -> tuple[str, str, str]:
    ordered = sorted(sample_patients())
    index = ordered.index(patient_id)
    result_classification = V2_RESULT_CYCLE[index % len(V2_RESULT_CYCLE)]
    response_style = V2_RESPONSE_CYCLE[index % len(V2_RESPONSE_CYCLE)]
    if result_classification == "effective_and_acceptable":
        response_style = "accept"
    elif result_classification == "implementation_failure" and response_style == "reject":
        response_style = "modify"
    elif result_classification == "mechanism_failure" and index == 5:
        response_style = "reject"
    return (
        response_style,
        V2_REPORTING_CYCLE[index % len(V2_REPORTING_CYCLE)],
        result_classification,
    )


def run_patient(api_key: str, patient_id: str) -> dict[str, Any]:
    from openai import OpenAI

    patient_root = OUTPUT_ROOT / patient_id
    patient_root.mkdir(parents=True, exist_ok=True)
    source_path = POOL_ROOT / patient_id / "profile_enrichment.frozen.json"
    source = load_json(source_path)
    progress = load_json(POOL_ROOT / patient_id / "source_provenance" / "patient_progress.json")
    source_difficulty = progress.get("difficulty")
    if source_difficulty not in {"easy", "medium", "hard"}:
        raise RuntimeError(f"{patient_id}: frozen source difficulty missing")
    response_style, reporting_style, result_classification = cohort_assignment(patient_id)
    history_route, history_archetype, history_position = history_assignment(patient_id)
    required_v1_keys = visit_keys(source_difficulty, 1, patient_id)
    required_v2_keys = visit_keys(source_difficulty, 2, patient_id)
    allow_self_added_action = False
    util.write_json(patient_root / "source_profile_enrichment.frozen.json", source)
    util.write_json(patient_root / "source_difficulty.frozen.json", {
        "patient_id": patient_id, "difficulty": source_difficulty,
        "source": str(POOL_ROOT / patient_id / "source_provenance" / "patient_progress.json"),
    })
    client = OpenAI(api_key=api_key, timeout=900, max_retries=0)
    try:
        match_raw = call_json(
            client, output=patient_root,
            path=patient_root / "calls" / "luna_treatment_matcher.json",
            model=LUNA, system=TREATMENT_MATCHER_SYSTEM,
            payload={
                "patient_id": patient_id,
                "profile_id": patient_id,
                "source_profile_enrichment": source["content"],
                "mechanism_action_families": MECHANISM_ACTION_FAMILIES,
                "restricted_default_objects": list(RESTRICTED_DEFAULT_OBJECTS),
            },
            role="luna_treatment_matcher", effort="high",
        )
        treatment_match_contract = validate_treatment_match_contract(
            match_raw, patient_id=patient_id, source_content=source["content"],
        )
        util.write_json(
            patient_root / "treatment_match_contract.frozen.json",
            treatment_match_contract,
        )
        adapted_raw = call_json(
            client, output=patient_root,
            path=patient_root / "calls" / "luna_mi_profile_adapter.json",
            model=LUNA, system=PROFILE_ADAPTER_SYSTEM,
            payload={
                "patient_id": patient_id, "profile_id": patient_id,
                "source_profile_enrichment": source["content"],
                "required_difficulty": source_difficulty,
                "required_v2_response_style": response_style,
                "required_v2_reporting_style": reporting_style,
                "required_v2_result_classification": result_classification,
                "required_history_route": history_route,
                "required_history_archetype": history_archetype,
                "required_history_position": history_position,
                "allow_self_added_action": allow_self_added_action,
                "patient_specific_requirements": CASE_REQUIREMENTS.get(patient_id, ""),
                "treatment_match_contract": treatment_match_contract,
                "required_v1_keys": list(required_v1_keys), "required_v2_keys": list(required_v2_keys),
                "seed": SEED,
            },
            role="luna_mi_profile_adapter", effort="high",
        )
        correction_instruction = PROFILE_CORRECTION_INSTRUCTIONS.get(patient_id)
        if correction_instruction:
            adapted_raw = call_json(
                client, output=patient_root,
                path=patient_root / "calls" / "luna_mi_profile_adapter.corrected_v8.json",
                model=LUNA, system=PROFILE_CORRECTION_SYSTEM,
                payload={
                    "rejected_adapter": adapted_raw,
                    "correction_instruction": correction_instruction,
                    "frozen_treatment_match_contract": treatment_match_contract,
                    "patient_specific_requirements": CASE_REQUIREMENTS.get(patient_id, ""),
                    "required_v1_keys": list(required_v1_keys),
                    "required_v2_keys": list(required_v2_keys),
                },
                role="luna_mi_profile_adapter_correction_v8", effort="high",
            )
        profile = normalize_profile_surface(
            adapted_raw, source_difficulty, patient_id, response_style,
            reporting_style, result_classification, history_route,
            history_archetype, history_position, allow_self_added_action,
            treatment_match_contract,
        )
        result_classification = profile["visit2_result_classification"]
        profile = validate_profile(
            profile, patient_id, source_difficulty, response_style,
            reporting_style, result_classification, required_v1_keys, required_v2_keys,
        )
        util.write_json(patient_root / "mi_profile.visit1.frozen.json", profile)
        visit1, memory1 = generate_visit(
            client, patient_root=patient_root, profile=profile, visit_id=1,
            prior_final=None, prior_memory=None,
        )
        profile = adapt_visit2_profile(
            client, patient_root=patient_root, profile=profile, visit1=visit1,
            memory1=memory1, response_style=response_style, reporting_style=reporting_style,
            result_classification=result_classification,
        )
        util.write_json(patient_root / "mi_profile.frozen.json", profile)
        visit2, memory2 = generate_visit(
            client, patient_root=patient_root, profile=profile, visit_id=2,
            prior_final=visit1, prior_memory=memory1,
        )
        call_count = sum(
            sum(1 for _ in log_path.open(encoding="utf-8"))
            for log_path in (
                patient_root / "calls.jsonl",
                patient_root / "visit_1" / "calls.jsonl",
                patient_root / "visit_2" / "calls.jsonl",
            )
        )
        result = {
            "patient_id": patient_id, "status": "complete", "difficulty": profile["difficulty"],
            "ordinary_product_wording": profile["ordinary_product_wording"],
            "visit_1_exchanges": len(visit1["pairs"]), "visit_2_exchanges": len(visit2["pairs"]),
            "visit2_result_classification": profile["visit2_result_classification"],
            "primary_mechanism": profile["treatment_match_contract"]["primary_mechanism"],
            "action_family": profile["active_plan"]["action_family"],
            "new_api_calls": call_count, "automatic_retry": False,
        }
        util.write_json(patient_root / "patient_status.json", result)
        (patient_root / "index.md").write_text(
            f"# {patient_id}\n\n- [Visit 1](visit_1/visit_1.md)\n- [Visit 2](visit_2/visit_2.md)\n",
            encoding="utf-8",
        )
        return result
    finally:
        client.close()


def build_index(results: list[dict[str, Any]]) -> None:
    lines = ["# Random 20-patient MI preview — Visit 1 and Visit 2", "", f"Random seed: `{SEED}`", ""]
    for result in sorted(results, key=lambda row: row["patient_id"]):
        patient_id = result["patient_id"]
        lines.extend([
            f"## {patient_id}", "",
            f"- Difficulty: `{result.get('difficulty', 'unknown')}`",
            f"- Product wording: `{result.get('ordinary_product_wording', 'unknown')}`",
            f"- Primary mechanism: `{result.get('primary_mechanism', 'unknown')}`",
            f"- Action family: `{result.get('action_family', 'unknown')}`",
            f"- [Visit 1]({patient_id}/visit_1/visit_1.md)",
            f"- [Visit 2]({patient_id}/visit_2/visit_2.md)", "",
        ])
    (OUTPUT_ROOT / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    key = os.environ.pop("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY missing")
    sampled = sample_patients()
    sampled_difficulties = {
        patient_id: load_json(
            POOL_ROOT / patient_id / "source_provenance" / "patient_progress.json"
        )["difficulty"]
        for patient_id in sampled
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    util.write_json(OUTPUT_ROOT / "sample_manifest.json", {
        "schema_version": "chatthero.random20.mi_v1_v2.v8", "seed": SEED,
        "pool_root": str(POOL_ROOT), "pool_size": 30, "sample_size": SAMPLE_SIZE,
        "sampled_patient_ids": sampled, "max_workers": MAX_WORKERS,
        "source_difficulties": sampled_difficulties,
        "sampling_frame": "random_20_from_full_30_patient_pool",
        "history_routes": {
            patient_id: {
                "route": history_assignment(patient_id)[0],
                "archetype": history_assignment(patient_id)[1],
                "position": history_assignment(patient_id)[2],
            }
            for patient_id in sampled
        },
        "visit2_reporting_rule": "representative_events_not_total_attempt_count",
        "visit2_result_classifications": {
            patient_id: cohort_assignment(patient_id)[2] for patient_id in sampled
        },
        "automatic_retry": False,
    })
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_patient, key, patient_id): patient_id for patient_id in sampled}
        for future in as_completed(futures):
            patient_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"COMPLETE {patient_id}", flush=True)
            except Exception as exc:
                failures.append({"patient_id": patient_id, "error_type": type(exc).__name__, "error": str(exc)})
                print(f"FAILED {patient_id}: {type(exc).__name__}: {exc}", flush=True)
            with lock:
                util.write_json(OUTPUT_ROOT / "batch_progress.json", {
                    "sample_size": SAMPLE_SIZE, "complete_count": len(results), "failed_count": len(failures),
                    "pending_count": SAMPLE_SIZE - len(results) - len(failures),
                    "complete_patient_ids": sorted(row["patient_id"] for row in results),
                    "failures": failures, "automatic_retry": False,
                })
    build_index(results + [{"patient_id": row["patient_id"], "status": "failed"} for row in failures])
    util.write_json(OUTPUT_ROOT / "batch_status.json", {
        "status": "complete" if not failures else "partial_failure",
        "sample_size": SAMPLE_SIZE, "complete_count": len(results), "failed_count": len(failures),
        "results": sorted(results, key=lambda row: row["patient_id"]),
        "failures": failures, "automatic_retry": False,
    })
    print((OUTPUT_ROOT / "index.md").resolve(), flush=True)
    return 0 if not failures else 4


if __name__ == "__main__":
    raise SystemExit(main())
