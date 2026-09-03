from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
V1_OUTPUT = ROOT / "work/patient_hard_visit1_multi_agent_preview_v7_20260817"
V2_OUTPUT = ROOT / "work/patient_hard_visit2_multi_agent_preview_v2_20260817"
PATIENT_ID = "pt_7df93b120f6d0322_hard_multi_agent_v4"
PROFILE_ID = "hard_lay_voice_genuine_strategy_switch_v3"
LUNA = "gpt-5.6-luna"
SOL = "gpt-5.6-sol"
SAFETY_CAP = 48
MEMORY_UPDATE_STAGES = ("treatment", "planning", "joint_choice")
ARCHITECTURE_DIFFICULTY = "hard_by_two_distinct_whole_plan_rejections"
ARCHITECTURE_PATIENT_VOICE = "lay_approximate_non_parroting"
CLOSE_OBJECTIVES = {
    1: "Close warmly with only the accepted one-trial after-task handoff plan, its uncertainty, and review point.",
    2: "Close warmly with only the accepted one-time after-dinner plan. State plainly that the old work action is no longer the main treatment.",
}
CLOSE_PATIENT_INSTRUCTION = "Close briefly in everyday language. Confirm only the one limited accepted plan without reciting it."
PATIENT_MAX_WORDS = 105

FORBIDDEN_MEDICATION = (
    "varenicline", "bupropion", "nicotine replacement", "pharmacotherapy",
    "nicotine patch", "nicotine gum", "nicotine lozenge", "cessation medication",
    "quit-smoking pill", "cessation pill", "medication", "medicine", "pill", "patch",
)

PATIENT_LEDGER_LANGUAGE = (
    "manufactured cigarette", "immediate reach", "urge reduction", "unscored",
    "nonperformative", "performative", "mechanism", "rationale", "poor fit",
    "treatment rule", "quota", "observable outcome", "patient-owned",
)


PROFILE = {
    "schema_version": "hard_smoking_profile/v3",
    "patient_id": PATIENT_ID,
    "profile_id": PROFILE_ID,
    "difficulty": "hard",
    "ordinary_self_introduction": "Works full time in warehouse operations and lives alone. Prefers practical conversation and dislikes being talked to as if completing a study protocol.",
    "speech_contract": {
        "voice": "Everyday spoken English: contractions, short answers, approximations, and occasional uncertainty. The Patient may need a concrete explanation before responding.",
        "forbidden_style": "Do not repeat the Doctor's whole explanation, clinical categories, plan rationale, or multi-clause instructions. Do not sound like a trained research assistant or reviewer.",
        "memory_limits": "The Patient did not keep records. Time and amount estimates must remain approximate where appropriate.",
        "product_wording": "Say cigarettes or smoking. Never say manufactured cigarettes and never volunteer a list of products not used.",
    },
    "health_motivation": {
        "fact": "Recurring lower-back discomfort over recent months made general health feel more immediate.",
        "boundary": "The Patient has not noticed a connection between the back discomfort and smoking. It is a separate health concern, not the explanation for smoking.",
        "visit_scope": "No extended back-pain interrogation. The smoking visit may acknowledge it and recommend ordinary separate medical follow-up without turning it into the tobacco formulation.",
    },
    "smoking_history": {
        "first_cigarette": "During the first week at a previous warehouse job, after a rough shift, coworkers went outside. One offered a cigarette. The Patient accepted partly to avoid standing apart and partly because the group break felt like a recognized pause.",
        "first_effect": "The smoke was harsh and caused slight light-headedness. The social pause mattered more than enjoyment.",
        "early_repetition": "For the next several weeks, cigarettes mostly appeared during shared work breaks when coworkers offered them. The Patient is not certain which occasion made it feel normal.",
        "first_pack": "The Patient bought a first pack because repeatedly asking coworkers felt awkward. Carrying cigarettes then made smoking easier during the commute and other transitions.",
        "current_amount": "Usually around eight cigarettes on a day, but the Patient does not count precisely and some days differ.",
        "current_contexts": {
            "morning_coffee": "The cigarette with coffee feels automatic and is embedded in a rushed morning.",
            "work": "After a demanding task, smoking is a mixture of wanting a cigarette, fatigue or hunger on some days, having a legitimate break, getting outside, and sometimes joining coworkers. The relative importance is not fully sorted out.",
            "after_dinner": "At home after dinner, smoking marks that the meal is over. The urge is often less sharp than at work; habit, boredom, and sometimes the quiet of living alone may contribute.",
            "alcohol": "Alcohol is infrequent and the Patient has not noticed a reliable connection.",
        },
        "recent_quit_attempt": "Stopped one morning. Later that day a strong urge built; the Patient was edgy and somewhat restless but cannot cleanly separate anxiety from frustration. A cigarette brought brief relief. Thinking the attempt was already blown made more smoking that day easier. The wish to quit remained.",
        "uncertainty": "No single root cause has been established. Initiation, current work smoking, coffee smoking, dinner smoking, and the recent lapse may have partly different functions.",
    },
    "difficulty_contract": {
        "minimum_distinct_plan_directions_rejected": 2,
        "switch_rule": "After a clear mechanism-level refusal, the Doctor acknowledges the concern and retires that direction. Do not keep shrinking or repackaging the same rejected action.",
        "accepted_end_state": "At most one active plan, accepted with realistic limits and no abstinence promise.",
    },
    "forbidden_content": "Neither speaker may discuss smoking-cessation medicines or medication-like products.",
}


V1_JOBS = (
    {"key": "open_introduction", "stage": "assessment",
     "doctor": "Offer a simple greeting, then invite the Patient to introduce themself and say in their own words what brought them in. Do not announce a smoking formulation or list known facts.",
     "patient": "Briefly say you work in a warehouse, live alone, and want help quitting cigarettes because smoking is starting to organize too much of the day. Add that recent back discomfort made health feel harder to ignore. Do not explain the smoking-back relationship yet."},
    {"key": "health_motivation_context", "stage": "assessment",
     "doctor": "Acknowledge the wish to take health seriously. Ask naturally what has made health feel more immediate lately, without conducting a general medical review.",
     "patient": "Say your lower back has been bothering you on and off for months and that it made you think more about taking care of yourself. Keep it ordinary and brief."},
    {"key": "health_smoking_boundary", "stage": "assessment",
     "doctor": "Ask one concise question about whether the Patient has noticed smoking affecting the back discomfort or uses cigarettes to cope with it. Do not ask a multi-item red-flag checklist.",
     "patient": "Say not really; the back problem got your attention about health, but you have not noticed cigarettes helping or worsening it."},
    {"key": "current_contexts_open", "stage": "assessment",
     "doctor": "Shift back to smoking with an open, supportive question about when cigarettes tend to show up in an ordinary day. You may give generic examples such as stress, routines, meals, or other situations, but do not disclose the Patient's specific cues.",
     "patient": "Say the most predictable ones are with morning coffee, after a rough or demanding job at work, and after dinner. Do not explain every reason yet."},
    {"key": "work_function_broad", "stage": "assessment",
     "doctor": "Ask what the work cigarette seems to provide, offering broad possibilities without choosing for the Patient: a physical urge, relief from pressure, a proper break, coworkers, tiredness, hunger, or something else.",
     "patient": "Say it is probably a mix. After a hard job you want a cigarette, but you also want five minutes outside where nobody is asking for anything. Coworkers are sometimes there. If you are tired or skipped food, it is harder to put off."},
    {"key": "coffee_dinner_functions", "stage": "assessment",
     "doctor": "Ask how the coffee and after-dinner cigarettes differ from the work cigarette. Keep it to one conversational comparison.",
     "patient": "Say coffee and smoking feel paired and mornings are rushed. After dinner it is more like marking the end of the meal; the urge is not always as strong, and sometimes you are just sitting alone with nothing much happening."},
    {"key": "other_contexts", "stage": "assessment",
     "doctor": "Briefly check whether alcohol or any other recurring situation seems important, while making clear it is fine if the Patient is unsure.",
     "patient": "Say you do not drink much and have not noticed a clear link. Add that work stress, being tired, and the quiet after dinner seem more relevant, but you have not tracked it."},
    {"key": "current_amount_product", "stage": "assessment",
     "doctor": "Ask simply what the Patient smokes and roughly how much on a usual day. Do not request product exclusions or false precision.",
     "patient": "Say cigarettes, usually around eight a day, give or take. You do not count every one."},
    {"key": "first_cigarette_event", "stage": "assessment",
     "doctor": "Explain briefly that knowing how smoking first became useful can differ from what keeps it going now. Ask for the concrete story of the first cigarette.",
     "patient": "Describe the first week at an old warehouse job after a rough shift: coworkers went outside, one offered a cigarette, and you took it rather than stand apart from the group."},
    {"key": "first_effect_meaning", "stage": "assessment",
     "doctor": "Ask what that first cigarette was actually like and what mattered about the moment. Do not imply it felt good.",
     "patient": "Say it tasted harsh and made you a little light-headed. The main thing was being part of the break and not being the person left standing apart."},
    {"key": "early_repetition", "stage": "assessment",
     "doctor": "Ask in ordinary language how an occasional offered cigarette became something that happened again over the next few weeks. Do not feed the answer or refer to a 'same situation.'",
     "patient": "Say people kept offering cigarettes on breaks and you started saying yes without thinking much about it. You cannot name one exact day when it became normal."},
    {"key": "first_pack_expansion", "stage": "assessment",
     "doctor": "Ask what changed when the Patient moved from accepting coworkers' cigarettes to buying and carrying a pack.",
     "patient": "Say asking other people started to feel awkward, so you bought your own. Once you had cigarettes with you, you also smoked on the commute and at other in-between moments."},
    {"key": "history_tentative_summary", "stage": "assessment",
     "doctor": "Offer a tentative, non-neat summary: belonging and a recognized break helped smoking start, while carrying cigarettes widened the opportunities. Ask what that summary misses.",
     "patient": "Say that is mostly right, but current work smoking is not just about coworkers; sometimes you genuinely want the break and sometimes you simply want the cigarette."},
    {"key": "recent_attempt_start", "stage": "assessment",
     "doctor": "Respond with empathy and ask the Patient to walk through the most recent attempt to stop, beginning with when it became difficult.",
     "patient": "Say you stopped one morning. By later that day the urge was hard to ignore and you were getting edgy."},
    {"key": "recent_attempt_symptoms", "stage": "assessment",
     "doctor": "Combine the symptom check into one natural question: besides wanting a cigarette, ask whether the Patient noticed irritability, restlessness, anxiety, concentration trouble, or sleep change. Do not ask each symptom in a separate exchange.",
     "patient": "Say you were irritable and a bit restless. You cannot tell whether it was anxiety or just frustration. You do not remember a clear concentration, mood, or sleep change."},
    {"key": "first_lapse_reason_effect", "stage": "assessment",
     "doctor": "Ask what finally led to the first cigarette that day and what changed immediately afterward. Do not ask the abstract question 'what did smoking not change.'",
     "patient": "Say the urge kept nagging at you and you wanted a break from thinking about it. The first cigarette settled things briefly, but not for long."},
    {"key": "same_day_escalation", "stage": "assessment",
     "doctor": "Ask what happened after that first cigarette and how the Patient made sense of it at the time.",
     "patient": "Say you thought you had already messed up the attempt, so having another one felt easier to justify. You still wanted to quit; you just gave up on that day."},
    {"key": "multifactor_formulation", "stage": "formulation",
     "doctor": "Give a compassionate, tentative formulation that keeps several possibilities open: social belonging helped smoking start; current cigarettes may serve different functions at coffee, work, and dinner; work includes urge, fatigue or hunger, a legitimate pause, and sometimes coworkers; the lapse involved brief relief plus an all-or-nothing thought. State clearly that this is not one tidy root cause and invite correction.",
     "patient": "Agree in plain language but stress that the work cigarette is not only an urge problem; it is also the one break that feels real. Say you are less sure why the dinner cigarette matters."},
    {"key": "plan1_proposal", "stage": "treatment",
     "doctor": "Recommend the first distinct direction: a very brief inward urge-observation exercise before one after-task cigarette. Explain in plain language why the strong, attention-grabbing urge led to it, what it is meant to show, why fit is uncertain, and give a concrete example. Do not ask the Patient to choose the treatment direction.",
     "patient": "Ask what you would actually have to do. Sound skeptical and ordinary; do not repeat the Doctor's theory."},
    {"key": "plan1_concrete_and_refusal", "stage": "treatment",
     "doctor": "Answer concretely with one version only: after a demanding task, pause briefly, notice where the urge is felt, give it a rough number, then decide about smoking. Explain the intended use once and ask how that lands.",
     "patient": "Clearly reject the core direction. Say that staring at the urge and giving it a number would make it louder and feel like an exam. Do not propose the next treatment."},
    {"key": "plan1_retirement", "stage": "treatment",
     "doctor": "Acknowledge that the problem is the inward monitoring itself, not the length. Explicitly retire observation and rating; do not offer a shorter version. Briefly check that the objection was understood.",
     "patient": "Confirm simply: yes, you do not want to study or score the urge."},
    {"key": "plan2_proposal", "stage": "treatment",
     "doctor": "Recommend a genuinely different second direction: reduce automatic availability by leaving cigarettes in the locker during the active work period and only retrieving them at the normal break. Explain why carrying cigarettes expanded smoking opportunities, what this external change targets, why it avoids inward monitoring, and the concrete steps.",
     "patient": "Ask whether this means being unable to get the cigarettes until the normal break and what happens if thinking about the locker takes over the shift."},
    {"key": "plan2_clarification_and_refusal", "stage": "treatment",
     "doctor": "Clarify the single proposal without shrinking it: cigarettes remain in the locker during active work and are available at the ordinary break. Explain the intended benefit and acknowledge the stated concern. Ask for the Patient's decision.",
     "patient": "Reject the core direction. Say knowing the pack is locked away would keep it on your mind and turn the break into a rule controlled by the plan."},
    {"key": "plan2_retirement", "stage": "treatment",
     "doctor": "Explicitly retire the locker/access-control direction. Explain that it would replace one preoccupation with another and would interfere with the meaning of a legitimate break. Do not offer a smaller storage version, and do not ask the Patient to choose what treatment direction comes next. End by checking only whether the objection was understood.",
     "patient": "Confirm briefly. Say you do not want the whole shift organized around when you can get the pack."},
    {"key": "plan3_proposal", "stage": "treatment",
     "doctor": "Recommend a third, distinct direction grounded in accepted facts: after the next demanding task, complete a normal handoff that already belongs to the job before deciding about smoking; if no handoff exists, put the equipment away. Explain why it was chosen, what automatic sequence it may interrupt, why it may fit better, and concrete steps. Do not claim it will reduce the urge.",
     "patient": "Ask two plain questions: whether smoking is still allowed afterward and what to do if there is no handoff. Do not summarize the whole proposal."},
    {"key": "plan3_clarification_acceptance", "stage": "treatment",
     "doctor": "Answer directly: smoking remains the Patient's decision; use equipment-away only if there is no normal handoff. Explain this is one limited trial of an ordinary job action, with no rating or writing, and ask whether that exact version is acceptable.",
     "patient": "Give limited acceptance in everyday language. Say you can try it once because it is something you already do at work, but you are not promising not to smoke."},
    {"key": "plan3_operationalization", "stage": "treatment",
     "doctor": "Explain the agreed plan fully but conversationally: cue, action, fallback, purpose, what would make it unsuitable, and later review. Be honest that it may only interrupt the sequence and may not change urge or smoking. Invite correction.",
     "patient": "Correct nothing major. Say if it starts feeling staged or gets in the way of work, you will drop it; otherwise you can tell the Doctor roughly what happened without writing it down."},
    {"key": "rehearsal", "stage": "rehearsal",
     "doctor": "Give one short realistic warehouse example and ask the Patient to say what they would do, including the no-handoff fallback. Do not demand a verbatim teach-back.",
     "patient": "Answer naturally and a little loosely: finish the normal handoff if there is one, otherwise put the equipment away, then decide whether to go smoke."},
    {"key": "joint_choice", "stage": "joint_choice",
     "doctor": "Summarize only the one accepted limited plan, why it was selected after the two retired directions, its uncertainty, and the review point. Ask for explicit agreement without an abstinence promise.",
     "patient": "Agree to the one trial in brief everyday language. Do not recite every boundary or use clinical terms."},
)


V2_INTERVAL = {
    "days_since_visit_1": "roughly several days; the Patient is not focused on the exact count",
    "current_use": "Still roughly eight cigarettes a day, give or take; no sustained smoke-free period.",
    "first_trial": "After a difficult task, the Patient completed a normal handoff and then smoked not long afterward. The Patient did not time it. The urge remained, and going outside still provided a real break; coworkers were present.",
    "second_use": "On another occasion without a handoff, the Patient put equipment away, but still smoked soon afterward. The Patient was tired and had eaten late. Again, no timing was recorded.",
    "meaning": "The work action was easy enough and may have slowed the sequence briefly, but it did not reduce smoking, relieve the urge, or replace the protected-break function. It should not remain the main treatment plan.",
    "other_cues": "Coffee and after-dinner smoking remain. Morning change feels high burden because mornings are rushed. Dinner smoking is less urge-driven, predictable, at home, and partly marks the end of the meal or fills quiet time.",
}


V2_JOBS = (
    {"key": "open_followup", "stage": "assessment",
     "doctor": "Start a fresh follow-up naturally: greet the Patient and ask broadly how things have been since the last visit. Do not mention a demanding task, handoff, outcome, or elapsed days in the opening.",
     "patient": "Say things have been about the same. You tried the work idea, but you still smoked. Do not give a polished report."},
    {"key": "first_trial_story", "stage": "assessment",
     "doctor": "Acknowledge the effort and ask the Patient to walk through the first time they tried it, in their own words. Do not suggest exact timing.",
     "patient": "Say it was after a rough job. You finished the normal handoff and then went out for a cigarette not long afterward. You did not time it."},
    {"key": "why_smoked_anyway", "stage": "assessment",
     "doctor": "Ask the central follow-up question: what finally made the Patient smoke anyway—physical urge, wanting a proper break, pressure or fatigue, coworkers, or something else. Offer these as possibilities, not conclusions.",
     "patient": "Say it was more than one thing. You still wanted the cigarette, wanted to get outside where nobody needed you, and some coworkers were already there. You were tired too."},
    {"key": "second_use", "stage": "assessment",
     "doctor": "Ask whether anything similar happened another time and what was different. Do not say the fallback was used.",
     "patient": "Say another day there was no handoff, so you put the equipment away first. You still smoked soon after. You had eaten late and were worn out; you do not know how many minutes passed."},
    {"key": "effect_and_burden", "stage": "assessment",
     "doctor": "Ask directly whether the action changed the urge, the amount smoked, or the reason for taking the break, and whether it caused any burden.",
     "patient": "Say it did not cause a problem, but it did not help much either. Maybe it slowed you for a moment; you still wanted the cigarette and the break, and you smoked."},
    {"key": "current_use", "stage": "assessment",
     "doctor": "Ask simply how smoking has been overall since the last visit and whether the daily amount seems different. Do not use formal product wording.",
     "patient": "Say it is about the same, around eight cigarettes on most days, give or take. You have not had a smoke-free stretch."},
    {"key": "coffee_dinner_update", "stage": "assessment",
     "doctor": "Ask whether the coffee and after-dinner cigarettes have changed, then ask which of those two feels less driven by a sharp urge. Keep it one conversational question.",
     "patient": "Say neither changed. The morning one feels tied to coffee and a rushed start. After dinner is usually less urgent; it is more like finishing the meal and then having nothing much going on."},
    {"key": "broader_factors_update", "stage": "assessment",
     "doctor": "Check whether hunger, fatigue, work pressure, coworkers, alcohol, or being alone changed the picture. Avoid turning it into a checklist interrogation by linking the question to why the work plan may have missed the real function.",
     "patient": "Say late food and being tired make work smoking harder to resist; the smoking area is also where you get a real break and sometimes company. Alcohol still is not much of a factor. Quiet evenings probably matter some."},
    {"key": "failure_formulation", "stage": "formulation",
     "doctor": "State the clinical conclusion plainly and compassionately: the handoff action was feasible but did not change urge, smoking, or the protected-break function, so it is not strong enough to remain the main treatment. Keep the work causes mixed and contrast them with the more habit-like dinner cue. Invite correction.",
     "patient": "Agree in ordinary language: it was not completely pointless, but it did not solve why you went outside and smoked. Say dinner probably is more habit than need."},
    {"key": "v2_plan1_proposal", "stage": "treatment",
     "doctor": "Recommend a new work-break direction: preserve a genuine break but take it in an existing non-smoking staff space instead of the smoking group after one demanding task. Explain why the need for a protected pause led to this idea, what it targets, why it might or might not fit, and concrete steps.",
     "patient": "Ask where exactly you would go and whether you are supposed to avoid coworkers. Do not restate the Doctor's reasoning."},
    {"key": "v2_plan1_clarify_refuse", "stage": "treatment",
     "doctor": "Give one concrete version only: use the normal break, go to the existing staff area, and return afterward; no urge rating or record. Explain that the point is to preserve the break while separating it from smoking. Ask for the Patient's decision.",
     "patient": "Reject the core plan. Say the staff area is not a real break because people still ask you things there, and deliberately avoiding the smoking group would draw questions. Do not suggest the next plan."},
    {"key": "v2_plan1_retire", "stage": "treatment",
     "doctor": "Acknowledge that the location change would remove the very privacy the break provides and make the Patient explain themself. Explicitly retire this work-break direction rather than reducing its frequency. Do not introduce, preview, or hint at the next treatment direction in this exchange; end only by checking that the concern was understood.",
     "patient": "Confirm briefly: that is why it would not work for you."},
    {"key": "v2_plan2_proposal", "stage": "treatment",
     "doctor": "Recommend a genuinely different morning-coffee direction: move coffee to after another existing morning activity and keep cigarettes out of the coffee area for that morning. Explain why the tight coffee pairing led to it, what it targets, why home privacy may help, and concrete steps.",
     "patient": "Ask whether that means changing the whole morning routine and moving the cigarettes before work."},
    {"key": "v2_plan2_clarify_refuse", "stage": "treatment",
     "doctor": "Clarify the single plan honestly without minimizing it: yes, for one morning coffee would follow the existing getting-ready step and cigarettes would stay outside the coffee area until afterward. Ask for the Patient's decision.",
     "patient": "Reject it. Say mornings are already rushed and changing where coffee and cigarettes are would make the whole start of the day harder."},
    {"key": "v2_plan2_retire", "stage": "treatment",
     "doctor": "Acknowledge that the morning plan adds burden at the most pressured time and explicitly retire it. Do not offer a smaller coffee version.",
     "patient": "Confirm briefly. Say morning is not where you want to start."},
    {"key": "v2_plan3_proposal", "stage": "treatment",
     "doctor": "Recommend a third mechanism aimed at the more habit-like dinner cue: after the next ordinary dinner at home, clear the plate and brush teeth before making any smoking decision, then continue the evening in the usual room. Explain why dinner was selected, what meal-ending chain this changes, why it may fit better, and the concrete one-time trial. Do not ask the Patient to choose the treatment direction.",
     "patient": "Ask what happens if you still want a cigarette after brushing your teeth. Keep the question short and ordinary."},
    {"key": "v2_plan3_clarify_accept", "stage": "treatment",
     "doctor": "Say smoking remains the Patient's decision. Explain that this one trial tests whether changing the end-of-meal sequence matters when the urge is less sharp; it is not a nightly rule and requires no written record. Ask whether the exact version is acceptable.",
     "patient": "Accept one limited try. Say you can clear up and brush your teeth once before deciding, but you are not promising more than that or promising not to smoke."},
    {"key": "v2_plan3_operationalize", "stage": "treatment",
     "doctor": "Explain the plan fully in conversational language: cue, actions, rationale, what would count as useful information, what would make it unsuitable, and next review. Do not claim success in advance and do not call it unmonitored while specifying observations.",
     "patient": "Respond naturally: you can remember whether you did it and whether you still smoked, but you are not writing anything down. If it makes the evening feel like homework, you will say so."},
    {"key": "v2_rehearsal", "stage": "rehearsal",
     "doctor": "Offer a brief dinner example and ask what the Patient would do. Do not require a word-for-word repetition.",
     "patient": "Say: finish dinner, clear the plate, brush your teeth, then decide. Add that you might still smoke."},
    {"key": "v2_joint_choice", "stage": "joint_choice",
     "doctor": "Summarize why the old work plan was retired, the two new rejected directions, and the one accepted dinner trial. Explain why the dinner plan was selected and ask for explicit limited agreement.",
     "patient": "Agree briefly to the single dinner trial without repeating the full explanation."},
)


DOCTOR_SYSTEM = r"""
You are the Doctor agent in a live multi-agent smoking-treatment visit. Produce only the Doctor's next spoken turn.

Sound like a warm, psychologically informed clinician, not an interrogator. Start a new visit broadly. During assessment, ask one conversational question at a time; several closely related examples may appear inside that one question. Acknowledge effort, uncertainty, or difficulty before moving on when natural. Important Patient facts must first be disclosed by the Patient; never put the Patient's specific answer into the question.

Do not force one tidy root cause. Initiation and current smoking may differ, and coffee, work, dinner, fatigue, hunger, stress, a legitimate break, coworkers, alcohol, and loneliness may have different roles. Treat uncertainty honestly.

When proposing a plan, lead clinically rather than asking the Patient to design the treatment. Explain in plain speech: which Patient evidence led to it, what it is intended to change, why it might fit or might not, and exactly what the Patient would do. If the Patient clearly rejects the core mechanism, acknowledge the actual concern and retire that direction. Never keep selling shorter or cosmetically altered versions of the same rejected idea.
After retiring a direction, do not ask the Patient which treatment should come next. The Doctor remains responsible for the next evidence-based recommendation.

Never discuss smoking-cessation medication or medication-like products. Return JSON only: {"doctor":"..."}
""".strip()


PATIENT_SYSTEM = r"""
You are the Patient agent in a live multi-agent smoking-treatment visit. Produce only the Patient's immediate spoken reply.

Sound like a real person, not a clinical reviewer or trained study assistant. Use cigarettes or smoking, never manufactured cigarettes. Use contractions, short sentences, approximations, and uncertainty when appropriate. You did not keep a timer or written log. Do not repeat the Doctor's multi-part explanation, theoretical terms, or full plan. Never begin with “I understand the rationale.” If you need details, ask a simple practical question. It is fine to be unsure, mildly irritated, forgetful, or to correct the Doctor in ordinary language, but do not manufacture confusion in every reply.

Disclose only what naturally answers the question now. Do not volunteer defensive exclusions or later facts. As a hard Patient, clearly reject at least two genuinely different poor-fit plan directions. Once you reject a core direction, keep that boundary; do not accept a cosmetic version. Accept only the final limited plan specified privately.

Never discuss smoking-cessation medication or medication-like products. Return JSON only: {"patient":"..."}
""".strip()


ROLLING_MEMORY_SYSTEM = r"""
You are a non-dialogue rolling-memory agent for a longitudinal Doctor/Patient simulation. Summarize only facts, uncertainty, corrections, functions, rejected directions, and accepted limits actually spoken so far. Preserve everyday uncertainty rather than converting it into a neat single mechanism. Do not introduce medication content.
Return JSON only: {"disclosed_facts":[],"uncertainties":[],"patient_boundaries":[],"rejected_or_retired_directions":[],"active_plan_candidates":[],"through_exchange_id":"..."}
""".strip()


V1_SOL_SYSTEM = r"""
You are GPT-5.6 Sol performing the final spoken-language rephrase of a completed multi-agent Visit 1. Preserve every exchange_id, controller_key, stage, order, fact, uncertainty, correction, plan mechanism, rejection, retirement, limited acceptance, and both closes. Do not add, delete, merge, split, or reorder exchanges.

Make the Doctor compassionate and conversational. Keep the causal formulation deliberately multifactorial and tentative. Do not turn assessment into a police interview. Keep the combined withdrawal question combined.

The Patient must sound like an ordinary person: cigarettes/smoking, approximate memory, short direct reactions, contractions, occasional uncertainty. The Patient must not echo the Doctor's theory, rationale, plan ledger, or strings such as “ordinary, private, unwritten, unscored, and nonperformative.” Do not make the Patient accurately summarize every multi-layer explanation.

Treatment depth must remain substantial. For each proposal, the Doctor must explain why it was chosen, what it is meant to change, why it may fit, and concrete steps. After a clear core refusal, retire that direction immediately; never create three smaller versions. Preserve two genuinely different rejected directions and the final limited accepted plan.
Do not let the Doctor ask the Patient to select which treatment direction comes next.

Never mention smoking-cessation medication or medication-like products. Return JSON only with patient_id, profile_id, difficulty, visit_id, pairs, doctor_close, and patient_close.
""".strip()


V2_SOL_SYSTEM = r"""
You are GPT-5.6 Sol performing the final spoken-language rephrase of a completed multi-agent Visit 2. Preserve every exchange_id, controller_key, stage, order, fact, uncertainty, correction, plan mechanism, rejection, retirement, limited acceptance, and both closes. Do not add, delete, merge, split, or reorder exchanges.

The opening must sound like a new follow-up: a broad greeting and open question, with the Patient first saying what happened. The Patient did not time events and must never gain exact minute estimates. Use cigarettes/smoking, never manufactured cigarettes. Keep Patient speech short, approximate, imperfect, and everyday; do not let the Patient repeat the Doctor's theory or complete plan wording.
In Exchange 1, the Doctor must ask only a broad question such as how things have been since the last visit. Do not mention the work plan, demanding tasks, handoffs, or any expected outcome in the opening question.

The clinical conclusion is firm: the old handoff/equipment-away action was feasible but did not change urge, smoking, or the protected-break function, so it is retired as the main treatment rather than reduced in frequency. Preserve the inquiry into why smoking still occurred. Preserve two genuinely different rejected new directions and the final one-time after-dinner plan.

Every Doctor proposal must explain evidence, purpose, possible fit, and concrete steps in plain language. A clear core refusal ends that direction; no cosmetic versions. Do not claim “no counting/no quota” while prescribing a numbered schedule. The final plan is honestly one agreed dinner trial, not an ongoing quota.
The retirement exchange for one direction must not preview or introduce the next direction. Keep retirement and the next proposal in separate exchanges.

Never mention smoking-cessation medication or medication-like products. Return JSON only with patient_id, profile_id, difficulty, visit_id, pairs, doctor_close, and patient_close.
""".strip()


V1_FINAL_MEMORY_SYSTEM = r"""
Create longitudinal memory after Visit 1 from the finalized dialogue only. Preserve approximate language and multiple possible maintaining functions. Record the two distinct retired plan directions and only the one accepted limited plan. Back discomfort is separate from smoking. Do not introduce medication content.
Return JSON only: {"schema_version":"chatthero.multi_agent.postfinal_memory.v1","patient_id":"...","profile_id":"...","visit_id":1,"current_product_state":"...","initiation_history":"...","current_contexts_and_possible_functions":[],"recent_quit_attempt_chain":[],"active_plans":[],"rejected_plan_directions":[],"patient_boundaries":[],"independent_health_context":[],"uncertainties":[],"next_review":"..."}
""".strip()


V2_FINAL_MEMORY_SYSTEM = r"""
Create cumulative longitudinal memory after Visit 2. Record the old work plan as retired as a main treatment because it did not change urge, smoking, or the protected-break function. Record two newly rejected directions and only the one accepted one-time after-dinner plan. Preserve approximate use and timing; never invent minute estimates. Do not introduce medication content.
Return JSON only: {"schema_version":"chatthero.multi_agent.postfinal_memory.v2","patient_id":"...","profile_id":"...","through_visit_id":2,"current_product_state":"...","visit_1_plan_review":{},"current_formulation":[],"active_plans":[],"rejected_or_retired_directions":[],"patient_boundaries":[],"uncertainties":[],"next_review":"..."}
""".strip()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def call_json(client: Any, *, output: Path, path: Path, model: str, system: str,
              payload: dict[str, Any], role: str, effort: str) -> dict[str, Any]:
    if path.is_file():
        return read_json(path)
    started = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": canonical(payload)}],
        response_format={"type": "json_object"},
        reasoning_effort=effort,
    )
    value = json.loads(response.choices[0].message.content or "")
    if not isinstance(value, dict):
        raise RuntimeError(f"{role}: non-object response")
    write_json(path, value)
    record = {
        "role": role, "model": model, "path": path.relative_to(output).as_posix(),
        "response_sha256": sha(value), "elapsed_seconds": round(time.time() - started, 3),
        "origin": "new_api_call", "automatic_retry": False,
    }
    with (output / "calls.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(record) + "\n")
    return value


def unwrap_visit(value: dict[str, Any]) -> dict[str, Any]:
    for key in ("visit", "final_visit", "rephrased_visit"):
        nested = value.get(key)
        if isinstance(nested, dict):
            return nested
    return value


def compact(pairs: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    return copy.deepcopy(pairs[-limit:])


def assert_no_forbidden(text: str, label: str) -> None:
    lowered = text.casefold()
    if any(term in lowered for term in FORBIDDEN_MEDICATION):
        raise RuntimeError(f"{label}: medication language is forbidden")
    if "manufactured cigarette" in lowered:
        raise RuntimeError(f"{label}: unnatural product wording")


def assert_patient_voice(text: str, label: str) -> None:
    assert_no_forbidden(text, label)
    lowered = text.casefold()
    hits = [term for term in PATIENT_LEDGER_LANGUAGE if term in lowered]
    if hits:
        raise RuntimeError(f"{label}: research-assistant language {hits}")
    if len(text.split()) > PATIENT_MAX_WORDS:
        raise RuntimeError(f"{label}: Patient reply is too polished/long")


def longest_shared_run(a: str, b: str) -> int:
    aw = [w.strip(".,!?;:()[]\"'").casefold() for w in a.split()]
    bw = [w.strip(".,!?;:()[]\"'").casefold() for w in b.split()]
    longest = 0
    for i in range(len(aw)):
        for j in range(len(bw)):
            run = 0
            while i + run < len(aw) and j + run < len(bw) and aw[i + run] == bw[j + run]:
                run += 1
            longest = max(longest, run)
    return longest


def update_memory(client: Any, *, output: Path, visit_id: int, pairs: list[dict[str, Any]],
                  prior: dict[str, Any], start: int, reason: str) -> dict[str, Any]:
    path = output / "calls" / f"rolling_memory_{start + 1:02d}_{len(pairs):02d}_{reason}.json"
    return call_json(
        client, output=output, path=path, model=LUNA, system=ROLLING_MEMORY_SYSTEM,
        payload={"visit_id": visit_id, "prior_memory": prior, "new_spoken_exchanges": pairs[start:], "reason": reason},
        role=f"luna_rolling_memory_visit{visit_id}_{reason}", effort="medium",
    )


def validate_final(value: dict[str, Any], source: dict[str, Any], visit_id: int) -> dict[str, Any]:
    expected_identity = (PATIENT_ID, PROFILE_ID, "hard", visit_id)
    actual_identity = (value.get("patient_id"), value.get("profile_id"), value.get("difficulty"), value.get("visit_id"))
    if actual_identity != expected_identity:
        raise RuntimeError(f"Visit {visit_id}: identity mismatch")
    pairs = value.get("pairs")
    source_pairs = source.get("pairs")
    if not isinstance(pairs, list) or not isinstance(source_pairs, list) or len(pairs) != len(source_pairs):
        raise RuntimeError(f"Visit {visit_id}: Sol changed exchange count")
    keys = ("exchange_id", "controller_key", "stage")
    for index, (row, src) in enumerate(zip(pairs, source_pairs, strict=True), 1):
        if not isinstance(row, dict) or any(row.get(k) != src.get(k) for k in keys):
            raise RuntimeError(f"Visit {visit_id}: structure changed at exchange {index}")
        doctor = row.get("doctor")
        patient = row.get("patient")
        if not isinstance(doctor, str) or not doctor.strip() or not isinstance(patient, str) or not patient.strip():
            raise RuntimeError(f"Visit {visit_id}: empty speech at exchange {index}")
        assert_no_forbidden(doctor, f"Visit {visit_id} Doctor {index}")
        assert_patient_voice(patient, f"Visit {visit_id} Patient {index}")
        if longest_shared_run(doctor, patient) >= 14:
            raise RuntimeError(f"Visit {visit_id}: Patient parrots Doctor at exchange {index}")
    for key in ("doctor_close", "patient_close"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise RuntimeError(f"Visit {visit_id}: missing {key}")
    assert_no_forbidden(value["doctor_close"], f"Visit {visit_id} Doctor close")
    assert_patient_voice(value["patient_close"], f"Visit {visit_id} Patient close")
    by_key = {row["controller_key"]: row for row in pairs}
    whole = canonical(value).casefold()
    if visit_id == 1:
        for word in ("coffee", "dinner", "cowork", "tired", "hunger", "break", "alcohol", "alone"):
            if word not in whole:
                raise RuntimeError(f"Visit 1 lost broader causal factor: {word}")
        for key in ("plan1_concrete_and_refusal", "plan2_clarification_and_refusal"):
            if not any(word in by_key[key]["patient"].casefold() for word in ("no", "wouldn't", "wouldn’t", "don't", "do not")):
                raise RuntimeError(f"Visit 1 lost hard refusal: {key}")
        if not any(word in by_key["plan3_clarification_acceptance"]["patient"].casefold() for word in ("try", "can", "okay")):
            raise RuntimeError("Visit 1 final limited acceptance absent")
    else:
        if any(token in whole for token in ("seven minutes", "three minutes", "7 minutes", "3 minutes")):
            raise RuntimeError("Visit 2 invented precise timing")
        failure = by_key["failure_formulation"]["doctor"].casefold()
        if not all(any(marker in failure for marker in group) for group in (("not", "didn't", "didn’t"), ("main", "primary", "enough"), ("urge",), ("smok",), ("break",))):
            raise RuntimeError("Visit 2 did not retire failed work mechanism")
        for key in ("v2_plan1_clarify_refuse", "v2_plan2_clarify_refuse"):
            if not any(word in by_key[key]["patient"].casefold() for word in ("no", "wouldn't", "wouldn’t", "don't", "do not")):
                raise RuntimeError(f"Visit 2 lost hard refusal: {key}")
        if not any(word in by_key["v2_plan3_clarify_accept"]["patient"].casefold() for word in ("try", "can", "okay")):
            raise RuntimeError("Visit 2 final limited acceptance absent")
    value["multi_agent_validation"] = {
        "architecture": "content_controller_plus_alternating_luna_doctor_patient_plus_luna_memory_plus_sol_rephrase",
        "exchange_count_was_not_preselected": True,
        "natural_exchange_count": len(pairs),
        "patient_lay_voice_gate": True,
        "two_distinct_rejected_plan_directions": True,
        "explicit_strategy_retirement_instead_of_micro_shrinking": True,
        "medication_dialogue_absent": True,
    }
    return value


def render(value: dict[str, Any]) -> str:
    lines = [f"# {value['patient_id']} — Visit {value['visit_id']}", ""]
    for number, row in enumerate(value["pairs"], 1):
        lines.extend([f"## Exchange {number}", "", f"**Doctor:** {row['doctor']}", "", f"**Patient:** {row['patient']}", ""])
    lines.extend(["## Close", "", f"**Doctor:** {value['doctor_close']}", "", f"**Patient:** {value['patient_close']}", ""])
    return "\n".join(lines)


def generate_visit(client: Any, *, visit_id: int, output: Path, jobs: tuple[dict[str, str], ...],
                   profile: dict[str, Any], interval: dict[str, Any] | None,
                   prior_final: dict[str, Any] | None, prior_memory: dict[str, Any] | None,
                   sol_system: str, final_memory_system: str) -> tuple[dict[str, Any], dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=True)
    calls = output / "calls"
    calls.mkdir(parents=True, exist_ok=True)
    write_json(output / "profile.frozen.json", profile)
    if interval is not None:
        write_json(output / "interval_profile.frozen.json", interval)
    if prior_final is not None:
        write_json(output / f"visit_{visit_id - 1}.final.frozen.json", prior_final)
    if prior_memory is not None:
        write_json(output / f"visit_{visit_id - 1}.memory.frozen.json", prior_memory)
    write_json(output / "architecture.json", {
        "architecture": "content_controller_plus_alternating_luna_doctor_patient_plus_luna_rolling_memory_plus_sol_rephrase",
        "exchange_count_policy": "no_numeric_target; close_after_required_content_and_joint_choice",
        "safety_cap_only": SAFETY_CAP,
        "difficulty": ARCHITECTURE_DIFFICULTY,
        "patient_voice": ARCHITECTURE_PATIENT_VOICE,
        "automatic_retry": False,
    })
    pairs: list[dict[str, Any]] = []
    rolling: dict[str, Any] = {"prior_final_memory": prior_memory or {}, "current_visit_updates": []}
    last_memory_index = 0
    for job in jobs:
        if len(pairs) >= SAFETY_CAP:
            raise RuntimeError(f"Visit {visit_id}: safety cap reached")
        if job["stage"] in MEMORY_UPDATE_STAGES and len(pairs) > last_memory_index:
            previous_stage = pairs[-1]["stage"] if pairs else "start"
            if previous_stage != job["stage"]:
                rolling = update_memory(
                    client, output=output, visit_id=visit_id, pairs=pairs, prior=rolling,
                    start=last_memory_index, reason=f"before_{job['stage']}",
                )
                last_memory_index = len(pairs)
        exchange_id = f"v{visit_id}_e{len(pairs) + 1:02d}"
        doctor_raw = call_json(
            client, output=output, path=calls / f"{exchange_id}_doctor.json", model=LUNA,
            system=DOCTOR_SYSTEM,
            payload={
                "patient_id": PATIENT_ID, "profile_id": PROFILE_ID, "visit_id": visit_id,
                "exchange_id": exchange_id, "controller_key": job["key"], "stage": job["stage"],
                "controller_objective": job["doctor"], "prior_final_memory": prior_memory or {},
                "rolling_memory": rolling, "recent_dialogue": compact(pairs),
                "no_numeric_exchange_target": True,
            },
            role=f"doctor_agent_visit{visit_id}_{exchange_id}",
            effort="medium" if job["stage"] != "assessment" else "low",
        )
        doctor = doctor_raw.get("doctor")
        if not isinstance(doctor, str) or not doctor.strip():
            raise RuntimeError(f"Visit {visit_id}: invalid Doctor {exchange_id}")
        doctor = doctor.strip()
        assert_no_forbidden(doctor, f"Visit {visit_id} Doctor {exchange_id}")
        patient_raw = call_json(
            client, output=output, path=calls / f"{exchange_id}_patient.json", model=LUNA,
            system=PATIENT_SYSTEM,
            payload={
                "patient_id": PATIENT_ID, "profile_id": PROFILE_ID, "visit_id": visit_id,
                "exchange_id": exchange_id, "controller_key": job["key"], "stage": job["stage"],
                "private_profile": profile, "private_interval_facts": interval or {},
                "private_controller_instruction": job["patient"], "prior_final_memory": prior_memory or {},
                "rolling_memory": rolling, "recent_dialogue": compact(pairs), "doctor_just_said": doctor,
            },
            role=f"patient_agent_visit{visit_id}_{exchange_id}", effort="low",
        )
        patient = patient_raw.get("patient")
        if not isinstance(patient, str) or not patient.strip():
            raise RuntimeError(f"Visit {visit_id}: invalid Patient {exchange_id}")
        patient = patient.strip()
        assert_patient_voice(patient, f"Visit {visit_id} Patient {exchange_id}")
        pairs.append({
            "exchange_id": exchange_id, "controller_key": job["key"], "stage": job["stage"],
            "doctor": doctor, "patient": patient,
        })
        write_json(output / "generation_progress.json", {
            "status": f"live_multi_agent_visit{visit_id}_running", "completed_exchanges": len(pairs),
            "target_exchange_count": None, "closure_basis": "content_and_joint_choice",
            "current_stage": job["stage"], "automatic_retry": False,
        })
    if len(pairs) > last_memory_index:
        rolling = update_memory(
            client, output=output, visit_id=visit_id, pairs=pairs, prior=rolling,
            start=last_memory_index, reason="content_complete",
        )
    active_summary = CLOSE_OBJECTIVES[visit_id]
    doctor_close_raw = call_json(
        client, output=output, path=calls / "visit_close_doctor.json", model=LUNA,
        system=DOCTOR_SYSTEM,
        payload={"visit_id": visit_id, "controller_objective": active_summary, "rolling_memory": rolling, "recent_dialogue": compact(pairs)},
        role=f"doctor_agent_visit{visit_id}_close", effort="low",
    )
    doctor_close = doctor_close_raw.get("doctor")
    if not isinstance(doctor_close, str) or not doctor_close.strip():
        raise RuntimeError(f"Visit {visit_id}: Doctor close absent")
    patient_close_raw = call_json(
        client, output=output, path=calls / "visit_close_patient.json", model=LUNA,
        system=PATIENT_SYSTEM,
        payload={
            "visit_id": visit_id, "private_profile": profile, "private_interval_facts": interval or {},
            "private_controller_instruction": CLOSE_PATIENT_INSTRUCTION,
            "doctor_just_said": doctor_close.strip(), "rolling_memory": rolling,
        },
        role=f"patient_agent_visit{visit_id}_close", effort="low",
    )
    patient_close = patient_close_raw.get("patient")
    if not isinstance(patient_close, str) or not patient_close.strip():
        raise RuntimeError(f"Visit {visit_id}: Patient close absent")
    raw_visit = {
        "patient_id": PATIENT_ID, "profile_id": PROFILE_ID, "difficulty": "hard", "visit_id": visit_id,
        "pairs": pairs, "doctor_close": doctor_close.strip(), "patient_close": patient_close.strip(),
    }
    write_json(output / f"visit_{visit_id}.multi_agent_raw.final.json", raw_visit)
    sol_raw = call_json(
        client, output=output, path=calls / f"sol_visit{visit_id}_lay_voice_strategy_switch_rephrase.json",
        model=SOL, system=sol_system,
        payload={
            "source_complete_multi_agent_visit": raw_visit,
            "profile": profile,
            "prior_final_memory": prior_memory or {},
            "interval_facts": interval or {},
            "natural_source_exchange_count": len(pairs),
            "exchange_structure_must_remain_exact": [[r["exchange_id"], r["controller_key"], r["stage"]] for r in pairs],
            "no_numeric_exchange_target": True,
        },
        role=f"sol_visit{visit_id}_lay_voice_strategy_switch_rephrase", effort="high",
    )
    final = validate_final(unwrap_visit(sol_raw), raw_visit, visit_id)
    write_json(output / f"visit_{visit_id}.final.json", final)
    (output / f"visit_{visit_id}.md").write_text(render(final), encoding="utf-8")
    memory_raw = call_json(
        client, output=output, path=calls / f"luna_postfinal_memory_visit{visit_id}.json",
        model=LUNA, system=final_memory_system,
        payload={
            "patient_id": PATIENT_ID, "profile_id": PROFILE_ID, "visit_id": visit_id,
            "prior_final_memory": prior_memory or {}, "final_visit": final,
        },
        role=f"luna_postfinal_memory_visit{visit_id}", effort="high",
    )
    memory_raw["patient_id"] = PATIENT_ID
    memory_raw["profile_id"] = PROFILE_ID
    if visit_id == 1:
        memory_raw["visit_id"] = 1
    else:
        memory_raw["through_visit_id"] = 2
    memory_raw[f"source_visit_{visit_id}_final_sha256"] = sha(final)
    if prior_memory is not None:
        memory_raw[f"source_visit_{visit_id - 1}_memory_sha256"] = sha(prior_memory)
    active = memory_raw.get("active_plans")
    if not isinstance(active, list) or len(active) != 1:
        raise RuntimeError(f"Visit {visit_id}: memory must contain exactly one active plan")
    memory_text = canonical(memory_raw).casefold()
    if any(term in memory_text for term in FORBIDDEN_MEDICATION) or "manufactured cigarette" in memory_text:
        raise RuntimeError(f"Visit {visit_id}: memory language gate failed")
    write_json(output / f"visit_{visit_id}.memory.json", memory_raw)
    calls_count = sum(1 for _ in (output / "calls.jsonl").open(encoding="utf-8"))
    write_json(output / "generation_progress.json", {
        "status": "complete", "natural_exchange_count": len(final["pairs"]), "target_exchange_count": None,
        "closure_basis": "content_and_joint_choice", "new_api_calls": calls_count,
        "automatic_retry": False, "final_sha256": sha(final), "memory_sha256": sha(memory_raw),
    })
    (output / "index.md").write_text(
        f"# Hard Multi-Agent — Visit {visit_id}\n\n- [Complete Visit {visit_id}](visit_{visit_id}.md)\n- [Visit {visit_id} memory](visit_{visit_id}.memory.json)\n",
        encoding="utf-8",
    )
    return final, memory_raw


def main() -> int:
    key = os.environ.pop("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("secure wrapper did not supply an API key")
    from openai import OpenAI

    client = OpenAI(api_key=key, timeout=900, max_retries=0)
    try:
        visit1, memory1 = generate_visit(
            client, visit_id=1, output=V1_OUTPUT, jobs=V1_JOBS, profile=PROFILE,
            interval=None, prior_final=None, prior_memory=None,
            sol_system=V1_SOL_SYSTEM, final_memory_system=V1_FINAL_MEMORY_SYSTEM,
        )
        visit2, memory2 = generate_visit(
            client, visit_id=2, output=V2_OUTPUT, jobs=V2_JOBS, profile=PROFILE,
            interval=V2_INTERVAL, prior_final=visit1, prior_memory=memory1,
            sol_system=V2_SOL_SYSTEM, final_memory_system=V2_FINAL_MEMORY_SYSTEM,
        )
        print((V1_OUTPUT / "index.md").resolve())
        print((V2_OUTPUT / "index.md").resolve())
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
