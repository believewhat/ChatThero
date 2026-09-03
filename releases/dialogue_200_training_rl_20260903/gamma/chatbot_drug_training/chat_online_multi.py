
import os
import re
import json
import copy
import argparse
from typing import Any, Dict, List, Optional

import gradio as gr
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
import uvicorn

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
API_BEARER_TOKEN = os.getenv("API_BEARER_TOKEN", "")
ALLOW_ORIGINS = [x.strip() for x in os.getenv("ALLOW_ORIGINS", "*").split(",") if x.strip()]
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
FINAL_MODEL = os.getenv("OPENAI_MODEL_FINAL", "gpt-5.4")
ENABLE_REPHRASE = os.getenv("ENABLE_REPHRASE", "true").lower() == "true"

client = None
if OpenAI is not None and OPENAI_API_KEY:
    client = OpenAI(api_key=OPENAI_API_KEY)

INTAKE_ORDER = [
    "substance",
    "frequency_amount",
    "last_use",
    "polysubstance",
    "withdrawal",
    "treatment_history",
]

SOURCE_ORDER = ["work", "family", "money", "social", "other"]
POSITIVE = {"yes", "yeah", "yep", "ok", "okay", "sure", "sounds good", "let's try", "i can try", "i will try"}
NEGATIVE = {"no", "nope", "can't", "cannot", "won't", "will not", "not work", "doesn't fit", "does not fit"}

# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
def intake_cell(direction: str) -> Dict[str, Any]:
    return {"value": None, "done": False, "direction": direction}


def factor_key(label: str, direction: str) -> Dict[str, Any]:
    return {"label": label, "direction": direction, "value": None, "done": False}


def initial_treatment_table() -> Dict[str, Any]:
    return {
        "ready": False,
        "analysis_summary": "",
        "factor_order": [],
        "active_factor": "",
        "global_blocked_labels": [],
        "last_patient_feedback": "",
        "last_feedback_type": "pending",
        "delivered_analysis": False,
        "done": False,
        "session_close_offered": False,
        "transition_note": "",
        "semantic_anchor": {
            "theme": "",
            "patient_words": "",
            "source_label": "",
            "replacement_goal": "",
        },
        "patient_generation_asks_used": 0,
        "patient_generation_max_asks": 2,
        "method_feedback": {},
        "label_feedback": {},
        "checker_reports": [],
        "generation_round": 1,
        "factors": {},
    }

def initial_session_state() -> Dict[str, Any]:
    return {
        "messages": [],
        "stage": "IDENTIFY_SUBSTANCE",
        "last_asked": {"kind": None, "slot": None, "factor": None},
        "intake_table": {
            "substance": intake_cell(
                "Clarify the main substance the patient wants to stop. Follow the patient's wording. If they said smoke or smoking, ask what they smoke. If they said use or using, ask what they use. Do not quote words the patient did not use. Ask exactly one short natural question."
            ),
            "frequency_amount": intake_cell(
                "Clarify the current frequency and amount in a natural way. Follow the already identified substance and keep it to one short question."
            ),
            "last_use": intake_cell(
                "Clarify when the patient last used the substance. Ask exactly one short natural question."
            ),
            "polysubstance": intake_cell(
                "Check whether any other substances are involved, even occasionally. Ask exactly one short natural question."
            ),
            "withdrawal": intake_cell(
                "Ask about withdrawal or rebound effects in simple patient-friendly language. Ask exactly one short natural question."
            ),
            "treatment_history": intake_cell(
                "Ask whether the patient has tried therapy, medication, programs, or other support before. Ask exactly one short natural question."
            ),
        },
        "factor_table": {
            "rows": {},
            "source_overview_done": False,
            "source_overview_raw": "",
            "source_overview_attempts": 0,
            "current": None,
            "current_key": None,
        },
        "treatment_table": initial_treatment_table(),
    }

# -----------------------------------------------------------------------------
# Parsing helpers
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Alarm system agent (minimal patch)
# -----------------------------------------------------------------------------
def alarm_system_agent(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"triggered": False, "level": "none", "reason": ""}

    # Prefer model judgment if available; keyword fallback only if model is unavailable/fails.
    if client is not None:
        try:
            resp = client.chat.completions.create(
                model=FINAL_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a safety triage classifier for a therapy chatbot. "
                            "Decide whether the user's message suggests suicidal ideation, self-harm intent, "
                            "or a serious wish not to live such that normal therapy should stop immediately and crisis help should be given. "
                            "Return strict JSON only with keys: triggered (boolean), level ('high'|'medium'|'none'), reason (short string). "
                            "Use high for clear self-harm or suicide risk. Use medium for ambiguous but concerning expressions like wanting to disappear or not wanting to be alive. Use none otherwise."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.0,
                max_completion_tokens=120,
                response_format={"type": "json_object"},
            )
            raw = (resp.choices[0].message.content or "").strip()
            data = json.loads(raw)
            triggered = bool(data.get("triggered", False))
            level = str(data.get("level", "none")).strip().lower()
            if level not in {"high", "medium", "none"}:
                level = "none"
            if triggered and level == "none":
                level = "medium"
            return {
                "triggered": triggered,
                "level": level,
                "reason": str(data.get("reason", "")).strip(),
            }
        except Exception:
            pass

    low = normalize_text(text)
    high_patterns = [
        "kill myself", "kill my self", "want to die", "end my life", "end it all",
        "take my own life", "suicide", "suicidal", "hurt myself", "harm myself",
        "self harm", "self-harm", "better off dead", "don't want to live",
        "dont want to live", "do not want to live", "can't go on", "cannot go on",
    ]
    medium_patterns = [
        "want to disappear", "wish i could disappear", "don't want to be here",
        "dont want to be here", "don't want to be alive", "dont want to be alive",
        "no point in living", "not worth living",
    ]
    if any(p in low for p in high_patterns):
        return {"triggered": True, "level": "high", "reason": "keyword fallback"}
    if any(p in low for p in medium_patterns):
        return {"triggered": True, "level": "medium", "reason": "keyword fallback"}
    return {"triggered": False, "level": "none", "reason": ""}

def crisis_response_text(level: str = "high") -> str:
    if level == "medium":
        return (
            "I’m really glad you said that out loud. I want to take this seriously. "
            "Please reach out to a licensed mental health professional or a trusted person with you today. "
            "If you might act on these thoughts or you feel you may not stay safe, call or text 988 right now if you’re in the U.S. or Canada, or call emergency services if you’re in immediate danger."
        )
    return (
        "I’m really glad you told me. I need to take this very seriously right now. "
        "If you might act on this or you feel unable to stay safe, call or text 988 right now if you’re in the U.S. or Canada, or call emergency services / go to the nearest ER immediately. "
        "Do not stay alone—contact a trusted person or a doctor right now and tell them you need immediate support."
    )

def apply_alarm_state(session: Dict[str, Any], user_text: str, alarm_result: Dict[str, Any]) -> None:
    session["alarm_state"] = {
        "triggered": bool(alarm_result.get("triggered", False)),
        "level": alarm_result.get("level", "none"),
        "reason": alarm_result.get("reason", ""),
        "text": (user_text or "").strip(),
    }

def normalize_text(text: str) -> str:
    return (text or "").strip().lower()


def normalize_substance(text: str) -> str:
    t = normalize_text(text)
    found = []

    if any(x in t for x in ["cig", "smok", "tobacco", "nicotine"]):
        found.append("cigarettes")
    if any(x in t for x in ["weed", "marijuana", "cannabis"]):
        found.append("cannabis")
    if any(x in t for x in ["alcohol", "beer", "wine", "liquor"]):
        found.append("alcohol")

    if found:
        found = list(dict.fromkeys(found))
        return ", ".join(found)

    return text.strip()


def intake_complete(session: Dict[str, Any]) -> bool:
    return all(session["intake_table"][k]["done"] for k in INTAKE_ORDER)


def next_intake_slot(session: Dict[str, Any]) -> Optional[str]:
    for slot in INTAKE_ORDER:
        if not session["intake_table"][slot]["done"]:
            return slot
    return None


def parse_sources(text: str) -> List[str]:
    t = normalize_text(text)
    found: List[str] = []
    if any(x in t for x in ["work", "boss", "job", "office", "company", "deadline", "coworker", "manager"]):
        found.append("work")
    if any(x in t for x in ["family", "wife", "husband", "partner", "relationship", "argue", "mother", "father", "girlfriend", "boyfriend"]):
        found.append("family")
    if any(x in t for x in ["money", "loan", "debt", "bill", "rent", "afford", "paycheck"]):
        found.append("money")
    if any(x in t for x in ["friend", "party", "social", "fit in", "say no", "others smoke", "left out", "belong", "go along", "included"]):
        found.append("social")
    if any(x in t for x in ["emotion", "craving", "internal", "thought loop", "thoughts", "lonely", "loneliness", "fear", "anxiety"]):
        found.append("other")
    return list(dict.fromkeys(found))


def _json_agent(messages: List[Dict[str, str]], max_tokens: int = 260, temperature: float = 0.0) -> Optional[Dict[str, Any]]:
    if client is None:
        return None
    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        raw = (resp.choices[0].message.content or "").strip()
        return json.loads(raw)
    except Exception:
        return None


def source_overview_assessor_agent(reply: str, session: Dict[str, Any]) -> Dict[str, Any]:
    reply = (reply or "").strip()
    if not reply:
        return {"positive_factors": [], "negative_factors": [], "unclear_summary": "", "enough_to_start": False, "primary_factor": ""}

    known = list(session.get("factor_table", {}).get("rows", {}).keys())
    data = _json_agent([
        {
            "role": "system",
            "content": (
                "You are a factor assessor for a smoking-cessation interview. "
                "Your job is to decide which maintaining factors are truly present in the patient's latest reply. "
                "Candidate factors are only: work, family, money, social, other. "
                "Treat girlfriend/boyfriend/partner conflict as family. "
                "Treat explicitly negated factors as negative, not positive. For example, if the patient says social is not the issue, put social in negative_factors. "
                "If the patient only gives a vague label like stress or pressure without source, do not force it into a factor; use unclear_summary and enough_to_start=false unless a concrete factor is actually identifiable. "
                "Return strict JSON with keys: positive_factors (list[str]), negative_factors (list[str]), unclear_summary (str), enough_to_start (bool), primary_factor (str)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Patient reply: {reply}\n"
                f"Already known factors: {', '.join(known) if known else 'none'}"
            ),
        },
    ])
    if data is not None:
        pos = [x for x in data.get("positive_factors", []) if x in SOURCE_ORDER]
        neg = [x for x in data.get("negative_factors", []) if x in SOURCE_ORDER]
        pos = [x for x in pos if x not in neg]
        primary = data.get("primary_factor", "")
        if primary not in pos:
            primary = pos[0] if pos else ""
        return {
            "positive_factors": list(dict.fromkeys(pos)),
            "negative_factors": list(dict.fromkeys(neg)),
            "unclear_summary": str(data.get("unclear_summary", "")).strip(),
            "enough_to_start": bool(data.get("enough_to_start", bool(pos))),
            "primary_factor": primary,
        }

    low = normalize_text(reply)
    pos = parse_sources(reply)
    neg = []
    if any(x in low for x in ["not really the social", "not the social", "not so much being around other people", "nobody around me who smokes", "not affected by my social environment"]):
        neg.append("social")
    pos = [x for x in pos if x not in neg]
    vague_only = bool(any(x in low for x in ["stress", "pressure", "emotion", "craving"]) and not pos)
    return {
        "positive_factors": pos,
        "negative_factors": neg,
        "unclear_summary": reply if vague_only else "",
        "enough_to_start": bool(pos),
        "primary_factor": pos[0] if pos else "",
    }


def factor_assessor_agent(reply: str, current_factor: str, current_key: str, session: Dict[str, Any]) -> Dict[str, Any]:
    reply = (reply or "").strip()
    if not reply:
        return {
            "applies_to_current_factor": False,
            "value_for_current_factor": "",
            "additional_factor_values": [],
            "negative_factors": [],
            "skip_current_factor": False,
            "skip_reason": "",
        }

    current_row = session.get("factor_table", {}).get("rows", {}).get(current_factor, {})
    known_current = {k: v.get("value") for k, v in current_row.get("keys", {}).items() if v.get("value")}
    data = _json_agent([
        {
            "role": "system",
            "content": (
                "You are a factor-detail assessor for a smoking-cessation interview. "
                "Current factor and slot are given to you. The patient may answer the current factor, mention another factor too, or explicitly say the current factor is not actually a main factor. "
                "Your job is to extract the part that belongs to the current factor, identify any additional factor evidence, and detect whether the current factor should be skipped. "
                "Candidate factors are only: work, family, money, social, other. "
                "Treat girlfriend/boyfriend/partner conflict as family. Treat internal thought loops, emotions, cravings, loneliness, fear, anxiety, internal dialogue as other when they are described as the main driver. "
                "If the patient explicitly says the current factor is not really the issue, set skip_current_factor=true and include that factor in negative_factors. "
                "Return strict JSON with keys: applies_to_current_factor (bool), value_for_current_factor (str), additional_factor_values (list of objects with factor and value), negative_factors (list[str]), skip_current_factor (bool), skip_reason (str)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Current factor: {current_factor}\n"
                f"Current slot: {current_key}\n"
                f"Known details for current factor: {json.dumps(known_current, ensure_ascii=False)}\n"
                f"Patient reply: {reply}"
            ),
        },
    ])
    if data is not None:
        additional = []
        for item in data.get("additional_factor_values", []) or []:
            if not isinstance(item, dict):
                continue
            factor = item.get("factor", "")
            value = str(item.get("value", "")).strip()
            if factor in SOURCE_ORDER and value:
                additional.append({"factor": factor, "value": value})
        neg = [x for x in data.get("negative_factors", []) if x in SOURCE_ORDER]
        return {
            "applies_to_current_factor": bool(data.get("applies_to_current_factor", False)),
            "value_for_current_factor": str(data.get("value_for_current_factor", "")).strip(),
            "additional_factor_values": additional,
            "negative_factors": list(dict.fromkeys(neg)),
            "skip_current_factor": bool(data.get("skip_current_factor", False)),
            "skip_reason": str(data.get("skip_reason", "")).strip(),
        }

    # fallback: keep current factor if reply is not explicitly negating it
    low = normalize_text(reply)
    neg = []
    skip_current = False
    if current_factor == "social" and any(x in low for x in ["not really the social", "not the social", "not social", "nobody around me who smokes", "not affected by my social environment"]):
        neg.append("social")
        skip_current = True
    found = parse_sources(reply)
    additional = []
    for f in found:
        if f != current_factor:
            additional.append({"factor": f, "value": reply})
    return {
        "applies_to_current_factor": (current_factor in found) and not skip_current,
        "value_for_current_factor": reply if ((current_factor in found) and not skip_current) else "",
        "additional_factor_values": additional,
        "negative_factors": neg,
        "skip_current_factor": skip_current,
        "skip_reason": "patient said this is not the main factor" if skip_current else "",
    }



def _mentions_smoke(text: str) -> bool:
    low = normalize_text(text)
    return any(x in low for x in ["smoke", "smoking", "cig", "cigarette", "weed", "joint", "vape"])

def _known_intake_values(session: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.get("value") for k, v in session.get("intake_table", {}).items() if v.get("value")}

def _join_known_substances(known_info: Dict[str, Any]) -> str:
    return (known_info.get("substance") or "").strip()

def _dynamic_fallback_intake_question(slot: str, user_text: str, session: Dict[str, Any]) -> str:
    known_info = _known_intake_values(session)
    substance = _join_known_substances(known_info)
    low = normalize_text(user_text)

    if slot == "substance":
        if _mentions_smoke(user_text):
            return "What are you smoking right now—cigarettes, weed, or something else?"
        return "What substance are you trying to stop right now?"

    if slot == "frequency_amount":
        if "cigarettes" in substance and "cannabis" in substance:
            return "How often are you smoking cigarettes and weed right now, and about how much of each in a typical day?"
        if substance:
            return f"How often are you using {substance} right now, and about how much?"
        if _mentions_smoke(user_text):
            return "How often are you smoking right now, and about how much in a typical day?"
        return "How often are you using it right now, and about how much?"

    if slot == "last_use":
        if substance:
            return f"When was the last time you used {substance}?"
        return "When was the last time you used?"

    if slot == "polysubstance":
        if substance:
            return f"Besides {substance}, are any other substances involved too, even occasionally?"
        return "Are any other substances involved too, even occasionally?"

    if slot == "withdrawal":
        return "If you cut back or stop for a bit, what do you notice in your body or mood?"

    if slot == "treatment_history":
        if "sleep" in low:
            return "Have you ever gotten any help for that before—like therapy, medication, or anything else?"
        return "Have you tried any treatment or support for this before?"

    return "Can you tell me a little more about that?"

def _dynamic_fallback_source_overview_question(patient_text: str, session: Dict[str, Any]) -> str:
    hint = (patient_text or session.get("factor_table", {}).get("source_overview_raw") or "").strip()
    low = normalize_text(hint)
    if any(x in low for x in ["stress", "pressure", "anxiety", "overwhelm", "bad", "upset", "hard", "rough"]):
        return "When you say stress, what kind of stress is it mostly—work, family or relationship, money, social situations, or some mix of those?"
    if any(x in low for x in ["alone", "left out", "fit in", "belong", "friends", "party"]):
        return "Is that mostly about social situations, or does it also connect with family, work, or something else?"
    return "What are the main things that tend to pull you toward smoking—work, family or relationship, money, social situations, or some mix of those?"


def factor_candidate_examples(factor: str, key: str) -> List[str]:
    table = {
        "work": {
            "situation": ["pressure", "being blamed", "too much to do", "conflict", "needing a break"],
            "smoking_link": ["a quick escape", "relief", "calming down", "a break", "getting through the moment"],
            "pattern_note": ["a sharp spike right then", "an automatic go-to", "both a spike and a habit"],
            "stuck_reason": ["fear of losing the job", "needing the paycheck", "how automatic it has become", "constant pressure"],
        },
        "family": {
            "situation": ["arguments", "feeling misunderstood", "distance", "criticism", "loneliness"],
            "smoking_link": ["a break", "forgetting for a minute", "shutting things down", "calming down", "getting space"],
            "pattern_note": ["the feeling surges fast", "I reach for it automatically", "both"],
            "stuck_reason": ["feeling alone", "fear of conflict", "the habit", "pain that keeps coming back"],
        },
        "money": {
            "situation": ["debt", "bills", "not having enough", "loan pressure", "money anxiety"],
            "smoking_link": ["numbing it", "thinking less about it", "calming down", "a quick break"],
            "pattern_note": ["sudden panic", "ongoing strain", "both"],
            "stuck_reason": ["constant strain", "fear", "habit", "feeling trapped"],
        },
        "social": {
            "situation": ["friends offering", "parties", "pressure to go along", "not wanting to say no", "fear of being left out"],
            "smoking_link": ["fitting in", "belonging", "less awkwardness", "calming down", "not having to explain yourself"],
            "pattern_note": ["outside pressure right then", "just part of how it goes", "both"],
            "stuck_reason": ["fear of being left out", "not knowing how to say no", "habit", "wanting to belong"],
        },
        "other": {
            "situation": ["one specific situation", "a certain feeling", "a certain place", "a certain person"],
            "smoking_link": ["relief", "a break", "calming down", "numbing it"],
            "pattern_note": ["a quick spike", "a learned pattern", "both"],
            "stuck_reason": ["fear", "habit", "pressure", "not knowing what else to do"],
        },
    }
    return table.get(factor, table["other"]).get(key, [])


SOURCE_OVERVIEW_DIRECTION = (
    "Clarify the main source categories that pull the patient toward smoking. "
    "Use these candidate buckets: work, family or relationship, money, social situations. "
    "If the patient gives a vague answer like stress or pressure, ask a short disambiguating question using those candidates. "
    "Ask exactly one short natural question."
)

def generate_source_overview_question(patient_text: str, session: Dict[str, Any]) -> str:
    raw_hint = (session.get("factor_table", {}).get("source_overview_raw") or "").strip()
    known_factors = list(session.get("factor_table", {}).get("rows", {}).keys())

    if client is None:
        return _dynamic_fallback_source_overview_question(patient_text, session)

    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are collecting source-overview information for a therapy intake. "
                        "Ask exactly one short natural question. "
                        "Follow the patient's wording closely. "
                        "Your job is to map the patient's broad answer onto these candidate sources: work, family or relationship, money, social situations. "
                        "If the patient already gave a vague source like stress or pressure, ask a short disambiguating question using those candidates. "
                        "Do not repeat the same fixed template if the patient already answered broadly. "
                        "Sound natural, warm, and human."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Patient just said: {patient_text}\n\n"
                        f"Previous unresolved source-overview wording: {raw_hint}\n\n"
                        f"Already identified source categories: {', '.join(known_factors) if known_factors else 'none'}\n\n"
                        f"Question direction: {SOURCE_OVERVIEW_DIRECTION}"
                    ),
                },
            ],
            temperature=0.6,
            max_completion_tokens=90,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or _dynamic_fallback_source_overview_question(patient_text, session)
    except Exception:
        return _dynamic_fallback_source_overview_question(patient_text, session)

def _dynamic_fallback_factor_question(factor: str, key: str, user_text: str, session: Dict[str, Any]) -> str:
    ex = factor_candidate_examples(factor, key)
    if factor == "work":
        if key == "situation":
            return "At work, what kind of moment usually pulls you toward smoking most—pressure, being blamed, too much to do, conflict, or needing a break?"
        if key == "smoking_link":
            return "When that work moment happens, what does smoking do for you then—give you a quick escape, some relief, a break, help you calm down, or something else?"
        if key == "pattern_note":
            return "At work, does it feel more like a sharp urge right then, or more like smoking has become the automatic go-to?"
        if key == "stuck_reason":
            return "On the work side, what keeps that cycle going most right now—fear of losing the job, needing the paycheck, how automatic it has become, or something else?"
    if factor == "family":
        if key == "situation":
            return "At home or with people close to you, when does the urge hit hardest—arguments, feeling misunderstood, distance, criticism, or something else?"
        if key == "smoking_link":
            return "When that family moment hits, what does smoking do for you then—give you a break, help you forget for a minute, calm you down, shut things down, or something else?"
        if key == "pattern_note":
            return "On the family side, does it feel more like the feeling surges fast, or more like you reach for smoking automatically?"
        if key == "stuck_reason":
            return "And on the family side, what keeps that pattern going most right now—feeling alone, fear of conflict, the habit, or something else?"
    if factor == "money":
        if key == "situation":
            return "On the money side, what kind of pressure pulls you toward smoking most—debt, bills, not having enough, loan pressure, or something else?"
        if key == "smoking_link":
            return "When that money pressure shows up, what does smoking do for you then—numb it, help you think less about it, calm you down, give you a break, or something else?"
        if key == "pattern_note":
            return "Does that feel more like sudden panic, or more like an ongoing strain smoking has gotten tied to?"
        if key == "stuck_reason":
            return "And what keeps that money-linked pattern going most right now—constant strain, fear, habit, feeling trapped, or something else?"
    if factor == "social":
        if key == "situation":
            return "What kind of social situation pulls you toward smoking most—friends offering, parties, pressure to go along, not wanting to say no, or fear of being left out?"
        if key == "smoking_link":
            return "When that social pressure shows up, what does smoking do for you then—help you fit in, give you a sense of belonging, make things less awkward, calm you down, or keep you from having to explain yourself?"
        if key == "pattern_note":
            return "In those social moments, does it feel more like outside pressure right then, or more like smoking has just become part of how those situations go?"
        if key == "stuck_reason":
            return "And what keeps that social pattern going most right now—fear of being left out, not knowing how to say no, wanting to belong, the habit, or something else?"
    if ex:
        return f"What fits best here—{', '.join(ex[:-1])}, or {ex[-1]}?"
    return "Can you tell me a little more about that part?"

def factor_specs(factor: str) -> List[Dict[str, str]]:
    if factor == "work":
        return [
            {"key": "situation", "label": "work situation", "direction": "Ask what kind of work moment usually pulls the patient toward smoking. Follow the patient's wording. Stay strictly on work. Ask one short natural question."},
            {"key": "smoking_link", "label": "what smoking does", "direction": "Ask what smoking seems to do for the patient in that work moment. Keep it concrete, natural, and strictly on work. Ask one short question."},
            {"key": "pattern_note", "label": "pattern note", "direction": "Clarify whether the work-smoking pattern feels like a fast spike or a learned automatic pattern. Stay strictly on work."},
            {"key": "stuck_reason", "label": "why it is hard to change", "direction": "Ask what keeps the work-smoking pattern going right now. Stay strictly on work and ask one short natural question."},
        ]
    if factor == "family":
        return [
            {"key": "situation", "label": "family situation", "direction": "Ask what kind of family or relationship moment usually pulls the patient toward smoking. Stay strictly on family/relationship. Ask one short natural question."},
            {"key": "smoking_link", "label": "what smoking does", "direction": "Ask what smoking seems to do for the patient in that family or relationship moment. Keep it concrete and stay on family/relationship."},
            {"key": "pattern_note", "label": "pattern note", "direction": "Clarify whether the family-smoking pattern feels like a fast emotional spike or a learned automatic pattern. Stay strictly on family/relationship."},
            {"key": "stuck_reason", "label": "why it is hard to change", "direction": "Ask what keeps the family-smoking pattern going right now. Stay strictly on family/relationship and ask one short natural question."},
        ]
    if factor == "money":
        return [
            {"key": "situation", "label": "money situation", "direction": "Ask what kind of money pressure usually pulls the patient toward smoking. Stay strictly on money. Ask one short natural question."},
            {"key": "smoking_link", "label": "what smoking does", "direction": "Ask what smoking seems to do in that money-pressure moment. Stay strictly on money and keep it concrete."},
            {"key": "pattern_note", "label": "pattern note", "direction": "Clarify whether the money-smoking pattern feels like sudden panic or an ongoing strain that smoking has gotten tied to. Stay strictly on money."},
            {"key": "stuck_reason", "label": "why it is hard to change", "direction": "Ask what keeps the money-smoking pattern going right now. Stay strictly on money and ask one short natural question."},
        ]
    if factor == "social":
        return [
            {"key": "situation", "label": "social situation", "direction": "Ask what kind of social situation usually pulls the patient toward smoking. Stay strictly on social pressure or belonging, and ask one short natural question."},
            {"key": "smoking_link", "label": "what smoking does", "direction": "Ask what smoking seems to do for the patient in that social moment. Keep it concrete and strictly social."},
            {"key": "pattern_note", "label": "pattern note", "direction": "Clarify whether the social-smoking pattern feels like outside pressure or more like a learned social habit. Stay strictly on social."},
            {"key": "stuck_reason", "label": "why it is hard to change", "direction": "Ask what keeps the social-smoking pattern going right now. Stay strictly on social and ask one short natural question."},
        ]
    return [
        {"key": "situation", "label": "situation", "direction": "Ask what kind of moment usually pulls the patient toward smoking in this area. Ask one short natural question."},
        {"key": "smoking_link", "label": "what smoking does", "direction": "Ask what smoking seems to do for the patient in that moment. Keep it concrete and ask one short natural question."},
        {"key": "pattern_note", "label": "pattern note", "direction": "Clarify whether this feels like a quick spike or a learned pattern over time. Ask one short natural question."},
    ]

def new_factor_row(factor: str) -> Dict[str, Any]:
    keys = {spec["key"]: factor_key(spec["label"], spec["direction"]) for spec in factor_specs(factor)}
    return {"factor": factor, "keys": keys, "done": False, "status": "active", "skip_reason": ""}


def ensure_factor_row(session: Dict[str, Any], factor: str) -> None:
    rows = session["factor_table"]["rows"]
    if factor not in rows:
        rows[factor] = new_factor_row(factor)


def factor_done(row: Dict[str, Any]) -> bool:
    return all(cell["done"] for cell in row["keys"].values())


def first_unfinished_factor(session: Dict[str, Any]) -> Optional[str]:
    rows = session["factor_table"]["rows"]
    for factor in SOURCE_ORDER:
        row = rows.get(factor)
        if row and not row.get("done"):
            return factor
    return None


def next_factor_key(row: Dict[str, Any]) -> Optional[str]:
    for key, cell in row["keys"].items():
        if not cell["done"]:
            return key
    return None


def classify_treatment_feedback(text: str) -> str:
    low = normalize_text(text)
    if any(x in low for x in ["thanks", "thank you", "let's stop", "we can stop", "stop here", "enough for today", "that's enough"]):
        return "close"
    if any(x in low for x in ["how should i do", "how do i do", "how exactly", "more details", "details", "what do i do first", "what would that look like", "how can i actually do it"]):
        return "detail_request"
    if any(x in low for x in ["what do you mean", "i don't understand", "what does that mean"]):
        return "confused"
    if any(x in low for x in ["i don't know", "not sure what would help", "i have no idea", "don't know"]):
        return "dont_know"
    if any(x in low for x in POSITIVE) or any(x in low for x in ["fits", "that fits", "makes sense", "i can do that", "i could try", "i am willing", "maybe could try", "what should i do"]):
        return "accepted"
    if any(x in low for x in NEGATIVE) or any(x in low for x in [
        "doesn't work", "didn't work", "i tried before", "i tried these", "i said",
        "i don't think this could work", "small action doesn't work", "say something could help me",
        "write something could work", "silently label doesn't work", "these kind of small action doesn't work"
    ]):
        return "rejected"
    return "other"



def _known_intake_values(session: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.get("value") for k, v in session.get("intake_table", {}).items() if v.get("value")}


def generate_intake_question(slot: str, user_text: str, session: Dict[str, Any]) -> str:
    cell = session["intake_table"][slot]
    direction = cell.get("direction", "Ask one short natural intake question.")
    known_info = _known_intake_values(session)

    if client is None:
        return _dynamic_fallback_intake_question(slot, user_text, session)

    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clinical intake interviewer. "
                        "Ask exactly one short natural question. "
                        "Follow the patient's wording closely. "
                        "Do not sound like a rigid intake form. "
                        "Do not quote or rely on words the patient did not use unless necessary. "
                        "Do not summarize too much. "
                        "Do not ask multiple questions. "
                        "Be warm, direct, and human."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Patient just said: {user_text}\n\n"
                        f"Current intake slot: {slot}\n"
                        f"Question direction: {direction}\n"
                        f"Known intake info: {json.dumps(known_info, ensure_ascii=False)}"
                    ),
                },
            ],
            temperature=0.6,
            max_completion_tokens=80,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or _dynamic_fallback_intake_question(slot, user_text, session)
    except Exception:
        return _dynamic_fallback_intake_question(slot, user_text, session)

def generate_factor_question(factor: str, key: str, user_text: str, session: Dict[str, Any]) -> str:
    row = session["factor_table"]["rows"][factor]
    spec = row["keys"][key]
    direction = spec.get("direction", "Ask one short natural factor question.")
    known = {k: v.get("value") for k, v in row.get("keys", {}).items() if v.get("value")}

    if client is None:
        return _dynamic_fallback_factor_question(factor, key, user_text, session)

    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are collecting factor details for a therapy intake. "
                        "Ask exactly one natural question. "
                        "Stay only on the current factor. "
                        "Follow the patient's wording closely. "
                        "Do not drift into another factor. "
                        "Do not sound like a rigid template. "
                        "When the question could feel vague, include 2-4 short candidate possibilities inside the question so the patient can answer more easily. "
                        "Use the provided candidate examples only as options, not as a script. "
                        "Be warm, direct, and human."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Current factor: {factor}\n"
                        f"Current slot: {key}\n"
                        f"Question direction: {direction}\n"
                        f"Candidate examples to choose from if helpful: {json.dumps(factor_candidate_examples(factor, key), ensure_ascii=False)}\n"
                        f"Known details for this factor: {json.dumps(known, ensure_ascii=False)}\n"
                        f"Patient just said: {user_text}"
                    ),
                },
            ],
            temperature=0.6,
            max_completion_tokens=80,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or _dynamic_fallback_factor_question(factor, key, user_text, session)
    except Exception:
        return _dynamic_fallback_factor_question(factor, key, user_text, session)

def brief_factor_value(row: Dict[str, Any], key: str) -> str:
    cell = row.get("keys", {}).get(key, {})
    return (cell.get("value") or "").strip()


def factor_summary(row: Dict[str, Any]) -> str:
    vals = {k: v["value"] for k, v in row["keys"].items() if v["value"]}
    return json.dumps(vals, ensure_ascii=False)


# -----------------------------------------------------------------------------
# Strategy / label libraries for richer treatment planning
# These examples are distilled from common SUD clinical techniques, especially
# MI/MET, SFBT, relapse prevention, mindfulness-based relapse prevention,
# psychoeducation, and family/social support work.
# -----------------------------------------------------------------------------
STRATEGY_FAMILY_LIBRARY: Dict[str, Dict[str, Any]] = {
    "CBT": {
        "techniques": [
            "trigger-chain mapping",
            "thought-feeling-urge separation",
            "cognitive reframe of catastrophe thoughts",
            "coping menu instead of automatic smoking",
        ],
        "therapist_examples": [
            "Walk me through what happens in the seconds right before you smoke.",
            "What is the first thought that shows up there?",
            "What would change if pressure did not instantly become disaster?",
        ],
    },
    "Motivational Interviewing + coping skills": {
        "techniques": [
            "values elicitation",
            "change talk elicitation",
            "importance/confidence rulers",
            "link values to one practical next move",
        ],
        "therapist_examples": [
            "What matters most to you that smoking is getting in the way of?",
            "Why are you at that number and not lower?",
            "What would move you one point higher?",
        ],
    },
    "Behavioral Activation + structured routine": {
        "techniques": [
            "build one replacement routine",
            "activity substitution",
            "reduce idle/high-risk time",
            "attach the new routine to one exact trigger",
        ],
        "therapist_examples": [
            "What would you rather have your body do first in that moment?",
            "Which tiny routine would be easiest to repeat under pressure?",
            "What is the one trigger where we should practice this first?",
        ],
    },
    "Mindfulness-based intervention": {
        "techniques": [
            "urge observation / urge wave framing",
            "body-sensation tracking",
            "nonjudgmental noticing",
            "stay-with-the-moment before reacting",
        ],
        "therapist_examples": [
            "Can we treat the urge more like a wave than an order?",
            "What do you notice first in your body when the urge rises?",
            "What happens if you stay with it for one breath before deciding?",
        ],
    },
    "Relapse prevention": {
        "techniques": [
            "identify one high-risk trigger",
            "identify first warning sign",
            "if-then response plan",
            "backup response if the first one fails",
        ],
        "therapist_examples": [
            "Which situation is the highest-risk one right now?",
            "What is the first warning sign that tells you the chain is starting?",
            "If that first move fails, what is your backup?",
        ],
    },
    "Strength-based approach + SFBT": {
        "techniques": [
            "exception questions",
            "look for substance-free or delayed-use moments",
            "repeat what already worked a little",
            "scaling questions",
        ],
        "therapist_examples": [
            "Tell me about a time this was even a little less strong.",
            "What was different in that moment?",
            "What part of that could we repeat, even a little?",
        ],
    },
    "Family/social support involvement + self-compassion": {
        "techniques": [
            "support activation",
            "family communication / boundary support",
            "loneliness naming",
            "self-kindness instead of self-attack",
        ],
        "therapist_examples": [
            "Who could make this easier to carry with you instead of alone?",
            "What kind of space do you need in that family moment?",
            "How would you speak to yourself if you were not attacking yourself there?",
        ],
    },
    "Peer support + strengths": {
        "techniques": [
            "recovery support / mutual help",
            "belonging without smoking",
            "ask for backup from one safe person",
            "build on strengths already present",
        ],
        "therapist_examples": [
            "How could you stay connected without the cigarette doing that whole job?",
            "Is there one person who could back you up here?",
            "What already tells you that you can do this at least a little?",
        ],
    },
    "Psychoeducation + self-regulation": {
        "techniques": [
            "stress-urge loop explanation",
            "normalize craving under chronic stress",
            "translate understanding into one action step",
            "body support basics",
        ],
        "therapist_examples": [
            "Would it help to make sense of what stress is doing to your body here?",
            "How does it change things if the urge makes sense instead of feeling random?",
            "If you understood the loop better, what would be one different first move?",
        ],
    },
}


FAMILY_DIALOGUE_SNIPPETS: Dict[str, List[str]] = {
    "CBT": [
        "Therapist: Walk me through what happens right before you smoke. Patient: My boss blames me and I feel like everything is collapsing. Therapist: So the jump is pressure -> threat -> cigarette. Let’s work right at that jump.",
        "Therapist: What is the first thought that shows up there? Patient: I’m going to lose everything. Therapist: Let’s see if we can answer that thought without pretending the pressure is fake.",
    ],
    "Motivational Interviewing + coping skills": [
        "Therapist: What is the cigarette helping you protect there? Patient: My stability. Therapist: Good—then we want the next move to protect stability too, not just remove the cigarette.",
        "Therapist: On a 0–10 scale, how important is it to cut down at work? Patient: Maybe a 5. Therapist: Why a 5 and not a 2? What already tells you this matters?",
    ],
    "Behavioral Activation + structured routine": [
        "Therapist: What is the routine that keeps running there? Patient: Blamed -> leave desk -> smoke. Therapist: Then let’s build one routine that happens before smoking, always in that same spot.",
        "Therapist: Which tiny routine would be easiest to repeat under pressure? Patient: Walk to the sink first. Therapist: Good—now we attach that routine to one exact cigarette, not the whole day.",
    ],
    "Mindfulness-based intervention": [
        "Therapist: I’m not asking you to like the urge. I’m asking whether you can notice it as something moving through you instead of something deciding for you. Patient: Maybe. Therapist: Good—let’s stay with that for one breath.",
        "Therapist: What do you notice first in your body when the urge rises? Patient: My chest tightens. Therapist: Then that chest signal becomes the first thing we work with.",
    ],
    "Relapse prevention": [
        "Therapist: Which work situation is highest-risk? Patient: After my boss blames me. Therapist: Good—then that becomes the trigger for the whole plan.",
        "Therapist: If that trigger hits, what is your first move? Patient: Walk to the sink. Therapist: And if that is not enough, what is move number two?",
    ],
    "Strength-based approach + SFBT": [
        "Therapist: Tell me about a time this urge was even a little less strong. Patient: One time I walked away before smoking. Therapist: What was different then, and what part of that could we repeat?",
        "Therapist: What is already helping even a little? Patient: Music sometimes helps me settle. Therapist: Then let’s build from what is already alive instead of starting from zero.",
    ],
    "Family/social support involvement + self-compassion": [
        "Therapist: If the cigarette is partly doing the job of comfort, what else feels even slightly believable as comfort? Patient: Texting one person maybe. Therapist: Good—then we work with that instead of asking you to force something fake.",
        "Therapist: What kind of space do you need in that family moment? Patient: Just one minute away. Therapist: Then we make the step-away itself the support move.",
    ],
    "Peer support + strengths": [
        "Therapist: How could you stay connected without the cigarette doing that whole job? Patient: I could still go outside with them. Therapist: Good—that is connection without smoking, which is different from isolation.",
        "Therapist: Is there one person who could back you up here? Patient: Maybe one friend. Therapist: Then that person becomes part of the plan, not an afterthought.",
    ],
    "Psychoeducation + self-regulation": [
        "Therapist: Chronic stress can put your body into alarm, and the cigarette starts to feel like the fastest exit. Patient: That actually makes sense. Therapist: Good—then we use that understanding to choose one different first move.",
        "Therapist: If the urge makes more sense, what changes? Patient: I feel less crazy. Therapist: Exactly—and then we can work with it more concretely.",
    ],
}

STRATEGY_FAMILY_TO_LABELS: Dict[str, List[str]] = {
    "CBT": ["trigger_chain_mapping", "cognitive_reframe", "problem_separation", "practical_coping"],
    "Motivational Interviewing + coping skills": ["values_connection", "change_talk", "importance_confidence", "practical_coping"],
    "Motivational Interviewing (MI)": ["values_connection", "change_talk", "importance_confidence", "decisional_balance"],
    "Behavioral Activation + structured routine": ["routine_replacement", "activity_substitution", "implementation_planning", "body_support"],
    "Mindfulness-based intervention": ["urge_observation", "surge_regulation", "delay_and_interrupt", "body_sensation_tracking"],
    "Relapse prevention": ["trigger_identification", "implementation_planning", "backup_plan", "crisis_plan"],
    "Harm reduction + grounding": ["surge_regulation", "delay_and_interrupt", "safer_context_shift", "high_risk_moment_minimization"],
    "Harm reduction": ["surge_regulation", "delay_and_interrupt", "safer_context_shift", "high_risk_moment_minimization"],
    "Peer support + strengths": ["connection_without_smoking", "community_connection", "boundary_support", "strength_exception"],
    "Peer support programs + meaning": ["community_connection", "connection_without_smoking", "purpose_building", "support_activation"],
    "Family/social support involvement + self-compassion": ["loneliness_support", "comfort_replacement", "support_activation", "self_compassion"],
    "Mindfulness-based intervention + emotion regulation": ["surge_regulation", "space_without_smoking", "urge_observation", "self_compassion"],
    "Strength-based approach + SFBT": ["strength_exception", "strength_repetition", "preferred_future", "scaling_question"],
    "Psychoeducation + self-regulation": ["psychoeducation", "understanding_to_action", "body_support"],
    "MI + coping skills": ["values_connection", "change_talk", "practical_coping", "implementation_planning"],
}

LABEL_LIBRARY: Dict[str, Dict[str, Any]] = {
    "delay_and_interrupt": {
        "purpose": "slow the automatic smoking chain for a moment before the cigarette happens",
        "examples": ["three-word note", "ten-second pause", "one long exhale", "count to ten", "water first", "two-minute delay"],
        "dialogue_examples": [
            "We are not trying to erase the urge; we are trying to slow the chain down a little.",
            "If you only had to interrupt it for ten seconds, what would be the least impossible way to do that?",
        ],
    },
    "cognitive_reframe": {
        "purpose": "loosen the jump from pressure to catastrophe or from urge to certainty",
        "examples": ["pressure-not-proof sentence", "shorter grounding sentence", "name the fear more directly", "desk-contact cue"],
        "dialogue_examples": [
            "What is your mind saying at the exact moment pressure turns into disaster?",
            "How could we answer that thought without pretending the pressure is fake?",
        ],
    },
    "problem_separation": {
        "purpose": "separate the real problem from the cigarette so the cigarette is not treated like the solution",
        "examples": ["money problem not cigarette solution", "map the blur into one concrete number", "name fear before acting"],
        "dialogue_examples": [
            "Can we keep the problem the problem here, instead of letting the cigarette become the answer to it?",
            "What is the concrete problem right now, separate from the urge?",
        ],
    },
    "practical_coping": {
        "purpose": "find one concrete move that actually helps in the real trigger moment",
        "examples": ["one repeatable protection move", "one body-based interruption", "one small money-facing move", "one support action"],
        "dialogue_examples": [
            "What would feel genuinely useful there, not just something that sounds good on paper?",
            "What is the smallest move that still feels like real help in that moment?",
        ],
    },
    "routine_replacement": {
        "purpose": "give the trigger a competing routine so smoking is not the first automatic move every time",
        "examples": ["water-first routine", "stand-up-first rule", "location rule", "sink-first routine"],
        "dialogue_examples": [
            "What routine is running now, and what would you want to run first instead?",
            "Which tiny routine would be easiest to repeat when the same trigger shows up again?",
        ],
    },
    "implementation_planning": {
        "purpose": "make the new move specific enough that it can really happen",
        "examples": ["pick one exact trigger", "if-then plan", "visible cue", "picture the scene", "backup plan"],
        "dialogue_examples": [
            "What exact moment do we want to practice on first?",
            "If that moment happens, what is the first move you want to try?",
        ],
    },
    "urge_observation": {
        "purpose": "notice the urge as an event or wave instead of a command",
        "examples": ["urge-wave sentence", "one body sensation", "name the wave", "one-breath noticing"],
        "dialogue_examples": [
            "Can we treat the urge more like something moving through you than something deciding for you?",
            "What do you notice first in your body when it rises?",
        ],
    },
    "surge_regulation": {
        "purpose": "lower the body alarm slightly when stress or emotion hits fast",
        "examples": ["cold-water reset", "feet-on-floor reset", "one-minute exit", "hands-still pause"],
        "dialogue_examples": [
            "What helps your body come down even 5 percent when the surge hits?",
            "Which kind of reset feels least artificial to you?",
        ],
    },
    "space_without_smoking": {
        "purpose": "create emotional or relational space without making the cigarette do that whole job",
        "examples": ["two-minute step-away", "short boundary line", "bathroom and cold water", "sit in another room briefly"],
        "dialogue_examples": [
            "If what you really need there is space, how could you get a little of that without handing it all to the cigarette?",
            "What kind of step-away would feel most believable in that moment?",
        ],
    },
    "loneliness_support": {
        "purpose": "reduce the sense of being alone in the moment so the cigarette is not the only comfort",
        "examples": ["lonely-moment line", "tiny support text", "sit near connection", "reach out briefly"],
        "dialogue_examples": [
            "If the urge is partly about feeling alone, what would make you even slightly less alone in that moment?",
            "Who or what could share a little of that load besides the cigarette?",
        ],
    },
    "comfort_replacement": {
        "purpose": "replace the comfort job of the cigarette with something emotionally believable",
        "examples": ["tea/shower/blanket/music", "support contact", "self-kind line", "small soothing ritual"],
        "dialogue_examples": [
            "What kind of comfort would your body actually believe there?",
            "What is the least fake comfort move you could imagine trying?",
        ],
    },
    "connection_without_smoking": {
        "purpose": "stay connected socially without making smoking the price of belonging",
        "examples": ["go with them but do not light up", "hold a drink", "stay in the conversation", "short refusal-with-connection script"],
        "dialogue_examples": [
            "How could you stay with people without the cigarette doing that whole job?",
            "What would connection without smoking look like for one minute?",
        ],
    },
    "boundary_support": {
        "purpose": "make refusal feel more supported and less isolating",
        "examples": ["practice the line ahead of time", "ask one friend for backup", "stay briefly then step away"],
        "dialogue_examples": [
            "What would make saying no feel less lonely?",
            "Who or what would make the boundary easier to hold?",
        ],
    },
    "community_connection": {
        "purpose": "build belonging in places that do not depend on smoking",
        "examples": ["support group option", "purpose activity", "one-person connection map", "one small first step toward community"],
        "dialogue_examples": [
            "Where could belonging come from if smoking were not carrying that whole role?",
            "What would be the smallest first step toward that kind of connection?",
        ],
    },
    "strength_exception": {
        "purpose": "find moments where the pattern was already weaker and learn from them",
        "examples": ["exception question", "what helped a little", "least-bad non-smoking move"],
        "dialogue_examples": [
            "Tell me about a time this was even a little less strong.",
            "What was different in that moment?",
        ],
    },
    "strength_repetition": {
        "purpose": "repeat what has already shown some life instead of inventing everything from scratch",
        "examples": ["repeat the exception", "strength reminder", "plan the repeat"],
        "dialogue_examples": [
            "What part of that could you repeat, even a little?",
            "How could we make that small success easier to use again?",
        ],
    },
    "psychoeducation": {
        "purpose": "make the urge and stress loop more understandable so shame goes down and choice goes up",
        "examples": ["stress-loop explanation", "urge makes sense under chronic stress", "map stress-body-urge"],
        "dialogue_examples": [
            "Would it help to make sense of what stress is doing to your body here?",
            "How does the urge look if we read it as a stress pattern instead of a personal failure?",
        ],
    },
    "understanding_to_action": {
        "purpose": "turn understanding into one concrete next move in the moment",
        "examples": ["insight-first move", "explain-then-pause", "insight-and-number move"],
        "dialogue_examples": [
            "If that explanation is true, what would be one different first move?",
            "How could that understanding help you choose the next 10 seconds differently?",
        ],
    },
    "body_support": {
        "purpose": "reduce the background strain that makes urges louder and harder to interrupt",
        "examples": ["eat before a predictable urge", "earlier sleep", "short walk", "one proper meal"],
        "dialogue_examples": [
            "Are urges louder when you are hungry, wiped out, or running on fumes?",
            "Which body-support move would make the biggest difference for the least effort?",
        ],
    },
    "trigger_identification": {
        "purpose": "identify the exact high-risk trigger or first warning sign to target",
        "examples": ["pick one trigger", "name the first warning sign", "choose one predictable cigarette"],
        "dialogue_examples": [
            "Which exact situation is the high-risk one right now?",
            "What is the first sign that tells you the chain is starting?",
        ],
    },
    "change_talk": {
        "purpose": "draw out the patient’s own reasons, desire, ability, or need for change",
        "examples": ["looking back question", "looking forward question", "what worries you most", "what else"],
        "dialogue_examples": [
            "What worries you most about where this goes if nothing changes?",
            "If things did begin to change, what would you want your life to look more like?",
        ],
    },
    "importance_confidence": {
        "purpose": "assess readiness and build motivation one step at a time",
        "examples": ["0-10 importance ruler", "0-10 confidence ruler", "why this number and not lower", "what moves it up one point"],
        "dialogue_examples": [
            "On a scale from 0 to 10, how important does this feel right now?",
            "Why are you at that number and not lower? What would move it up by one point?",
        ],
    },
    "decisional_balance": {
        "purpose": "weigh what smoking gives and what it costs, without arguing",
        "examples": ["reasons to continue", "reasons to change", "what you would gain", "what you would lose"],
        "dialogue_examples": [
            "What does smoking still do for you that makes it hard to let go of?",
            "What is it costing you that feels hardest to ignore?",
        ],
    },
    "activity_substitution": {
        "purpose": "replace cigarette-linked time or triggers with activities that compete for attention and reward",
        "examples": ["short walk", "music", "art", "sports", "volunteering", "hands-on hobby"],
        "dialogue_examples": [
            "What kind of activity changes your state enough that the urge has less room?",
            "What could compete for your hands, attention, or reward system right there?",
        ],
    },
    "safer_context_shift": {
        "purpose": "change the immediate context so the urge is less tied to the usual smoking setup",
        "examples": ["step into a different room", "go to sink/bathroom", "sit in a non-smoking place", "hands occupied"],
        "dialogue_examples": [
            "If the room or setup changed, would the urge feel any different?",
            "What context change gives you the cleanest break from the usual smoking path?",
        ],
    },
    "high_risk_moment_minimization": {
        "purpose": "reduce harm in moments when stopping completely feels unrealistic",
        "examples": ["short delay before smoking", "lower-exposure context shift", "one-cigarette target instead of whole day"],
        "dialogue_examples": [
            "If full stopping is too far away in that moment, what would reduce the damage right now?",
            "What is the smallest version of control that still counts in this high-risk moment?",
        ],
    },
    "backup_plan": {
        "purpose": "prepare what to do if the first response does not help enough",
        "examples": ["if first move fails then second move", "two-step plan only", "backup contact or place"],
        "dialogue_examples": [
            "If your first move is not enough, what is move number two?",
            "What backup would keep the whole moment from collapsing?",
        ],
    },
    "crisis_plan": {
        "purpose": "make a plan for very intense trigger moments before they happen",
        "examples": ["emergency contact", "leave-the-scene option", "top 3 actions list"],
        "dialogue_examples": [
            "In the really bad version of this moment, what would you want your crisis plan to be?",
            "Who, where, and what are the first three steps if things spike fast?",
        ],
    },
    "social_pressure_notice": {
        "purpose": "make belonging pressure visible so it is not completely automatic",
        "examples": ["belonging-pressure label", "after-the-moment note", "ten-second social pause"],
        "dialogue_examples": [
            "What is the social pressure asking you to do in that exact moment?",
            "Can we call it pressure first, before it turns into automatic smoking?",
        ],
    },
    "self_compassion": {
        "purpose": "reduce shame and self-attack so the patient can restart without collapse",
        "examples": ["painful-moment line", "self-kindness cue", "compassionate restart"],
        "dialogue_examples": [
            "How would you talk to yourself here if you were not attacking yourself?",
            "What would a compassionate restart sound like after a hard moment?",
        ],
    },
    "purpose_building": {
        "purpose": "create recovery-motivating goals and sources of meaning that compete with smoking",
        "examples": ["vision of life without smoking", "one meaningful contribution", "one purpose activity"],
        "dialogue_examples": [
            "What kind of life are you trying to move toward that smoking keeps crowding out?",
            "What would feel meaningful enough to compete with this habit, even a little?",
        ],
    },
    "support_activation": {
        "purpose": "bring another person or support structure into the moment instead of carrying it alone",
        "examples": ["text one safe person", "ask for backup", "identify one support option"],
        "dialogue_examples": [
            "Who could carry a little of this with you instead of you doing it alone?",
            "What support would actually feel usable, not just ideal?",
        ],
    },
    "values_connection": {
        "purpose": "connect the urge to something important the patient is trying to protect or move toward",
        "examples": ["what am I trying to protect", "this urge shows what I'm scared of", "name the value underneath it"],
        "dialogue_examples": [
            "What is the cigarette trying to protect for you in that moment?",
            "If this urge is about protection, what exactly is it protecting—stability, control, income, connection?",
        ],
    },
    "emotion_notice": {
        "purpose": "name the emotional hit more clearly so smoking is not carrying the whole feeling blindly",
        "examples": ["one-word label", "silent label", "strongest-feeling pause"],
        "dialogue_examples": [
            "What is the strongest feeling in the first few seconds there?",
            "If you had to name the feeling in one word, what would it be?",
        ],
    },
}

def render_family_examples(family: str) -> str:
    fam = STRATEGY_FAMILY_LIBRARY.get(family, {})
    labels = STRATEGY_FAMILY_TO_LABELS.get(family, [])
    parts = []
    techniques = fam.get("techniques", [])[:3]
    if techniques:
        parts.append("Common techniques here include " + ", ".join(techniques) + ".")
    examples = fam.get("therapist_examples", [])[:2]
    if examples:
        parts.append("Typical therapist moves sound like: " + " | ".join(examples))
    snippets = FAMILY_DIALOGUE_SNIPPETS.get(family, [])[:1]
    if snippets:
        parts.append("A more concrete dialogue example looks like: " + snippets[0])
    if labels:
        label_bits = []
        for label in labels[:3]:
            lib = LABEL_LIBRARY.get(label)
            if lib:
                label_bits.append(f"{label}: " + ", ".join(lib.get("examples", [])[:2]))
        if label_bits:
            parts.append("Usable examples: " + " | ".join(label_bits))
    return (" Examples for this strategy family: " + " ".join(parts)) if parts else ""


def render_label_examples(label: str) -> str:
    lib = LABEL_LIBRARY.get(label, {})
    if not lib:
        return ""
    parts = []
    if lib.get("purpose"):
        parts.append("Purpose: " + lib["purpose"] + ".")
    ex = lib.get("examples", [])[:5]
    if ex:
        parts.append("Examples: " + ", ".join(ex) + ".")
    de = lib.get("dialogue_examples", [])[:3]
    if de:
        parts.append("Therapist phrasing can sound like: " + " | ".join(de))
    return " Some real examples of this kind of move: " + " ".join(parts)


def is_patient_generated_candidate(text: str) -> bool:
    low = normalize_text(text)
    if not low:
        return False
    verdict = classify_treatment_feedback(text)
    if verdict in {"accepted", "rejected", "confused", "detail_request", "close", "dont_know"}:
        return False
    negative_phrases = [
        "don't think", "doesn't help", "doesn't work", "not work", "can't help",
        "couldn't help", "not realistic", "too small", "doesn't feel right", "no"
    ]
    if any(p in low for p in negative_phrases):
        return False
    if len(low.split()) <= 2:
        return False
    return True

# -----------------------------------------------------------------------------
# Treatment schema
# -----------------------------------------------------------------------------
def method_obj(method_id: str, label: str, title: str, instruction: str, detail: str, implementation: str) -> Dict[str, Any]:
    return {
        "method_id": method_id,
        "label": label,
        "title": title,
        "instruction": instruction,
        "detail": detail,
        "implementation": implementation,
        "status": "candidate",
        "rejected_reason": "",
        "implementation_started": False,
        "patient_generated": False,
        "accept_count": 0,
        "reject_count": 0,
        "mentioned_count": 0,
    }

def patient_method_obj(method_id: str, label: str, patient_text: str) -> Dict[str, Any]:
    return {
        "method_id": method_id,
        "label": label,
        "title": "Patient-generated option",
        "instruction": f"Let’s use your version for this: {patient_text}.",
        "detail": "We’ll keep it tied to one concrete trigger moment instead of trying to force it everywhere.",
        "implementation": "Pick one exact trigger this week and do your version right before the cigarette. Keep it to that one moment to start. Then we’ll see what happened.",
        "status": "active",
        "rejected_reason": "",
        "implementation_started": False,
        "patient_generated": True,
        "accept_count": 0,
        "reject_count": 0,
        "mentioned_count": 0,
    }

def render_family_dialogue_examples(family: str, limit: int = 2) -> str:
    info = STRATEGY_FAMILY_LIBRARY.get(family, {})
    items = info.get("therapist_examples", [])[:limit]
    if not items:
        return ""
    return " A few ways therapists often work from this direction are: " + "; ".join(items) + "."

def render_label_dialogue_examples(label: str, limit: int = 2) -> str:
    info = LABEL_LIBRARY.get(label, {})
    items = info.get("dialogue_examples", [])[:limit]
    if not items:
        return ""
    return " A few ways this kind of conversation can sound are: " + "; ".join(items) + "."
def update_semantic_anchor(session: Dict[str, Any], label: str, patient_text: str) -> None:
    patient_text = (patient_text or "").strip()
    if not patient_text:
        return
    replacement_goal = ""
    if label == "values_connection":
        replacement_goal = "find a non-smoking way to protect what matters here"
    elif label in {"space_without_smoking", "loneliness_support", "comfort_replacement"}:
        replacement_goal = "find a non-smoking way to meet the same emotional need"
    elif label in {"connection_without_smoking", "boundary_support", "community_connection"}:
        replacement_goal = "find a non-smoking way to stay connected or supported"
    elif label in {"problem_separation", "practical_coping", "routine_replacement"}:
        replacement_goal = "find a non-smoking move that still feels useful in the real moment"
    else:
        replacement_goal = "carry the same need into a steadier non-smoking response"
    session["treatment_table"]["semantic_anchor"] = {
        "theme": patient_text,
        "patient_words": patient_text,
        "source_label": label,
        "replacement_goal": replacement_goal,
    }


def render_anchor_bridge(session: Dict[str, Any]) -> str:
    anchor = session.get("treatment_table", {}).get("semantic_anchor", {})
    theme = (anchor.get("theme") or "").strip()
    goal = (anchor.get("replacement_goal") or "").strip()
    if not theme:
        return ""
    if goal:
        return f" Earlier you named {theme} as the important thing here, so I want to keep this tied to {goal}."
    return f" Earlier you named {theme} as the important thing here, so I want to keep this tied to that."


def step_obj(step_id: str, title: str, rationale: str, intervention_label: str, label_explainer: str, suggested_methods: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "step_id": step_id,
        "title": title,
        "rationale": rationale,
        "intervention_label": intervention_label,
        "label_explainer": label_explainer,
        "suggested_methods": suggested_methods,
        "active_method_index": 0,
        "status": "active",
        "patient_generated_option": "",
        "asked_for_patient_option": False,
        "patient_option_ask_count": 0,
    }


def strategy_obj(strategy_id: str, name: str, family: str, target: str, pitch: str, strategy_brief: str, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    primary_label = steps[0]["intervention_label"] if steps else ""
    return {
        "strategy_id": strategy_id,
        "name": name,
        "family": family,
        "target": target,
        "pitch": pitch,
        "strategy_brief": strategy_brief,
        "steps": steps,
        "primary_label": primary_label,
        "active_step_index": 0,
        "status": "candidate",
        "accepted": False,
        "needs_pitch": False,
        "implementation_mode": False,
        "last_feedback_type": "pending",
    }

def factor_treatment_obj(factor_id: str, strategies: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "factor_id": factor_id,
        "status": "candidate",
        "strategies": strategies,
        "active_strategy_index": 0,
        "accepted_strategy_count": 0,
        "required_accepted_strategies": 2,
        "can_exit_factor": False,
        "used_labels": [s.get("primary_label", "") for s in strategies if s.get("primary_label")],
        "round_index": 1,
        "failed_rounds": 0,
        "succeeded_rounds": 0,
    }

def regenerate_factor_strategies(session: Dict[str, Any], factor_id: str) -> bool:
    """Regenerate a fresh trio of strategies for the same factor after a full failed round."""
    t = session["treatment_table"]
    factor_obj = t.get("factors", {}).get(factor_id)
    row = session.get("factor_table", {}).get("rows", {}).get(factor_id)
    if not factor_obj or not row:
        return False

    fresh = build_factor_strategies(factor_id, row)[:3]
    fresh = enforce_unique_method_labels_within_factor(fresh)
    if len(fresh) < 3:
        return False

    labels = [s.get("primary_label", "") for s in fresh if s.get("primary_label")]
    if len(labels) != len(set(labels)):
        return False

    factor_obj["strategies"] = fresh
    factor_obj["active_strategy_index"] = 0
    factor_obj["used_labels"] = [s.get("primary_label", "") for s in fresh if s.get("primary_label")]
    factor_obj["round_index"] = factor_obj.get("round_index", 1) + 1
    factor_obj["failed_rounds"] = factor_obj.get("failed_rounds", 0) + 1
    factor_obj["status"] = "active"

    for i, s in enumerate(fresh):
        s["status"] = "active" if i == 0 else "candidate"
        s["needs_pitch"] = (i == 0)

    t["active_factor"] = factor_id
    t["transition_note"] = ""
    t["generation_round"] = t.get("generation_round", 1) + 1
    return True


def build_analysis_summary(session: Dict[str, Any]) -> str:
    pieces = []
    for factor in SOURCE_ORDER:
        row = session["factor_table"]["rows"].get(factor)
        if row and row.get("done"):
            situation = brief_factor_value(row, "situation")
            link = brief_factor_value(row, "smoking_link")
            stuck = brief_factor_value(row, "stuck_reason") or brief_factor_value(row, "pattern_note")
            if situation or link or stuck:
                pieces.append(f"{factor}: {situation}; smoking seems to {link}; this stays in place because {stuck}")
    if not pieces:
        return "Smoking seems tied to a few sources of pressure, and we are still mapping the pattern."
    return "Here is the pattern I am hearing: " + " | ".join(pieces)

# -----------------------------------------------------------------------------
# Rich strategy inventory
# -----------------------------------------------------------------------------
def build_factor_strategies(factor: str, row: Dict[str, Any]) -> List[Dict[str, Any]]:
    situation = brief_factor_value(row, "situation") or factor
    link = brief_factor_value(row, "smoking_link") or "get relief"
    stuck = brief_factor_value(row, "stuck_reason") or brief_factor_value(row, "pattern_note") or "habit"

    def one_step_strategy(strategy_id: str, name: str, family: str, pitch: str, strategy_brief: str,
                          step_id: str, step_title: str, rationale: str, label: str, explainer: str,
                          methods: List[Dict[str, Any]]) -> Dict[str, Any]:
        return strategy_obj(
            strategy_id,
            name,
            family,
            factor,
            pitch,
            strategy_brief,
            [step_obj(step_id, step_title, rationale, label, explainer, methods)],
        )

    if factor == "work":
        return [
            one_step_strategy(
                "work_values", "Work-values and protection plan", "Motivational Interviewing + coping skills",
                "One direction I’d start with is the work side of this, especially what the cigarette is trying to protect for you when pressure hits.",
                "MI + coping skills: name what must be protected, then build a non-smoking way to protect it.",
                "work_values_step1", "Protect what matters without the cigarette",
                f"It sounds like the work trigger may be {situation}, and the cigarette may be stepping in because it feels like it helps you {link}.",
                "values_connection",
                "This step is about naming exactly what the cigarette is helping you hold onto there — for example keeping going, holding it together, or staying steady — and then choosing a concrete non-smoking version of that.",
                [
                    method_obj("work_values_m1", "lock_screen_cue", "Lock-screen cue",
                               "Pick one short cue that names what matters — for example 'calm first, keep going' — and put it on your phone screen or a sticky note where you can see it when work pressure hits. Would that be worth trying?",
                               "The cue should be 2-5 words only and in the patient's own language.",
                               "Set it up before the workday. Use it in the exact boss-pressure moment before deciding about the cigarette."),
                    method_obj("work_values_m2", "protection_question", "Protection question",
                               "Before one work cigarette this week, ask yourself one quick question: 'What am I trying to protect right now — keep going, staying steady, or something else?' Would you be willing to try that once?",
                               "The point is not to stop smoking by force. It is to name the real job the cigarette is doing in that moment.",
                               "Use it one time in the moment when the work trigger hits."),
                    method_obj("work_values_m3", "keep_going_card", "Keep-going card",
                               "Write one line you can carry with you at work, like 'calm down first so I can keep going,' and look at it before one predictable work cigarette. Could you try that?",
                               "This keeps the plan tied to the patient's exact language rather than a generic coping sentence.",
                               "Use it only for one predictable work-triggered cigarette this week."),
                ],
            ),
            one_step_strategy(
                "work_plan", "Work-trigger action plan", "Relapse prevention",
                "A second work direction is to make one exact plan for the high-risk moment instead of trying to solve every cigarette at once.",
                "Relapse prevention: choose one work trigger, one first move, and one backup move.",
                "work_plan_step1", "Build one if-then plan for the work trigger",
                f"The most useful place to intervene may be the exact moment when {situation} happens and the urge feels immediate.",
                "implementation_planning",
                "This step is about deciding in advance what happens first in that exact trigger, so the moment is not left completely to autopilot.",
                [
                    method_obj("work_plan_m1", "if_then_sink_plan", "If-then sink plan",
                               "Build one exact plan: 'If my boss blames me and I feel the urge, then I walk to the sink before deciding about the cigarette.' Would that be realistic enough to test once?",
                               "The plan needs one trigger and one first action only.",
                               "Say the if-then plan to yourself now, then use it the next time that exact trigger happens."),
                    method_obj("work_plan_m2", "visible_cue_plan", "Visible cue plan",
                               "Choose one visible cue for that work trigger — a water bottle, a sticky note, or a note in your computer background — that reminds you what to do first. Which cue feels easiest to set up?",
                               "A visible cue can make the plan easier to remember under stress.",
                               "Set the cue up before the next workday and tie it to one exact trigger."),
                    method_obj("work_plan_m3", "backup_move_plan", "Backup move plan",
                               "Pick one backup move if the first move is not enough: for example sink first, then one minute outside before deciding. Would it help to have that second step ready?",
                               "Backup planning lowers the feeling that one failed move means the whole plan failed.",
                               "Keep it to two steps only: a first move and one backup move."),
                ],
            ),
            one_step_strategy(
                "work_routine", "Work-routine replacement plan", "Behavioral Activation + structured routine",
                "A third work direction is to change the routine that currently runs before the cigarette, so smoking is not the very first move every time.",
                "Behavioral activation + routine: give the work urge a new concrete routine before the cigarette.",
                "work_routine_step1", "Replace the first move in the work routine",
                f"When {situation} happens, the same smoking routine may be kicking in automatically.",
                "routine_replacement",
                "This step is about choosing one concrete action that always happens before the cigarette in that work scenario.",
                [
                    method_obj("work_routine_m1", "walk_to_sink_routine", "Walk-to-sink routine",
                               "For one predictable work cigarette this week, make your first move walking to the sink before you decide anything else. Would that be realistic?",
                               "This is a location-based routine change, not just a thought exercise.",
                               "Use it with one exact work trigger only."),
                    method_obj("work_routine_m2", "stand_up_first_routine", "Stand-up-first routine",
                               "A simpler work routine could be: every time this one work urge hits, stand up first before you decide about smoking. Could you try that on one specific cigarette this week?",
                               "The new routine only needs one physical move to start.",
                               "Attach it to one predictable work-triggered cigarette."),
                    method_obj("work_routine_m3", "one_minute_outside_routine", "One-minute outside routine",
                               "Or make the first routine step one minute outside with no cigarette, then decide. Does that feel more workable than trying to stop the urge inside the same spot?",
                               "This is a routine change in sequence and location.",
                               "Use it with one specific work trigger instead of every cigarette."),
                ],
            ),
        ]

    if factor == "family":
        return [
            one_step_strategy(
                "family_space", "Family-space plan", "Family/social support involvement",
                "One place I’d start on the family side is with the need for space, because smoking may be carrying that job when arguments or misunderstandings hit.",
                "Family/support: create believable space without handing the whole moment to the cigarette.",
                "family_space_step1", "Create space without smoking",
                f"It sounds like when {situation} happens, the cigarette may be helping create distance or space because it feels like it helps you {link}.",
                "space_without_smoking",
                "This step is about building one believable way to get space first, before the cigarette takes over that whole job.",
                [
                    method_obj("family_space_m1", "bathroom_reset", "Bathroom reset",
                               "In one family-triggered moment this week, step into the bathroom for two minutes before deciding about the cigarette. Would that feel believable enough to try?",
                               "The point is not perfection. It is to get space first in a way that can actually happen at home.",
                               "Use it in one exact family argument or misunderstanding moment."),
                    method_obj("family_space_m2", "need_a_minute_line", "Need-a-minute line",
                               "Use one short line like 'I need ten minutes' and then leave the room before deciding about the cigarette. Could that work in one real moment this week?",
                               "The line should be short and repeatable, not a full explanation.",
                               "Pair the line with physically leaving the room for a few minutes."),
                    method_obj("family_space_m3", "porch_or_doorway_minute", "Porch or doorway minute",
                               "A smaller version is to step to the doorway, porch, or hall for one minute with no cigarette first, then decide. Would that fit better?",
                               "This gives the body and conversation a short separation without requiring a big exit.",
                               "Use it in one real family-triggered moment."),
                ],
            ),
            one_step_strategy(
                "family_comfort", "Family-comfort replacement plan", "Self-compassion + coping skill development",
                "A second family direction is to find something that can comfort you a little in that moment, so the cigarette is not carrying all of that job by itself.",
                "Self-compassion + coping skills: build one believable comfort move that is not the cigarette.",
                "family_comfort_step1", "Replace cigarette-as-comfort",
                f"When {situation} happens, smoking may be stepping in because it feels like one fast way to {link}.",
                "comfort_replacement",
                "This step is about finding one comfort move that your body will actually believe in the moment, even if it is small.",
                [
                    method_obj("family_comfort_m1", "hot_mug_or_tea", "Hot mug or tea",
                               "Choose one comfort move for one family-triggered urge this week: hold a hot mug or make tea before you decide about the cigarette. Would that feel believable enough to try?",
                               "The comfort move should feel physically real, not just theoretical.",
                               "Use it once in a specific family-triggered moment."),
                    method_obj("family_comfort_m2", "music_first", "Music first",
                               "A second option is one song first before the cigarette when family stress hits. Would that be more natural for you?",
                               "Pick one specific song so the move is ready in advance.",
                               "Use the same song in one exact family-triggered moment."),
                    method_obj("family_comfort_m3", "wash_face_reset", "Wash-face reset",
                               "Or wash your face or hands before deciding about the cigarette in that family moment. Could that be your comfort-first move?",
                               "Some patients find a physical reset easier to believe than a purely verbal one.",
                               "Use it in one exact family-triggered moment."),
                ],
            ),
            one_step_strategy(
                "family_boundary", "Family-boundary support plan", "Coping skill development + assertive communication",
                "A third family direction is to support one clearer boundary in the moment, so the cigarette is not the only way to survive the interaction.",
                "Boundary support: prepare one short script and one physical follow-through.",
                "family_boundary_step1", "Use one short boundary in the family moment",
                f"When {situation} happens, the conversation may feel hard to stay in without something to help you keep your footing.",
                "boundary_support",
                "This step is about pairing one short boundary line with one concrete next action so the line is not left hanging in the air.",
                [
                    method_obj("family_boundary_m1", "return_in_ten_script", "Return-in-ten script",
                               "Try one short script like 'I need ten minutes and I’ll come back,' then actually step away. Would that feel usable in one family moment this week?",
                               "The power comes from pairing the line with the physical follow-through.",
                               "Use it in one exact family-triggered moment and set a timer if needed."),
                    method_obj("family_boundary_m2", "text_before_return_plan", "Text-before-return plan",
                               "A smaller version is: step away, send one short text to a safe person or to yourself, then decide what to do next. Would that fit better?",
                               "This adds support so the boundary does not feel like disappearing into nothing.",
                               "Use it in one real family-triggered moment."),
                    method_obj("family_boundary_m3", "practice_line_card", "Practice-line card",
                               "Write one boundary line on your phone now so you do not have to invent it in the argument. Could you do that and use it one time this week?",
                               "Prepared language is often easier to use than trying to improvise while upset.",
                               "Keep the line to one sentence and use it in one specific interaction."),
                ],
            ),
        ]

    if factor == "money":
        return [
            one_step_strategy(
                "money_problem", "Money-problem separation plan", "CBT",
                "One money direction is to stop letting the cigarette become the automatic answer to the money problem.",
                "CBT: separate the actual financial problem from the smoking response.",
                "money_problem_step1", "Keep the problem the problem",
                f"It sounds like when {situation} hits, smoking may feel like one quick way to {link}.",
                "problem_separation",
                "This step is about making the money problem concrete first, so the cigarette is not the only thing that feels immediate.",
                [
                    method_obj("money_problem_m1", "one_number_check", "One-number check",
                               "For one money-triggered urge this week, look at one exact number first — the balance, the next bill amount, or the due date — before deciding about the cigarette. Would that be realistic?",
                               "One number is enough. The goal is to replace blur with one concrete fact.",
                               "Use it in one exact money-triggered moment."),
                    method_obj("money_problem_m2", "next_step_note", "Next-step note",
                               "Or write one next money step first — for example 'call bank,' 'pay Friday,' or 'check balance' — before deciding about the cigarette. Could you try that once?",
                               "This separates the real task from the urge to escape it.",
                               "Use it in one exact money-triggered moment."),
                    method_obj("money_problem_m3", "money_problem_sentence", "Money-problem sentence",
                               "A third option is one sentence first: 'This is a money problem, not a cigarette solution.' Would that be worth trying once?",
                               "This is not magical thinking; it is a way to keep the problem clear.",
                               "Use it in one exact money-triggered moment."),
                ],
            ),
            one_step_strategy(
                "money_body", "Money-stress body support plan", "Psychoeducation + body support",
                "A second money direction is to reduce how hard the strain is hitting your body, because urges get louder when you are already running on fumes.",
                "Body support: use one small body-based support move around predictable money-stress urges.",
                "money_body_step1", "Support the body around the money trigger",
                f"When the money strain feels constant, your system may be so taxed that the cigarette feels like the fastest way to {link}.",
                "body_support",
                "This step is about lowering some of the body load that makes the urge louder, especially around predictable money-stress moments.",
                [
                    method_obj("money_body_m1", "eat_first_move", "Eat-first move",
                               "If a money-triggered urge tends to hit when you have not eaten, try eating something small before one predictable cigarette this week. Would that be realistic?",
                               "Body depletion often makes the urge harder to interrupt.",
                               "Use it before one predictable money-triggered cigarette."),
                    method_obj("money_body_m2", "short_walk_reset", "Short walk reset",
                               "A second option is a five-minute walk before one predictable money-triggered cigarette. Could that fit better?",
                               "This is not an exercise plan; it is a body-reset move tied to one urge.",
                               "Use it in one exact money-triggered moment."),
                    method_obj("money_body_m3", "sit_and_water_reset", "Sit-and-water reset",
                               "Or sit down and drink a full glass of water before one money-triggered cigarette. Would that be simple enough to test?",
                               "The goal is a concrete body reset, not a perfect solution.",
                               "Use it in one exact money-triggered moment."),
                ],
            ),
            one_step_strategy(
                "money_crisis", "Money-panic backup plan", "Relapse prevention + harm reduction",
                "A third money direction is to prepare a very small backup plan for the worst money-panic moments instead of improvising inside them.",
                "Relapse prevention + harm reduction: build a first move and a backup move for the money-panic moment.",
                "money_crisis_step1", "Create a backup plan for the panic spike",
                f"When the money pressure spikes, the moment may feel urgent enough that you need a ready-made plan rather than a new idea.",
                "crisis_plan",
                "This step is about deciding what happens first and second in a high-stress money moment so the whole moment does not collapse into automatic smoking.",
                [
                    method_obj("money_crisis_m1", "three_step_card", "Three-step card",
                               "Make a tiny three-step card for the money-panic moment: one person, one place, one first action. Would you be willing to set that up?",
                               "For example: text my brother, sit in the car, check the bill amount.",
                               "Keep the card on your phone and use it in the next panic spike."),
                    method_obj("money_crisis_m2", "first_move_backup_move", "First move + backup move",
                               "Choose one first move and one backup move for the money-panic moment — for example 'look at one number first, then go outside for one minute.' Would that help?",
                               "The plan only needs two moves.",
                               "Use it in one exact money-panic moment."),
                    method_obj("money_crisis_m3", "leave_the_scene_option", "Leave-the-scene option",
                               "If the panic is strongest in one place, choose one leave-the-scene option first — another room, outside, or the car — before deciding about the cigarette. Could that be your crisis step?",
                               "Sometimes context change is the fastest way to cut the panic intensity a little.",
                               "Use it only in the high-intensity money-panic moments."),
                ],
            ),
        ]

    if factor == "social":
        return [
            one_step_strategy(
                "social_connection", "Connection without smoking plan", "Peer support programs",
                "One social direction is to help you stay connected without making the cigarette do that whole job.",
                "Peer support: preserve connection while changing the smoking part of the routine.",
                "social_connection_step1", "Stay connected without lighting up",
                f"It sounds like in social situations such as {situation}, smoking may feel linked to fitting in or keeping the interaction going because it helps you {link}.",
                "connection_without_smoking",
                "This step is about changing one piece of the social routine while still protecting connection.",
                [
                    method_obj("social_connection_m1", "go_with_them_no_light_up_first_minute", "Go with them, no light-up first minute",
                               "For one social moment this week, go with them but do not light up for the first minute. Would that be a realistic place to start?",
                               "The goal is to keep the connection while changing one piece of the sequence.",
                               "Use it in one exact social-triggered moment."),
                    method_obj("social_connection_m2", "hands_busy_move", "Hands-busy move",
                               "A second option is to hold a drink, phone, or keys with both hands during the first minute instead of lighting up. Could that fit better?",
                               "Busy hands can reduce the automatic first cigarette in a group context.",
                               "Use it in one exact social-triggered moment."),
                    method_obj("social_connection_m3", "stay_in_conversation_move", "Stay-in-conversation move",
                               "Or stay in the conversation for one minute without stepping into the smoking part right away. Would that be workable?",
                               "This keeps the social connection while loosening the smoking link.",
                               "Use it in one exact social-triggered moment."),
                ],
            ),
            one_step_strategy(
                "social_community", "Non-smoking community plan", "Peer support + community connection",
                "A second social direction is to widen where belonging comes from, so smoking is not carrying all of that weight.",
                "Community connection: build one non-smoking source of belonging or support.",
                "social_community_step1", "Add one non-smoking source of belonging",
                "If belonging is part of what the cigarette is doing, it helps to make belonging bigger than the smoking circle.",
                "community_connection",
                "This step is about taking one concrete first step toward a connection that does not depend on smoking.",
                [
                    method_obj("social_community_m1", "text_one_safe_person", "Text one safe person",
                               "Text one non-smoking friend or one safe person this week and start one short conversation. Would that be a realistic first step?",
                               "This can be very small. The point is to widen connection, not fix everything socially at once.",
                               "Do it once this week, preferably before a predictable social-smoking situation."),
                    method_obj("social_community_m2", "look_up_one_group_or_class", "Look up one group or class",
                               "Look up one support group, class, or non-smoking activity this week — just look it up, no commitment yet. Could you do that?",
                               "The step is exploration, not commitment.",
                               "Do it once and save the option somewhere visible."),
                    method_obj("social_community_m3", "plan_one_non_smoking_hangout", "Plan one non-smoking hangout",
                               "Or plan one short non-smoking hangout with one person — coffee, lunch, a walk, or something similar. Would that fit better?",
                               "This creates a connection experience that is not built around smoking.",
                               "Set up just one small hangout."),
                ],
            ),
            one_step_strategy(
                "social_boundary", "Social-boundary support plan", "Coping skill development + assertive communication",
                "A third social direction is to prepare one short way of not automatically joining in, without making the whole moment feel like rejection.",
                "Boundary support: use one short refusal-with-connection script and one follow-through move.",
                "social_boundary_step1", "Use one short social script",
                f"When {situation} happens, not joining in right away may feel risky because of being left out or awkwardness.",
                "boundary_support",
                "This step is about choosing one short, believable script and pairing it with one concrete follow-through action.",
                [
                    method_obj("social_boundary_m1", "not_right_now_script", "Not-right-now script",
                               "Pick one line for one social moment this week: 'Not right now,' 'I’m good for now,' or 'I’ll come with you but I’m skipping this one.' Which one feels least impossible?", 
                               "The line should sound like something the patient could actually say.",
                               "Choose one script and use it in one exact social moment."),
                    method_obj("social_boundary_m2", "practice_the_line_ahead_of_time", "Practice the line ahead of time",
                               "If saying it in the moment feels hard, practice the line once before the social situation starts. Would that help?",
                               "Practice lowers the pressure of improvising under social stress.",
                               "Say the line out loud once before the event."),
                    method_obj("social_boundary_m3", "script_step_away_pair", "Script + step-away pair",
                               "Or pair the line with one action, like staying for a minute and then stepping away. Would that make it easier to hold the boundary?",
                               "The action helps the line feel less empty.",
                               "Use the line and the step-away together in one exact social moment."),
                ],
            ),
        ]

    return [
        one_step_strategy(
            f"{factor}_values", f"{factor.title()} values plan", "Motivational Interviewing + coping skills",
            "I want to start by getting very clear on what the cigarette is helping you hold onto in this part of your life.",
            "MI + coping skills: name what matters, then choose one non-smoking move tied to it.",
            f"{factor}_values_step1", "Protect what matters here",
            f"In this part of the pattern, smoking may be doing something important because it helps you {link}.",
            "values_connection",
            "This step is about naming what the cigarette is protecting here and making one non-smoking version of that visible.",
            [
                method_obj(f"{factor}_values_m1", "values_connection", "Short values cue", "Write one short cue in your own words for what matters here and look at it before one cigarette this week. Would that be workable?", "Keep the cue to a few words only.", "Use it in one exact trigger this week."),
                method_obj(f"{factor}_values_m2", "values_connection", "Protection question", "Before one urge this week, ask yourself one quick question: 'What am I trying to protect right now?' Could you try that once?", "The goal is to name the real need underneath the urge.", "Use it once in one exact trigger."),
                method_obj(f"{factor}_values_m3", "values_connection", "One-action cue", "Pair that value with one first action before the cigarette. Would that fit better?", "A value plus one action is often easier than a vague intention.", "Use it in one exact trigger this week."),
            ],
        ),
        one_step_strategy(
            f"{factor}_activity", f"{factor.title()} activity substitution plan", "Behavioral Activation",
            "A second direction is to give the urge one competing action so it is not the only thing with momentum.",
            "Behavioral activation: add one competing action in the trigger moment.",
            f"{factor}_activity_step1", "Add one competing action",
            "Sometimes the most helpful first step is not insight alone, but a different action getting a chance to happen first.",
            "activity_substitution",
            "This step is about one concrete substitute activity that can compete with the urge in a believable way.",
            [
                method_obj(f"{factor}_activity_m1", "activity_substitution", "Short walk", "Would a short walk first be a realistic competing action in one trigger moment this week?", "Keep it brief and concrete.", "Use it in one exact trigger."),
                method_obj(f"{factor}_activity_m2", "activity_substitution", "Music first", "Or one song first before the cigarette — would that fit better?", "Pick one specific song in advance.", "Use it in one exact trigger."),
                method_obj(f"{factor}_activity_m3", "activity_substitution", "Hands-on task first", "Or one small hands-on task first — washing something, organizing something, or stepping to the sink. Could that work better?", "A physical task can compete with the urge more than abstract thinking.", "Use it in one exact trigger."),
            ],
        ),
        one_step_strategy(
            f"{factor}_community", f"{factor.title()} support plan", "Peer support + community connection",
            "A third direction is to make sure this part of the pattern is not something you have to carry alone.",
            "Support: add one person, place, or community step so the pattern is less isolated.",
            f"{factor}_community_step1", "Add one support step",
            "One support step can sometimes make the next decision feel less trapped and solitary.",
            "community_connection",
            "This step is about choosing one concrete support contact or support option, not solving the whole support system at once.",
            [
                method_obj(f"{factor}_community_m1", "community_connection", "Text one person", "Text one safe person this week before or after one trigger moment. Would that be possible?", "The message can be very short.", "Do it once in connection with one trigger."),
                method_obj(f"{factor}_community_m2", "community_connection", "Look up one support option", "Look up one support option this week — a person, group, class, or community. Could you do that once?", "Exploration counts as a real first step.", "Do it once and save the option."),
                method_obj(f"{factor}_community_m3", "community_connection", "Plan one contact point", "Or set up one short contact point with someone this week. Would that fit better?", "Keep it small and concrete.", "Set up one specific contact point."),
            ],
        ),
    ]



def _slug_method_label(text_value: str) -> str:
    s = (text_value or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "method"

def enforce_unique_method_labels_within_factor(strategies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Strong constraint requested by user:
    within the same factor, every concrete method label must be different.
    Strategy primary_label may stay as the strategy-direction label, but method.label
    is rewritten to a concrete, unique label.
    """
    seen = set()
    for strategy in strategies:
        for step in strategy.get("steps", []):
            for method in step.get("suggested_methods", []):
                base = _slug_method_label(method.get("title", "") or method.get("label", "") or method.get("method_id", "method"))
                label = base
                n = 2
                while label in seen:
                    label = f"{base}_{n}"
                    n += 1
                method["label"] = label
                seen.add(label)
    return strategies

def build_treatment_table(session: Dict[str, Any]) -> None:
    rows = session["factor_table"]["rows"]
    t = initial_treatment_table()
    t["ready"] = True
    t["analysis_summary"] = build_analysis_summary(session)

    factor_order = [f for f in SOURCE_ORDER if rows.get(f, {}).get("done")]
    if not factor_order:
        factor_order = ["other"]
        if "other" not in rows:
            rows["other"] = new_factor_row("other")
            rows["other"]["done"] = True

    t["factor_order"] = factor_order
    t["active_factor"] = factor_order[0]

    for factor in factor_order:
        strategies = build_factor_strategies(factor, rows[factor])[:3]
        strategies = enforce_unique_method_labels_within_factor(strategies)
        if strategies:
            strategies[0]["status"] = "active"
            strategies[0]["needs_pitch"] = True
        factor_obj = factor_treatment_obj(factor, strategies)
        t["factors"][factor] = factor_obj

    t["factors"][factor_order[0]]["status"] = "active"
    session["treatment_table"] = t
    run_treatment_check_agents(session)




# Predefined concrete method labels for memory/table generation.
# These labels are set up BEFORE treatment-table generation so the memory side
# chooses from concrete method families instead of renaming labels after the fact.
METHOD_LABEL_GUIDE = {
    "values_connection": ["lock_screen_cue", "protection_question", "keep_going_card"],
    "implementation_planning": ["if_then_sink_plan", "visible_cue_plan", "backup_move_plan"],
    "routine_replacement": ["walk_to_sink_routine", "stand_up_first_routine", "one_minute_outside_routine"],
    "space_without_smoking": ["bathroom_reset", "need_a_minute_line", "porch_or_doorway_minute"],
    "comfort_replacement": ["hot_mug_or_tea", "music_first", "wash_face_reset"],
    "boundary_support": ["return_in_ten_script", "text_before_return_plan", "practice_line_card"],
    "problem_separation": ["one_number_check", "next_step_note", "money_problem_sentence"],
    "body_support": ["eat_first_move", "short_walk_reset", "sit_and_water_reset"],
    "community_connection": ["support_group_search", "one_safe_person", "non_smoking_activity"],
    "connection_without_smoking": ["go_with_them_no_light", "hold_a_drink", "stay_in_the_conversation"],
}
# -----------------------------------------------------------------------------
# Treatment helpers / progression
# -----------------------------------------------------------------------------
def current_factor_obj(session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    t = session["treatment_table"]
    factor_id = t.get("active_factor")
    return t.get("factors", {}).get(factor_id)


def current_strategy_obj(session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    factor_obj = current_factor_obj(session)
    if not factor_obj:
        return None
    idx = factor_obj.get("active_strategy_index", 0)
    strategies = factor_obj.get("strategies", [])
    if 0 <= idx < len(strategies):
        return strategies[idx]
    return None


def current_step_obj(strategy: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not strategy:
        return None
    idx = strategy.get("active_step_index", 0)
    steps = strategy.get("steps", [])
    if 0 <= idx < len(steps):
        return steps[idx]
    return None


def current_method_obj(step: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not step:
        return None
    idx = step.get("active_method_index", 0)
    methods = step.get("suggested_methods", [])
    if 0 <= idx < len(methods):
        return methods[idx]
    return None


def blocked_labels(session: Dict[str, Any]) -> set:
    return set(session["treatment_table"].get("global_blocked_labels", []))


def add_blocked_label(session: Dict[str, Any], label: str) -> None:
    if not label:
        return
    items = session["treatment_table"].setdefault("global_blocked_labels", [])
    if label not in items:
        items.append(label)


def mark_blocked_methods(session: Dict[str, Any]) -> None:
    blocked = blocked_labels(session)
    for factor in session["treatment_table"].get("factors", {}).values():
        for strategy in factor.get("strategies", []):
            for step in strategy.get("steps", []):
                for m in step.get("suggested_methods", []):
                    if m.get("label") in blocked and m.get("status") not in {"accepted", "rejected"}:
                        m["status"] = "blocked"


def get_method_feedback_bucket(session: Dict[str, Any], method_id: str) -> Dict[str, Any]:
    bucket = session["treatment_table"].setdefault("method_feedback", {})
    return bucket.setdefault(method_id, {"accepts": 0, "rejects": 0, "mentions": 0, "last_feedback": ""})


def get_label_feedback_bucket(session: Dict[str, Any], label: str) -> Dict[str, Any]:
    bucket = session["treatment_table"].setdefault("label_feedback", {})
    return bucket.setdefault(label, {"accepts": 0, "rejects": 0, "mentions": 0, "blocked": False})


def register_method_feedback(session: Dict[str, Any], method: Dict[str, Any], verdict: str) -> None:
    if not method:
        return
    method["mentioned_count"] = method.get("mentioned_count", 0) + 1
    method_bucket = get_method_feedback_bucket(session, method.get("method_id", ""))
    method_bucket["mentions"] += 1
    method_bucket["last_feedback"] = verdict
    label = method.get("label", "")
    label_bucket = get_label_feedback_bucket(session, label)
    label_bucket["mentions"] += 1
    if verdict in {"accepted", "detail_request"}:
        method["accept_count"] = method.get("accept_count", 0) + 1
        method_bucket["accepts"] += 1
        label_bucket["accepts"] += 1
    elif verdict in {"rejected", "confused", "hesitant"}:
        method["reject_count"] = method.get("reject_count", 0) + 1
        method["rejected_reason"] = session["treatment_table"].get("last_patient_feedback", "")
        method_bucket["rejects"] += 1
        label_bucket["rejects"] += 1
        if method["reject_count"] >= 3 or label_bucket["rejects"] >= 3:
            label_bucket["blocked"] = True
            add_blocked_label(session, label)
            mark_blocked_methods(session)


def next_unblocked_method_index(session: Dict[str, Any], step: Dict[str, Any], start_idx: int = 0) -> Optional[int]:
    blocked = blocked_labels(session)
    methods = step.get("suggested_methods", [])
    for i in range(start_idx, len(methods)):
        m = methods[i]
        if m.get("label") in blocked or m.get("status") == "blocked" or m.get("reject_count", 0) >= 3:
            m["status"] = "blocked"
            continue
        if m.get("status") == "rejected":
            continue
        return i
    return None


def activate_first_valid_method(session: Dict[str, Any], step: Dict[str, Any]) -> bool:
    idx = next_unblocked_method_index(session, step, 0)
    if idx is None:
        return False
    step["active_method_index"] = idx
    method = step["suggested_methods"][idx]
    if method.get("status") == "candidate":
        method["status"] = "active"
    return True


def next_available_strategy_within_factor(session: Dict[str, Any]) -> bool:
    factor_obj = current_factor_obj(session)
    if not factor_obj:
        return False
    strategies = factor_obj.get("strategies", [])
    start = factor_obj.get("active_strategy_index", 0) + 1
    for i in range(start, len(strategies)):
        strategy = strategies[i]
        if strategy.get("status") in {"accepted", "exhausted"}:
            continue
        factor_obj["active_strategy_index"] = i
        strategy["status"] = "active"
        strategy["needs_pitch"] = True
        session["treatment_table"]["transition_note"] = ""
        step = current_step_obj(strategy)
        if step:
            activate_first_valid_method(session, step)
        return True

    # Full round exhausted without enough success: regenerate a fresh trio for this factor.
    if factor_obj.get("accepted_strategy_count", 0) < factor_obj.get("required_accepted_strategies", 2):
        factor_id = factor_obj.get("factor_id", "")
        if regenerate_factor_strategies(session, factor_id):
            strategy = current_strategy_obj(session)
            step = current_step_obj(strategy)
            if step:
                activate_first_valid_method(session, step)
            return True
    return False


def maybe_allow_factor_exit(factor_obj: Dict[str, Any]) -> None:
    factor_obj["can_exit_factor"] = factor_obj.get("accepted_strategy_count", 0) >= factor_obj.get("required_accepted_strategies", 2)


def next_factor(session: Dict[str, Any]) -> bool:
    t = session["treatment_table"]
    order = t.get("factor_order", [])
    cur = t.get("active_factor")
    if cur not in order:
        return False
    cur_idx = order.index(cur)
    for j in range(cur_idx + 1, len(order)):
        nxt_id = order[j]
        nxt = t["factors"][nxt_id]
        t["active_factor"] = nxt_id
        nxt["status"] = "active"
        if nxt.get("strategies"):
            nxt["active_strategy_index"] = 0
            nxt["strategies"][0]["status"] = "active"
            nxt["strategies"][0]["needs_pitch"] = True
            step = current_step_obj(nxt["strategies"][0])
            if step:
                activate_first_valid_method(session, step)
        t["transition_note"] = cur
        return True
    return False


def step_label_is_blocked(session: Dict[str, Any], step: Dict[str, Any]) -> bool:
    return step.get("intervention_label") in blocked_labels(session)


def exhaust_step_and_strategy(session: Dict[str, Any]) -> None:
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    if step:
        step["status"] = "exhausted"
    if strategy:
        strategy["status"] = "exhausted"
        strategy["implementation_mode"] = False
    if factor_obj:
        if not next_available_strategy_within_factor(session):
            maybe_allow_factor_exit(factor_obj)
            if factor_obj.get("can_exit_factor"):
                factor_obj["status"] = "completed"
                if not next_factor(session):
                    session["treatment_table"]["done"] = True
                    session["treatment_table"]["session_close_offered"] = True
            else:
                session["treatment_table"]["done"] = True
                session["treatment_table"]["session_close_offered"] = True
    run_treatment_check_agents(session)


def advance_step_or_complete_strategy(session: Dict[str, Any]) -> None:
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    if not strategy or not step:
        return
    step["status"] = "completed"
    strategy["active_step_index"] += 1
    next_step = current_step_obj(strategy)
    if next_step is None:
        strategy["status"] = "accepted"
        strategy["accepted"] = True
        strategy["implementation_mode"] = False
        if factor_obj:
            factor_obj["accepted_strategy_count"] += 1
            factor_obj["succeeded_rounds"] = factor_obj.get("succeeded_rounds", 0) + 1
            maybe_allow_factor_exit(factor_obj)
            if factor_obj["can_exit_factor"]:
                factor_obj["status"] = "completed"
                if not next_factor(session):
                    session["treatment_table"]["done"] = True
                    session["treatment_table"]["session_close_offered"] = True
            else:
                if not next_available_strategy_within_factor(session):
                    session["treatment_table"]["done"] = True
                    session["treatment_table"]["session_close_offered"] = True
    run_treatment_check_agents(session)


def run_treatment_check_agents(session: Dict[str, Any]) -> None:
    t = session.get("treatment_table", {})
    reports = []

    factor_obj = current_factor_obj(session)
    if factor_obj:
        labels = [s.get("primary_label", "") for s in factor_obj.get("strategies", []) if s.get("primary_label")]
        method_labels = []
        for s in factor_obj.get("strategies", []):
            for step in s.get("steps", []):
                for method in step.get("suggested_methods", []):
                    if method.get("label"):
                        method_labels.append(method.get("label"))
        reports.append({
            "checker": "factor_design_checker",
            "ok": len(factor_obj.get("strategies", [])) == 3 and len(labels) == len(set(labels)) and len(method_labels) == len(set(method_labels)),
            "reason": "each factor must have exactly 3 strategies, all primary labels must differ, and all concrete method labels must differ",
            "observed_labels": labels,
            "observed_method_labels": method_labels,
        })

    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)
    if step:
        label_bucket = get_label_feedback_bucket(session, step.get("intervention_label", ""))
        reports.append({
            "checker": "repeat_block_checker",
            "ok": label_bucket.get("rejects", 0) < 3 or step.get("intervention_label") in blocked_labels(session),
            "reason": "labels rejected 3 times should be blocked and not proposed again",
            "label": step.get("intervention_label", ""),
            "label_rejects": label_bucket.get("rejects", 0),
        })
    if strategy and step and method:
        reports.append({
            "checker": "active_plan_checker",
            "ok": strategy.get("status") != "exhausted" and step.get("status") != "exhausted" and method.get("status") != "blocked",
            "reason": "current active prompt must come from a non-blocked method inside the active strategy",
            "strategy": strategy.get("strategy_id", ""),
            "step": step.get("step_id", ""),
            "method": method.get("method_id", ""),
            "method_status": method.get("status", ""),
        })
    t["checker_reports"] = reports


def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return

    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict

    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True
        run_treatment_check_agents(session)
        return

    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)

    if not factor_obj or not strategy or not step:
        run_treatment_check_agents(session)
        return

    strategy["last_feedback_type"] = verdict

    if strategy.get("needs_pitch"):
        if verdict in {"accepted", "detail_request"}:
            strategy["needs_pitch"] = False
            activate_first_valid_method(session, step)
            run_treatment_check_agents(session)
            return
        if verdict in {"rejected", "confused", "hesitant", "dont_know"}:
            if not next_available_strategy_within_factor(session):
                t["done"] = True
                t["session_close_offered"] = True
            run_treatment_check_agents(session)
            return

    if step_label_is_blocked(session, step):
        exhaust_step_and_strategy(session)
        return

    current_method = current_method_obj(step)
    if current_method is None:
        if not activate_first_valid_method(session, step):
            exhaust_step_and_strategy(session)
        run_treatment_check_agents(session)
        return

    # let patient provide own move only in the first 1-2 attempts overall
    if is_patient_generated_candidate(reply) and t.get("patient_generation_asks_used", 0) <= t.get("patient_generation_max_asks", 2):
        custom = patient_method_obj(
            method_id=f"{strategy['strategy_id']}_{step['step_id']}_custom_{step.get('patient_option_ask_count', 0)}",
            label=step.get("intervention_label", ""),
            patient_text=reply.strip(),
        )
        step["patient_generated_option"] = reply.strip()
        step["suggested_methods"].insert(0, custom)
        step["active_method_index"] = 0
        strategy["implementation_mode"] = True
        register_method_feedback(session, custom, "accepted")
        update_semantic_anchor(session, step.get("intervention_label", ""), reply.strip())
        run_treatment_check_agents(session)
        return

    if verdict == "dont_know":
        strategy["implementation_mode"] = False
        activate_first_valid_method(session, step)
        run_treatment_check_agents(session)
        return

    if verdict in {"accepted", "detail_request"}:
        register_method_feedback(session, current_method, verdict)
        update_semantic_anchor(session, step.get("intervention_label", ""), reply.strip())
        current_method["status"] = "accepted"
        if not current_method.get("implementation_started"):
            current_method["implementation_started"] = True
            strategy["implementation_mode"] = True
            run_treatment_check_agents(session)
            return
        else:
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
            return

    if verdict in {"rejected", "confused", "hesitant"}:
        register_method_feedback(session, current_method, verdict)
        current_method["status"] = "rejected"
        next_idx = next_unblocked_method_index(session, step, step.get("active_method_index", 0) + 1)
        if next_idx is not None:
            step["active_method_index"] = next_idx
            step["suggested_methods"][next_idx]["status"] = "active"
            strategy["implementation_mode"] = False
            run_treatment_check_agents(session)
            return
        exhaust_step_and_strategy(session)
        return

    # neutral fallback: stay with current concrete method
    run_treatment_check_agents(session)

def update_intake_table(session: Dict[str, Any], reply: str) -> None:
    slot = session["last_asked"].get("slot")
    if session["last_asked"].get("kind") != "intake" or not slot:
        return
    cell = session["intake_table"].get(slot)
    if not cell:
        return
    value = reply.strip()
    if slot == "substance":
        value = normalize_substance(value)
    cell["value"] = value
    cell["done"] = bool(value)


def update_source_overview(session: Dict[str, Any], reply: str) -> None:
    reply = (reply or "").strip()
    ft = session["factor_table"]
    assessment = source_overview_assessor_agent(reply, session)

    for factor in assessment.get("positive_factors", []):
        ensure_factor_row(session, factor)
        session["factor_table"]["rows"][factor]["status"] = "active"

    for factor in assessment.get("negative_factors", []):
        row = session["factor_table"]["rows"].get(factor)
        if row and not any(v.get("done") for v in row.get("keys", {}).values()):
            row["status"] = "skipped"
            row["skip_reason"] = "patient said this is not a main factor"
            row["done"] = True

    if assessment.get("enough_to_start") and assessment.get("positive_factors"):
        ft["source_overview_done"] = True
        ft["source_overview_raw"] = ""
        ft["source_overview_attempts"] = 0
    else:
        ft["source_overview_done"] = False
        ft["source_overview_raw"] = assessment.get("unclear_summary") or reply
        ft["source_overview_attempts"] = int(ft.get("source_overview_attempts", 0)) + 1


def update_factor_table(session: Dict[str, Any], reply: str) -> None:
    if session["last_asked"].get("kind") != "factor":
        return
    factor = session["last_asked"].get("factor")
    key = session["last_asked"].get("slot")
    if not factor or not key:
        return
    ensure_factor_row(session, factor)

    assessment = factor_assessor_agent(reply, factor, key, session)
    rows = session["factor_table"]["rows"]
    row = rows[factor]

    # additional factor evidence from the same patient turn
    for item in assessment.get("additional_factor_values", []):
        af = item.get("factor")
        av = (item.get("value") or "").strip()
        if not af or not av:
            continue
        ensure_factor_row(session, af)
        arow = rows[af]
        if key in arow.get("keys", {}) and not arow["keys"][key].get("done"):
            arow["keys"][key]["value"] = av
            arow["keys"][key]["done"] = True
            arow["done"] = factor_done(arow)

    # if current factor was explicitly denied, skip it and move on
    if assessment.get("skip_current_factor"):
        row["status"] = "skipped"
        row["skip_reason"] = assessment.get("skip_reason", "") or "patient said this is not a main factor"
        row["done"] = True
        return

    value = (assessment.get("value_for_current_factor") or "").strip()
    if assessment.get("applies_to_current_factor") and value:
        cell = row["keys"][key]
        cell["value"] = value
        cell["done"] = True
        row["status"] = "active"
        row["done"] = factor_done(row)
        return

    # if the reply did not belong to the current factor, do not force it into the table
    # leave current factor unfinished so the next prompt can move appropriately

# -----------------------------------------------------------------------------
# Conversation progression
# -----------------------------------------------------------------------------
def stage_transition(session: Dict[str, Any], user_text: str) -> None:
    stage = session["stage"]
    if stage == "IDENTIFY_SUBSTANCE":
        update_intake_table(session, user_text)
        session["stage"] = "INTAKE"
        return
    if stage == "INTAKE":
        update_intake_table(session, user_text)
        if intake_complete(session):
            session["stage"] = "SOURCE_OVERVIEW"
        return
    if stage == "SOURCE_OVERVIEW":
        update_source_overview(session, user_text)
        if session["factor_table"]["source_overview_done"]:
            session["stage"] = "FACTOR_DETAIL"
        return
    if stage == "FACTOR_DETAIL":
        update_factor_table(session, user_text)
        if first_unfinished_factor(session) is None and session["factor_table"]["rows"]:
            build_treatment_table(session)
            session["stage"] = "TREATMENT"
        return
    if stage == "TREATMENT":
        update_treatment_table(session, user_text)

# -----------------------------------------------------------------------------
# Prompt generation
# -----------------------------------------------------------------------------
def generate_factor_transition_text(from_factor: str, to_factor: str, patient_text: str, session: Dict[str, Any], next_question: str = "") -> str:
    examples = {
        ("work", "family"): "We have something more workable on the work side now, and I also want to make sure we do not miss what happens at home, because that seems heavy too.",
        ("family", "money"): "I want to widen the lens a little now, because the money pressure seems to be carrying a lot of weight too.",
        ("money", "social"): "I also want to make sure we do not miss what happens around other people, because that part seems important here too.",
        ("work", "money"): "We have made the work side a little clearer, and I also want to stay close to the money pressure because it seems tied in there too.",
        ("family", "social"): "I want to keep moving gently and also make room for the social side, because the fear of being left out seems powerful too.",
    }
    example_lines = "\n".join(
        f"{a}->{b}: {line}" for (a, b), line in examples.items()
    )

    if client is None:
        base = f"I also want to make room for the {to_factor} side of this, because it seems important here too."
        return f"{base} {next_question}".strip() if next_question else base

    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are writing a very short transition between therapy factors. "
                        "Write 1-2 natural sentences at most. "
                        "The first sentence should gently connect the previous factor to the new factor. "
                        "The second sentence, if needed, should smoothly lead into the next question. "
                        "Do not sound like a rigid template. "
                        "Do not say 'now we move to another factor'. "
                        "Use the sample transitions only as style examples, not as fixed text. "
                        "Stay warm, natural, and concise."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Previous factor: {from_factor}\n"
                        f"New factor: {to_factor}\n"
                        f"Patient just said: {patient_text}\n"
                        f"Upcoming question: {next_question}\n\n"
                        f"Style examples:\n{example_lines}"
                    ),
                },
            ],
            temperature=0.6,
            max_completion_tokens=90,
        )
        out = (resp.choices[0].message.content or "").strip()
        if out:
            return out
    except Exception:
        pass

    base = f"I also want to make room for the {to_factor} side of this, because it seems important here too."
    return f"{base} {next_question}".strip() if next_question else base


def next_prompt(session: Dict[str, Any], patient_text: str) -> str:
    if session["stage"] == "IDENTIFY_SUBSTANCE":
        session["last_asked"] = {"kind": "intake", "slot": "substance", "factor": None}
        return generate_intake_question("substance", patient_text, session)

    if session["stage"] == "INTAKE":
        slot = next_intake_slot(session)
        if slot:
            session["last_asked"] = {"kind": "intake", "slot": slot, "factor": None}
            return generate_intake_question(slot, patient_text, session)
        session["stage"] = "SOURCE_OVERVIEW"

    if session["stage"] == "SOURCE_OVERVIEW":
        session["last_asked"] = {"kind": "source_overview", "slot": "overview", "factor": None}
        return generate_source_overview_question(patient_text, session)

    if session["stage"] == "FACTOR_DETAIL":
        factor = first_unfinished_factor(session)
        if factor is None:
            build_treatment_table(session)
            session["stage"] = "TREATMENT"
            return next_prompt(session, patient_text)
        row = session["factor_table"]["rows"][factor]
        key = next_factor_key(row)
        if key is None:
            row["done"] = True
            return next_prompt(session, patient_text)

        prev_factor = session["factor_table"].get("current")
        is_transition = bool(prev_factor and prev_factor != factor and key == next_factor_key(row))

        session["factor_table"]["current"] = factor
        session["factor_table"]["current_key"] = key
        session["last_asked"] = {"kind": "factor", "slot": key, "factor": factor}

        q = generate_factor_question(factor, key, patient_text, session)
        if is_transition:
            return generate_factor_transition_text(prev_factor, factor, patient_text, session, q)
        return q

    if session["stage"] == "TREATMENT":
        return treatment_prompt(session)

    return "Can you tell me a little more?"


def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        if strategy:
            return (
                f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
                f"One place I’d start is the {t.get('active_factor', '')} side of this, because it seems to have a strong link to smoking right now. "
                f"{strategy.get('pitch', '')} Does that direction feel like a reasonable place to begin?"
            )
        return f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')}"

    if t.get("done"):
        if t.get("session_close_offered"):
            return "We can pause here for today. You have already helped make the pattern much clearer, and that gives us something real to build on next time."
        return "We do not have to force anything else right now. We can pause here and keep what we learned."

    if t.get("transition_note"):
        from_factor = t["transition_note"]
        to_factor = t.get("active_factor", "")
        t["transition_note"] = ""
        if strategy:
            return generate_factor_transition_text(from_factor, to_factor, t.get("last_patient_feedback", ""), session, f"{strategy.get('pitch', '')} Does that feel like a good place to go next?")
        return generate_factor_transition_text(from_factor, to_factor, t.get("last_patient_feedback", ""), session)

    if not factor_obj or not strategy:
        return "I want to stay with what feels most important and workable for you right now."

    if strategy.get("needs_pitch"):
        return f"{strategy.get('pitch', '')} For this strategy I already have a few concrete options prepared, so I will guide us instead of leaving it vague. Does that feel like a good place to work next?"

    if not step:
        return "I want to keep this practical and stay with the next concrete option that might actually help."

    if step_label_is_blocked(session, step):
        return "I can understand why you would have very little confidence in that whole direction right now. We do not need to keep pushing the same kind of move if it already feels used up."

    ask_budget_used = t.get("patient_generation_asks_used", 0)
    ask_budget_max = t.get("patient_generation_max_asks", 2)
    if not step.get("asked_for_patient_option") and ask_budget_used < ask_budget_max:
        step["asked_for_patient_option"] = True
        step["patient_option_ask_count"] = step.get("patient_option_ask_count", 0) + 1
        t["patient_generation_asks_used"] = ask_budget_used + 1
        return (
            f"{step.get('rationale', '')} {step.get('label_explainer', '')} "
            f"If you already have your own version of how to do that in real life, tell me. "
            f"If not, I already have a few concrete options ready and I’ll guide us."
        )

    if method is None:
        if activate_first_valid_method(session, step):
            method = current_method_obj(step)
        else:
            exhaust_step_and_strategy(session)
            strategy = current_strategy_obj(session)
            step = current_step_obj(strategy)
            method = current_method_obj(step)

    if strategy and strategy.get("implementation_mode") and method:
        if t.get("last_feedback_type") == "detail_request":
            return (render_anchor_bridge(session) + " " + method.get("detail", "") + " " + method.get("implementation", "")).strip()
        return (render_anchor_bridge(session) + " " + method.get("implementation", "")).strip()

    if method:
        method["mentioned_count"] = method.get("mentioned_count", 0) + 1

    if t.get("last_feedback_type") == "dont_know" and method:
        return (
            f"That’s okay. Since you do not have to invent it on the spot, let me give you one concrete option from the table. "
            f"{render_anchor_bridge(session)} {method.get('instruction', '')}"
        ).strip()

    if t.get("last_feedback_type") == "detail_request" and method:
        return (render_anchor_bridge(session) + " " + method.get("detail", "") + " " + method.get("implementation", "")).strip()

    if method:
        title = method.get("title", "")
        return (
            f"{render_anchor_bridge(session)} "
            f"The concrete option I want to try here is: {title}. "
            f"{method.get('instruction', '')}"
        ).strip()

    return "I want to keep this concrete and close to what might actually work for you."

def therapist_rephrase(base_text: str, patient_text: str, stage: str) -> str:
    # Keep intake/source/factor collection strict and table-driven.
    # Only allow stylistic rephrasing during treatment.
    if stage in {"IDENTIFY_SUBSTANCE", "INTAKE", "SOURCE_OVERVIEW", "FACTOR_DETAIL"}:
        return base_text
    if not ENABLE_REPHRASE or client is None or not base_text.strip():
        return base_text
    try:
        style_note = (
            "You are a warm psychotherapist, not a task helper. Keep the exact clinical intent and the exact single question from the draft. "
            "Sound human, empathic, natural, and cohesive. Avoid jargon, avoid sounding like a form, avoid giving numbered plan-management language to the patient, "
            "and do not mention internal treatment bookkeeping such as strategies, counts, factors, or progression rules. "
            "Do not say the therapist's own method is wrong, bad, off, does not fit, is useless, or cannot help. Never undermine the therapist's plan. "
            "When the patient rejects or doubts a method, empathize with the patient's skepticism, low confidence, fatigue, or prior disappointment rather than agreeing that the method itself is useless. "
            "Prefer wording like: 'I can understand why you would have little confidence in that right now,' or 'Given what you've already tried, it makes sense that you'd be skeptical.' "
            "If adjustment is needed, frame it as choosing a way that may suit the patient better, while keeping confidence in the therapeutic direction."
        )
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": style_note},
                {"role": "user", "content": f"Stage: {stage}\n\nPatient just said: {patient_text}\n\nDraft:\n{base_text}"},
            ],
            temperature=0.5,
            max_completion_tokens=260,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text or base_text
    except Exception:
        return base_text

# -----------------------------------------------------------------------------
# Main turn runner
# -----------------------------------------------------------------------------
def run_multi_agent_turn(user_text: str, session: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not session or not isinstance(session, dict):
        session = initial_session_state()
    else:
        session = copy.deepcopy(session)

    user_text = (user_text or "").strip()
    if not user_text:
        return {
            "response": "",
            "session": session,
            "intake_table": session["intake_table"],
            "factor_table": session["factor_table"],
            "treatment_table": session["treatment_table"],
            "messages": session["messages"],
            "treatment_checks": session["treatment_table"].get("checker_reports", []),
        }

    alarm = alarm_system_agent(user_text)
    session["messages"].append({"role": "user", "content": user_text})
    if alarm.get("triggered"):
        apply_alarm_state(session, user_text, alarm)
        final = crisis_response_text(alarm.get("level", "high"))
        session["messages"].append({"role": "assistant", "content": final})
    else:
        stage_transition(session, user_text)
        base = next_prompt(session, user_text)
        final = therapist_rephrase(base, user_text, session["stage"])
        session["messages"].append({"role": "assistant", "content": final})
        if session["stage"] == "TREATMENT":
            _ensure_strategy_tracker(session)
            update_strategy_tracker_from_turn(session, user_text, final)

    return {
        "response": final,
        "session": session,
        "intake_table": session["intake_table"],
        "factor_table": session["factor_table"],
        "treatment_table": session["treatment_table"],
        "messages": session["messages"],
        "treatment_checks": session["treatment_table"].get("checker_reports", []),
    }


# -----------------------------------------------------------------------------
# Static treatment strategy tracker (human-editable)
# -----------------------------------------------------------------------------
STATIC_STRATEGY_MASTER = [
    ("Motivational Interviewing (MI)", "Explore the individual's values and goals to ignite their motivation for change."),
    ("Cognitive Behavioral Therapy (CBT)", "Identify and modify negative thought patterns and behaviors linked to substance use."),
    ("Solution-Focused Brief Therapy (SFBT)", "Focus on the individual's strengths and past successes to achieve their recovery goals."),
    ("Peer Support Programs", "Leverage group support or mutual-help networks to foster accountability and a sense of belonging."),
    ("Mindfulness-Based Interventions (MBIs)", "Incorporate mindfulness practices to improve emotional regulation and reduce cravings."),
    ("Behavioral Activation (BA)", "Promote engaging in meaningful activities to replace substance-related behaviors."),
    ("Relapse Prevention Strategies", "Develop skills to recognize triggers and implement coping mechanisms to avoid relapse."),
    ("Strength-Based Approach", "Highlight the individual's resilience and personal resources to empower recovery efforts."),
    ("Psychoeducation on Addiction and Recovery", "Educate the individual about the effects of substances and the benefits of recovery."),
    ("Harm Reduction Framework", "Provide strategies to minimize immediate harm while working towards cessation."),
    ("Family and Social Support Involvement", "Engage family or trusted individuals in the process to strengthen the support network."),
    ("Self-Compassion Practices", "Encourage self-kindness to build confidence and reduce guilt associated with substance use."),
    ("Coping Skill Development", "Equip the individual with practical skills to manage stress, anxiety, and other challenges without substances."),
]

def _make_strategy_tracker() -> List[Dict[str, Any]]:
    return [
        {
            "strategy": name,
            "description": desc,
            "used_by_model": False,
            "manual_mark": None,
            "forced_next": False,
            "source_note": "",
        }
        for name, desc in STATIC_STRATEGY_MASTER
    ]

def _ensure_strategy_tracker(session_or_t: Dict[str, Any]) -> Dict[str, Any]:
    t = session_or_t.get("treatment_table", session_or_t)
    if "strategy_tracker" not in t or not isinstance(t.get("strategy_tracker"), list) or not t["strategy_tracker"]:
        t["strategy_tracker"] = _make_strategy_tracker()
    return t

def _strategy_display_mark(entry: Dict[str, Any]) -> bool:
    manual = entry.get("manual_mark")
    if manual is None:
        return bool(entry.get("used_by_model", False))
    return bool(manual)

def _strategy_source_text(entry: Dict[str, Any]) -> str:
    parts = []
    if entry.get("used_by_model"):
        parts.append("model")
    if entry.get("forced_next"):
        parts.append("doctor-forced-next")
    if entry.get("manual_mark") is False:
        parts.append("doctor-unchecked")
    if not parts and entry.get("source_note"):
        parts.append(entry.get("source_note"))
    return ", ".join(parts)

def render_strategy_tracker_rows(t: Dict[str, Any]):
    _ensure_strategy_tracker(t)
    rows = []
    for entry in t.get("strategy_tracker", []):
        rows.append([
            _strategy_display_mark(entry),
            entry.get("strategy", ""),
            entry.get("description", ""),
            _strategy_source_text(entry),
        ])
    return rows

def _forced_strategy_names(session: Dict[str, Any]) -> List[str]:
    t = _ensure_strategy_tracker(session)
    names = []
    for entry in t.get("strategy_tracker", []):
        if entry.get("forced_next"):
            names.append(entry.get("strategy", ""))
    return [x for x in names if x]

def _forced_strategy_context(session: Dict[str, Any]) -> str:
    names = _forced_strategy_names(session)
    if not names:
        return ""
    return "\n".join([f"- {x}" for x in names])

def _forced_strategy_context_detailed(session: Dict[str, Any]) -> str:
    names = []
    t = _ensure_strategy_tracker(session)
    for entry in t.get("strategy_tracker", []):
        if entry.get("forced_next"):
            name = entry.get("strategy", "")
            desc = entry.get("description", "")
            note = entry.get("source_note", "") or "forced"
            if desc:
                names.append(f"- {name}: {desc} ({note})")
            else:
                names.append(f"- {name} ({note})")
    return "\n".join(names)

def _first_forced_strategy_name(session: Dict[str, Any]) -> str:
    t = _ensure_strategy_tracker(session)
    for entry in t.get("strategy_tracker", []):
        if entry.get("forced_next"):
            return entry.get("strategy", "")
    return ""

def _strategy_alias_map() -> Dict[str, List[str]]:
    return {
        "Motivational Interviewing (MI)": ["motivational interviewing", "mi"],
        "Cognitive Behavioral Therapy (CBT)": ["cognitive behavioral therapy", "cbt"],
        "Solution-Focused Brief Therapy (SFBT)": ["solution-focused brief therapy", "sfbt", "solution focused"],
        "Peer Support Programs": ["peer support", "support group", "mutual help"],
        "Mindfulness-Based Interventions (MBIs)": ["mindfulness", "mbi", "mindfulness-based"],
        "Behavioral Activation (BA)": ["behavioral activation", "ba"],
        "Relapse Prevention Strategies": ["relapse prevention", "relapse-prevention"],
        "Strength-Based Approach": ["strength-based", "strength based", "strengths approach"],
        "Psychoeducation on Addiction and Recovery": ["psychoeducation", "education about addiction", "addiction and recovery education"],
        "Harm Reduction Framework": ["harm reduction"],
        "Family and Social Support Involvement": ["family support", "social support", "family and social support"],
        "Self-Compassion Practices": ["self-compassion", "self compassion"],
        "Coping Skill Development": ["coping skill", "coping skills", "coping skill development"],
    }

def _maybe_force_strategies_from_manual_text(session: Dict[str, Any], intervention_text: str) -> None:
    low = normalize_text(intervention_text)
    if not low:
        return
    t = _ensure_strategy_tracker(session)
    alias_map = _strategy_alias_map()
    for entry in t.get("strategy_tracker", []):
        strategy_name = entry.get("strategy", "")
        aliases = alias_map.get(strategy_name, [])
        if any(alias in low for alias in aliases):
            entry["manual_mark"] = True
            entry["forced_next"] = True
            entry["source_note"] = "doctor manual forced"

def infer_used_strategies_from_turn(session: Dict[str, Any], user_text: str, assistant_text: str) -> List[str]:
    strategy_names = [name for name, _ in STATIC_STRATEGY_MASTER]
    if client is not None:
        try:
            resp = client.chat.completions.create(
                model=FINAL_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are classifying which therapy strategy families were actually used in the therapist's most recent reply. "
                            "Choose from the provided strategy list only. "
                            "Return strict JSON only with key used_strategies, a list of exact strategy names. "
                            "Be conservative: only include strategies that are clearly present in the therapist reply."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Available strategy names:\n- " + "\n- ".join(strategy_names) + "\n\n"
                            + f"Patient latest message:\n{user_text}\n\n"
                            + f"Therapist latest reply:\n{assistant_text}"
                        ),
                    },
                ],
                temperature=0.0,
                max_completion_tokens=180,
                response_format={"type": "json_object"},
            )
            raw = (resp.choices[0].message.content or "").strip()
            data = json.loads(raw)
            used = data.get("used_strategies", [])
            if isinstance(used, list):
                exact = [x for x in used if x in strategy_names]
                if exact:
                    return exact
        except Exception:
            pass

    low = normalize_text(assistant_text)
    guessed = []
    keyword_map = {
        "Motivational Interviewing (MI)": ["values", "motivation", "what matters most", "future"],
        "Cognitive Behavioral Therapy (CBT)": ["thought", "pattern", "trigger", "automatic", "chain"],
        "Solution-Focused Brief Therapy (SFBT)": ["what helped before", "even a little", "different then"],
        "Peer Support Programs": ["support group", "peer", "community"],
        "Mindfulness-Based Interventions (MBIs)": ["breath", "notice", "urge", "wave", "mindfulness"],
        "Behavioral Activation (BA)": ["routine", "activity", "reading", "painting", "walk", "schedule"],
        "Relapse Prevention Strategies": ["plan", "high-risk", "backup", "if-then", "cravings spike"],
        "Strength-Based Approach": ["strength", "resilience", "already done", "you have done"],
        "Psychoeducation on Addiction and Recovery": ["stress loop", "brain", "recovery", "understand"],
        "Harm Reduction Framework": ["small step", "reduce harm", "not all at once"],
        "Family and Social Support Involvement": ["wife", "family", "trusted person", "support from others"],
        "Self-Compassion Practices": ["kind to yourself", "self-compassion", "not attack yourself"],
        "Coping Skill Development": ["grounding", "coping skill", "slow breaths", "cold water", "hands busy"],
    }
    for name, kws in keyword_map.items():
        if any(k in low for k in kws):
            guessed.append(name)
    return guessed

def update_strategy_tracker_from_turn(session: Dict[str, Any], user_text: str, assistant_text: str) -> None:
    t = _ensure_strategy_tracker(session)
    used = set(infer_used_strategies_from_turn(session, user_text, assistant_text))
    if not used:
        return
    for entry in t.get("strategy_tracker", []):
        if entry.get("strategy") in used:
            entry["used_by_model"] = True
            entry["source_note"] = "model"
            if entry.get("forced_next"):
                entry["forced_next"] = False
            if entry.get("manual_mark") is True:
                entry["manual_mark"] = None

def apply_strategy_tracker_edits(rows_data, session_state: Dict[str, Any]):
    session = copy.deepcopy(session_state or initial_session_state())
    t = _ensure_strategy_tracker(session)
    tracker = t.get("strategy_tracker", [])

    # Gradio Dataframe may send a pandas.DataFrame, list of lists, or None.
    if rows_data is None:
        normalized_rows = []
    elif hasattr(rows_data, "values") and hasattr(rows_data, "columns"):
        try:
            normalized_rows = rows_data.values.tolist()
        except Exception:
            normalized_rows = []
    elif isinstance(rows_data, list):
        normalized_rows = rows_data
    else:
        try:
            normalized_rows = list(rows_data)
        except Exception:
            normalized_rows = []

    for i, entry in enumerate(tracker):
        current_display = _strategy_display_mark(entry)
        if i >= len(normalized_rows):
            continue
        row = normalized_rows[i]
        try:
            desired = bool(row[0])
        except Exception:
            desired = current_display
        if desired != current_display:
            if desired:
                entry["manual_mark"] = True
                entry["forced_next"] = True
                entry["source_note"] = "doctor forced next"
            else:
                entry["manual_mark"] = False
                entry["forced_next"] = False
                entry["source_note"] = "doctor unchecked"

    return (session, render_strategy_tracker_rows(session["treatment_table"]))

def render_chat(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [m for m in messages if m["role"] in {"user", "assistant"}]


def render_intake_markdown(table: Dict[str, Any]) -> str:
    rows = ["| Slot | Value | Done |", "|---|---|---|"]
    for key in INTAKE_ORDER:
        cell = table[key]
        value = str(cell["value"]) if cell["value"] is not None else ""
        rows.append(f"| {key} | {value} | {cell['done']} |")
    return "\n".join(rows)


def factor_json_view(table: Dict[str, Any]) -> Dict[str, Any]:
    rows_out: Dict[str, Any] = {}
    for factor in SOURCE_ORDER:
        row = table.get("rows", {}).get(factor)
        if not row:
            continue
        rows_out[factor] = {
            "done": row.get("done", False),
            "keys": {
                k: {"label": v.get("label"), "value": v.get("value"), "done": v.get("done", False)}
                for k, v in row.get("keys", {}).items()
            },
        }
    return {
        "rows": rows_out,
        "current": table.get("current"),
        "current_key": table.get("current_key"),
        "source_overview_done": table.get("source_overview_done", False),
    }

# -----------------------------------------------------------------------------
# API models
# -----------------------------------------------------------------------------
class ChatRequest(BaseModel):
    patient_input: str
    session: Optional[Dict[str, Any]] = None


class ChatTurnResponse(BaseModel):
    response: str
    session: Dict[str, Any]
    intake_table: Dict[str, Any]
    factor_table: Dict[str, Any]
    treatment_table: Dict[str, Any]


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str
    messages: List[OpenAIMessage]
    session: Optional[Dict[str, Any]] = None

# -----------------------------------------------------------------------------
# FastAPI app
# -----------------------------------------------------------------------------
app = FastAPI(title="ChatThero API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS if ALLOW_ORIGINS else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def check_auth(auth_header: Optional[str]) -> None:
    if not API_BEARER_TOKEN:
        return
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = auth_header.split(" ", 1)[1].strip()
    if token != API_BEARER_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid bearer token")


@app.get("/")
def root():
    return {"message": "ChatThero API", "gradio": "/gradio", "health": "/health", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/v1")
def v1_root():
    return {"message": "Use POST /v1/chat/completions for chat completions."}


@app.get("/v1/chat/completions")
def v1_chat_get_hint():
    return JSONResponse({"error": "Use POST for this endpoint, not GET."}, status_code=200)


@app.post("/chat/turn", response_model=ChatTurnResponse)
def chat_turn(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)
    result = run_multi_agent_turn(req.patient_input, req.session)
    return ChatTurnResponse(**result)


@app.post("/v1/chat/completions")
def v1_chat(req: OpenAIChatRequest, authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)
    user_msg = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            user_msg = msg.content
            break
    result = run_multi_agent_turn(user_msg, req.session)
    return {
        "id": "chatcmpl-local-1",
        "object": "chat.completion",
        "created": 0,
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["response"]},
            "finish_reason": "stop",
        }],
        "session": result["session"],
        "intake_table": result["intake_table"],
        "factor_table": result["factor_table"],
        "treatment_table": result["treatment_table"],
    }

# -----------------------------------------------------------------------------
# Gradio UI
# -----------------------------------------------------------------------------
def parse_history_text(history_text: str) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    for raw in history_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(("patient:", "user:", "client:")):
            messages.append({"role": "user", "content": line.split(":", 1)[1].strip()})
        elif low.startswith(("therapist:", "assistant:", "counselor:", "clinician:")):
            messages.append({"role": "assistant", "content": line.split(":", 1)[1].strip()})
    return messages


def rebuild_session_from_history(history_text: str) -> Dict[str, Any]:
    messages = parse_history_text(history_text)
    session = initial_session_state()
    for m in messages:
        if m["role"] == "user":
            result = run_multi_agent_turn(m["content"], session)
            session = result["session"]
    session["messages"] = messages if messages else session["messages"]
    if session["stage"] == "TREATMENT":
        build_treatment_table(session)
    return session


def load_history(history_text: str):
    session = rebuild_session_from_history(history_text)
    _ensure_strategy_tracker(session)
    return (
        render_chat(session["messages"]),
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        render_strategy_tracker_rows(session["treatment_table"]),
    )


def submit_message(message: str, session_state: Dict[str, Any]):
    result = run_multi_agent_turn(message, session_state)
    _ensure_strategy_tracker(result["session"])
    return (
        "",
        render_chat(result["messages"]),
        result["session"],
        render_intake_markdown(result["intake_table"]),
        render_factor_markdown_table(result["factor_table"]),
        render_treatment_markdown_table(result["treatment_table"]),
        render_manual_interventions_markdown(result["treatment_table"]),
        render_strategy_tracker_rows(result["treatment_table"]),
    )

def reset_all():
    session = initial_session_state()
    _ensure_strategy_tracker(session)
    return (
        [],
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        render_strategy_tracker_rows(session["treatment_table"]),
    )



# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
# =============================================================================
# HUMANIZED REPHRASE + TABLE RENDERING + REVIEW / INTERVENTION UI OVERRIDES
# =============================================================================
import time

def therapist_rephrase(base_text: str, patient_text: str, stage: str) -> str:
    if not ENABLE_REPHRASE or client is None or not base_text.strip():
        return base_text
    try:
        style_note = (
            "You are a real psychotherapist speaking naturally. "
            "Keep the clinical intent of the draft, but vary the tone and rhythm. "
            "Do not keep using the same stock phrases like 'that makes sense', 'that sounds', or repetitive mini-summaries. "
            "Sometimes briefly reflect or summarize if the patient said a lot. Sometimes respond more directly without summarizing. "
            "When appropriate, show stronger empathy, encouragement, or warmth. "
            "Avoid sounding like a template, form, or state machine. "
            "Do not mention internal plans, tables, factors, labels, or strategy names. "
            "Output only the therapist reply."
        )
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": style_note},
                {"role": "user", "content": f"Stage: {stage}\n\nPatient just said:\n{patient_text}\n\nDraft therapist reply:\n{base_text}"},
            ],
            temperature=0.8,
            max_completion_tokens=260,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or base_text
    except Exception:
        return base_text

def _ensure_manual_interventions(session: Dict[str, Any]) -> None:
    session.setdefault("treatment_table", {}).setdefault("manual_interventions", [])

def render_factor_markdown_table(table: Dict[str, Any]) -> str:
    rows = [
        "| Factor | Situation | What smoking seems to do | Pattern note | Why hard to change | Done |",
        "|---|---|---|---|---|---|",
    ]
    all_rows = table.get("rows", {})
    for factor in SOURCE_ORDER:
        row = all_rows.get(factor)
        if not row:
            continue
        keys = row.get("keys", {})
        def val(k: str) -> str:
            return str(keys.get(k, {}).get("value") or "").replace("\n", " ").strip()
        rows.append(
            f"| {factor} | {val('situation')} | {val('smoking_link')} | {val('pattern_note')} | {val('stuck_reason')} | {row.get('done', False)} |"
        )
    if len(rows) == 2:
        rows.append("| - | - | - | - | - | - |")
    return "\n".join(rows)

def render_treatment_markdown_table(t: Dict[str, Any]) -> str:
    rows = [
        "| Factor | Active | Strategy name | Family | Status | Notes |",
        "|---|---|---|---|---|---|",
    ]
    factors = t.get("factors", {})
    active_factor = t.get("active_factor", "")
    for factor in SOURCE_ORDER:
        fobj = factors.get(factor)
        if not fobj:
            continue
        strategies = fobj.get("strategies", [])
        idx = fobj.get("active_strategy_index", 0)
        current = strategies[idx] if 0 <= idx < len(strategies) else None
        name = current.get("name", "") if current else ""
        family = current.get("family", "") if current else ""
        status = current.get("status", "") if current else fobj.get("status", "")
        notes = []
        if fobj.get("accepted_strategy_count"):
            notes.append(f"accepted={fobj.get('accepted_strategy_count')}")
        if fobj.get("round_index"):
            notes.append(f"round={fobj.get('round_index')}")
        rows.append(
            f"| {factor} | {'yes' if factor == active_factor else ''} | {name} | {family} | {status} | {'; '.join(notes)} |"
        )
    if len(rows) == 2:
        rows.append("| - | - | - | - | - | - |")
    return "\n".join(rows)

def render_manual_interventions_markdown(t: Dict[str, Any]) -> str:
    items = t.get("manual_interventions", [])
    rows = ["| # | Note |", "|---|---|"]
    if not items:
        rows.append("| - | None |")
    else:
        for i, item in enumerate(items, 1):
            note = str(item.get("text", "")).replace("\n", " ").strip()
            rows.append(f"| {i} | {note} |")
    return "\n".join(rows)


def render_strategy_tracker_markdown(t: Dict[str, Any]) -> str:
    _ensure_strategy_tracker(t)
    rows = ["| Use | Strategy | Source |", "|---|---|---|"]
    for entry in t.get("strategy_tracker", []):
        mark = "✓" if _strategy_display_mark(entry) else "✗"
        rows.append(f"| {mark} | {entry.get('strategy', '')} | {_strategy_source_text(entry)} |")
    return "\n".join(rows)

def _manual_intervention_context(session: Dict[str, Any]) -> str:
    _ensure_manual_interventions(session)
    items = session["treatment_table"].get("manual_interventions", [])
    if not items:
        return ""
    return "\n".join([f"- {x.get('text','')}" for x in items[-5:]])

def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    if t.get("done"):
        if t.get("session_close_offered"):
            return "We can pause here for today. You’ve already helped make the pattern much clearer, and that gives us something real to build on next time."
        return "We do not have to force anything else right now. We can pause here and keep what we learned."

    if client is None:
        return _freeform_treatment_fallback(session)

    recent = _recent_treatment_messages(session, limit=10)
    transcript = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in recent])
    stage_note = "first_treatment_turn" if not t.get("delivered_analysis") else "ongoing_treatment_turn"
    forced_strategy_notes = _forced_strategy_context(session)
    manual_notes = _manual_intervention_context(session)

    system_prompt = (
        "You are a warm, skilled psychotherapist working with a patient who is trying to stop smoking or using substances. "
        "You are now in the treatment stage, not the intake stage. "
        "Respond naturally and clinically, not as a state machine. "
        "Do not mention internal tables, labels, prompts, or strategy names. "
        "If the patient already answered something, build on it instead of repeating the same question. "
        "Do not over-summarize every turn. Use reflection only when it is useful. "
        "Vary your empathy language and avoid repetitive stock phrases. "
        "Be more like a real therapist: sometimes reflect, sometimes encourage, sometimes move directly to a next step. "
        "When a factor has a workable step, you can later transition naturally to another already-collected factor. "
        "Across treatment, gradually address all major collected factors rather than staying only on one forever. "
        "If the patient seems ready, go deeper. If they seem stuck, guide them concretely. "
        "Ask at most one question. "
        "Prefer concise but human therapist replies with one clear next step when useful."
    )

    user_prompt = (
        f"Treatment stage mode: {stage_note}\n\n"
        f"Case summary:\n{t.get('analysis_summary', '')}\n\n"
        f"Factor details:\n{_treatment_factor_context(session)}\n\n"
        + "Factors that should eventually be addressed during treatment: " + ", ".join(t.get('factor_order', [])) + "\n\n"
        + (f"Manual clinical guidance from the human supervisor:\n{manual_notes}\n\n" if manual_notes else "")
        + "Available strategy families for inspiration:\n- " + "\n- ".join(FREEFORM_STRATEGIES) + "\n\n"
        + "Available therapeutic directions/examples for inspiration:\n- " + "\n- ".join(FREEFORM_ACTIONABLES) + "\n\n"
        + f"Recent conversation:\n{transcript}\n\n"
        + "Write the therapist's next response only."
    )

    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_completion_tokens=260,
        )
        out = (resp.choices[0].message.content or "").strip()
        if out:
            t["delivered_analysis"] = True
            return out
    except Exception:
        pass
    return _freeform_treatment_fallback(session)

def translate_to_chinese_preview(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if client is None:
        return text
    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": "Translate the therapist reply into natural Chinese. Output only the Chinese translation."},
                {"role": "user", "content": text},
            ],
            temperature=0.2,
            max_completion_tokens=300,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or text
    except Exception:
        return text

def revise_therapist_reply(original_reply: str, editor_feedback: str) -> str:
    original_reply = (original_reply or "").strip()
    editor_feedback = (editor_feedback or "").strip()
    if not original_reply or not editor_feedback or client is None:
        return original_reply
    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the therapist reply according to the editor feedback. "
                        "Stay fully in character as a psychotherapist. "
                        "Output only the revised therapist reply in English."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Original reply:\n{original_reply}\n\nEditor feedback:\n{editor_feedback}",
                },
            ],
            temperature=0.7,
            max_completion_tokens=320,
        )
        out = (resp.choices[0].message.content or "").strip()
        return out or original_reply
    except Exception:
        return original_reply

def run_multi_agent_turn_preview(user_text: str, session: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not session or not isinstance(session, dict):
        session = initial_session_state()
    else:
        session = copy.deepcopy(session)
    user_text = (user_text or "").strip()
    if not user_text:
        return {
            "draft_response": "",
            "preview_zh": "",
            "session": session,
            "intake_table": session["intake_table"],
            "factor_table": session["factor_table"],
            "treatment_table": session["treatment_table"],
            "messages": session["messages"],
        }

    alarm = alarm_system_agent(user_text)
    session["messages"].append({"role": "user", "content": user_text})
    if alarm.get("triggered"):
        apply_alarm_state(session, user_text, alarm)
        draft = crisis_response_text(alarm.get("level", "high"))
    else:
        stage_transition(session, user_text)
        base = next_prompt(session, user_text)
        draft = therapist_rephrase(base, user_text, session["stage"])
    draft = therapist_rephrase(base, user_text, session["stage"])
    return {
        "draft_response": draft,
        "preview_zh": translate_to_chinese_preview(draft),
        "session": session,
        "intake_table": session["intake_table"],
        "factor_table": session["factor_table"],
        "treatment_table": session["treatment_table"],
        "messages": session["messages"],
    }

def finalize_pending_reply(session_state: Dict[str, Any], pending_reply: str):
    session = copy.deepcopy(session_state or initial_session_state())
    if (pending_reply or "").strip():
        session["messages"].append({"role": "assistant", "content": pending_reply.strip()})
    return (
        render_chat(session["messages"]),
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        "",
        "",
        "",
        False,
        0.0,
        "sent",
    )

def submit_message_for_review(message: str, session_state: Dict[str, Any]):
    result = run_multi_agent_turn_preview(message, session_state)
    now_ts = time.time()
    return (
        "",
        render_chat(result["messages"]),
        result["session"],
        render_intake_markdown(result["intake_table"]),
        render_factor_markdown_table(result["factor_table"]),
        render_treatment_markdown_table(result["treatment_table"]),
        render_manual_interventions_markdown(result["treatment_table"]),
        result["draft_response"],
        result["preview_zh"],
        "",
        True,
        now_ts,
        "pending_review",
    )

def handle_reviewer_action(editor_text: str, session_state: Dict[str, Any], pending_reply: str, pending_flag: bool, pending_ts: float):
    editor_text = (editor_text or "").strip()
    if not pending_flag:
        session = session_state or initial_session_state()
        return (
            render_chat(session["messages"]),
            session,
            render_intake_markdown(session["intake_table"]),
            render_factor_markdown_table(session["factor_table"]),
            render_treatment_markdown_table(session["treatment_table"]),
            render_manual_interventions_markdown(session["treatment_table"]),
            pending_reply,
            translate_to_chinese_preview(pending_reply) if pending_reply else "",
            editor_text,
            pending_flag,
            pending_ts,
            "idle",
        )
    if editor_text == "1":
        return finalize_pending_reply(session_state, pending_reply)
    if editor_text:
        revised = revise_therapist_reply(pending_reply, editor_text)
        session = session_state
        return (
            render_chat(session["messages"]),
            session,
            render_intake_markdown(session["intake_table"]),
            render_factor_markdown_table(session["factor_table"]),
            render_treatment_markdown_table(session["treatment_table"]),
            render_manual_interventions_markdown(session["treatment_table"]),
            revised,
            translate_to_chinese_preview(revised),
            "",
            True,
            time.time(),
            "revised_pending_review",
        )
    session = session_state
    return (
        render_chat(session["messages"]),
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        pending_reply,
        translate_to_chinese_preview(pending_reply) if pending_reply else "",
        "",
        pending_flag,
        pending_ts,
        "pending_review",
    )

def auto_send_if_timeout(session_state: Dict[str, Any], pending_reply: str, pending_flag: bool, pending_ts: float, editor_text: str):
    session = session_state or initial_session_state()
    if not pending_flag:
        return (
            render_chat(session["messages"]),
            session,
            render_intake_markdown(session["intake_table"]),
            render_factor_markdown_table(session["factor_table"]),
            render_treatment_markdown_table(session["treatment_table"]),
            render_manual_interventions_markdown(session["treatment_table"]),
            pending_reply,
            translate_to_chinese_preview(pending_reply) if pending_reply else "",
            editor_text,
            pending_flag,
            pending_ts,
            "idle",
        )
    if (editor_text or "").strip():
        return (
            render_chat(session["messages"]),
            session,
            render_intake_markdown(session["intake_table"]),
            render_factor_markdown_table(session["factor_table"]),
            render_treatment_markdown_table(session["treatment_table"]),
            render_manual_interventions_markdown(session["treatment_table"]),
            pending_reply,
            translate_to_chinese_preview(pending_reply) if pending_reply else "",
            editor_text,
            pending_flag,
            pending_ts,
            "pending_review",
        )
    if pending_ts and (time.time() - pending_ts >= 5.0):
        return finalize_pending_reply(session, pending_reply)
    return (
        render_chat(session["messages"]),
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        pending_reply,
        translate_to_chinese_preview(pending_reply) if pending_reply else "",
        editor_text,
        pending_flag,
        pending_ts,
        "pending_review",
    )

def apply_manual_treatment_intervention(intervention_text: str, session_state: Dict[str, Any]):
    session = copy.deepcopy(session_state or initial_session_state())
    intervention_text = (intervention_text or "").strip()
    _ensure_manual_interventions(session)
    if intervention_text:
        session["treatment_table"]["manual_interventions"].append({
            "text": intervention_text,
            "ts": time.time(),
        })
    return (
        session,
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        "",
    )


def load_history(history_text: str):
    session = rebuild_session_from_history(history_text)
    _ensure_strategy_tracker(session)
    return (
        render_chat(session["messages"]),
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        render_strategy_tracker_rows(session["treatment_table"]),
    )


def reset_all():
    session = initial_session_state()
    _ensure_strategy_tracker(session)
    return (
        [],
        session,
        render_intake_markdown(session["intake_table"]),
        render_factor_markdown_table(session["factor_table"]),
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        render_strategy_tracker_rows(session["treatment_table"]),
    )

def apply_manual_intervention(intervention_text: str, session_state: Dict[str, Any]):
    session = copy.deepcopy(session_state or initial_session_state())
    intervention_text = (intervention_text or "").strip()
    if intervention_text:
        tt = session.setdefault("treatment_table", {})
        items = tt.setdefault("manual_interventions", [])
        items.append({"text": intervention_text, "time": "manual"})
        _maybe_force_strategies_from_manual_text(session, intervention_text)
    _ensure_strategy_tracker(session)
    return (
        "",
        session,
        render_treatment_markdown_table(session["treatment_table"]),
        render_manual_interventions_markdown(session["treatment_table"]),
        render_strategy_tracker_rows(session["treatment_table"]),
    )

def build_gradio_app() -> gr.Blocks:
    with gr.Blocks(title="ChatThero") as demo:
        gr.Markdown("## ChatThero")
        chatbot = gr.Chatbot(label="Conversation", type="messages", height=520)
        txt = gr.Textbox(label="Message", placeholder="Type your message here...")

        with gr.Row():
            send = gr.Button("Send", variant="primary")
            reset = gr.Button("Reset")

        with gr.Accordion("Load history for debugging", open=False):
            history_txt = gr.Textbox(
                label="Paste history",
                lines=10,
                placeholder="Patient: ...\nTherapist: ...",
            )
            load_btn = gr.Button("Load history")

        with gr.Accordion("Treatment intervention", open=False):
            intervention_box = gr.Textbox(
                label="Manual intervention",
                lines=3,
                placeholder="例如：接下来把重点转到 money factor；更鼓励一点；更具体一点；不要再总结。",
            )
            intervention_btn = gr.Button("Apply intervention")

        session_state = gr.State(initial_session_state())

        gr.Markdown("### Intake Table")
        intake_md = gr.Markdown(render_intake_markdown(initial_session_state()["intake_table"]))

        gr.Markdown("### Factor Table")
        factor_md = gr.Markdown(render_factor_markdown_table(initial_session_state()["factor_table"]))

        gr.Markdown("### Treatment Plan Table")
        treatment_md = gr.Markdown(render_treatment_markdown_table(initial_session_state()["treatment_table"]))

        gr.Markdown("### Manual Interventions")
        intervention_md = gr.Markdown(render_manual_interventions_markdown(initial_session_state()["treatment_table"]))

        gr.Markdown("### Strategy Plan List")
        strategy_df = gr.Dataframe(
            headers=["Use", "Strategy", "Description", "Source"],
            datatype=["bool", "str", "str", "str"],
            value=render_strategy_tracker_rows(initial_session_state()["treatment_table"]),
            interactive=True,
            wrap=True,
            row_count=len(STATIC_STRATEGY_MASTER),
            col_count=(4, "fixed"),
        )
        strategy_apply_btn = gr.Button("Apply strategy table edits")

        send.click(
            submit_message,
            inputs=[txt, session_state],
            outputs=[txt, chatbot, session_state, intake_md, factor_md, treatment_md, intervention_md, strategy_df],
        )
        txt.submit(
            submit_message,
            inputs=[txt, session_state],
            outputs=[txt, chatbot, session_state, intake_md, factor_md, treatment_md, intervention_md, strategy_df],
        )

        reset.click(
            reset_all,
            inputs=None,
            outputs=[chatbot, session_state, intake_md, factor_md, treatment_md, intervention_md, strategy_df],
        )

        load_btn.click(
            load_history,
            inputs=[history_txt],
            outputs=[chatbot, session_state, intake_md, factor_md, treatment_md, intervention_md, strategy_df],
        )

        intervention_btn.click(
            apply_manual_intervention,
            inputs=[intervention_box, session_state],
            outputs=[intervention_box, session_state, treatment_md, intervention_md, strategy_df],
        )

        strategy_apply_btn.click(
            apply_strategy_tracker_edits,
            inputs=[strategy_df, session_state],
            outputs=[session_state, strategy_df],
        )
    return demo

app = gr.mount_gradio_app(app, build_gradio_app(), path="/gradio")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["api", "api_and_share", "gradio_share_only"], default="api")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--share-port", type=int, default=7860)
    args = parser.parse_args()

    if args.mode == "api":
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.mode == "api_and_share":
        import threading
        def run_api():
            uvicorn.run(app, host=args.host, port=args.port)
        threading.Thread(target=run_api, daemon=True).start()
        demo = build_gradio_app()
        demo.launch(server_name=args.host, server_port=args.share_port, share=True)
    else:
        demo = build_gradio_app()
        demo.launch(server_name=args.host, server_port=args.share_port, share=True)


# =============================================================================
# TREATMENT-ONLY OVERRIDES
# These overrides intentionally do NOT change intake / factor / load-history.
# They only replace treatment generation, progression, and treatment prompting.
# =============================================================================

def initial_treatment_table() -> Dict[str, Any]:
    return {
        "ready": False,
        "analysis_summary": "",
        "factor_order": [],
        "active_factor": "",
        "global_blocked_labels": [],
        "global_blocked_methods": [],
        "last_patient_feedback": "",
        "last_feedback_type": "pending",
        "delivered_analysis": False,
        "done": False,
        "session_close_offered": False,
        "transition_note": "",
        "semantic_anchor": {
            "theme": "",
            "patient_words": "",
            "source_label": "",
            "replacement_goal": "",
        },
        "patient_generation_asks_used": 0,
        "patient_generation_max_asks": 1,
        "method_feedback": {},
        "label_feedback": {},
        "checker_reports": [],
        "generation_round": 1,
        "factors": {},
    }

INTERVENTION_LABEL_LIBRARY = {
    "values_goal_exploration": {
        "strategy_families": ["Motivational Interviewing (MI)", "Strength-Based Approach"],
        "description": "Explore why change matters, what future goals are important, and what kind of person the patient wants to become.",
        "method_pool": [
            {
                "label": "future_family_reason",
                "title": "Future-family reason",
                "instruction": "One option is to name the future reason out loud in one short sentence, like: 'I’m trying to do this for my health and my future family.' Would that feel worth trying in one hard moment this week?",
                "detail": "Keep it in the patient's own words and tied to something genuinely important.",
                "implementation": "Use it in one exact trigger moment when the urge is strong, then move straight into the next planned step."
            },
            {
                "label": "healthier_identity_reminder",
                "title": "Healthier-identity reminder",
                "instruction": "A second option is to use one identity-based reminder, like: 'I’m trying to be someone who handles stress without smoking.' Would that fit better?",
                "detail": "This is not about perfection. It is about naming the direction the patient wants to move toward.",
                "implementation": "Use it once in the moment, then move on to the concrete action step."
            },
            {
                "label": "goal_card_prompt",
                "title": "Goal card prompt",
                "instruction": "A third option is to write one short goal cue on your phone or a card, like 'healthy family, steady mind,' and look at it before one predictable urge. Would that be realistic?",
                "detail": "The cue should be short and tied to the patient's actual goal.",
                "implementation": "Set it up before the day starts, and use it for one predictable trigger only."
            },
        ],
    },
    "trigger_pattern_mapping": {
        "strategy_families": ["Cognitive Behavioral Therapy (CBT)", "Coping Skill Development"],
        "description": "Map the trigger sequence: situation, thought, feeling, body cue, and urge.",
        "method_pool": [
            {
                "label": "first_warning_sign_map",
                "title": "First warning-sign map",
                "instruction": "One option is to identify the very first warning sign that tells you the smoking chain is starting — for example tight chest, wanting to leave, or racing thoughts. Could you identify that one sign this week?",
                "detail": "The goal is to catch the chain earlier, not to solve everything at once.",
                "implementation": "Pick one common trigger and identify the first warning sign during or right after it happens."
            },
            {
                "label": "high_risk_moment_note",
                "title": "High-risk moment note",
                "instruction": "A second option is to choose one high-risk moment — like after work or after criticism — and name it as your main smoking trigger for now. Would that be workable?",
                "detail": "We want one target moment instead of trying to fix every urge.",
                "implementation": "Use that one target moment as the place where all practice happens this week."
            },
            {
                "label": "trigger_chain_brief_log",
                "title": "Trigger-chain brief log",
                "instruction": "A third option is a tiny trigger-chain note: situation, feeling, urge. For example: 'boss blamed me / panicked / wanted to smoke.' Would you be open to trying that once?",
                "detail": "This is shorter than journaling and only meant to make the pattern clearer.",
                "implementation": "Use it once for one strong trigger this week, not for every cigarette."
            },
        ],
    },
    "cognitive_restructuring": {
        "strategy_families": ["Cognitive Behavioral Therapy (CBT)"],
        "description": "Identify and soften the automatic thought that makes smoking feel necessary.",
        "method_pool": [
            {
                "label": "pressure_not_emergency_reframe",
                "title": "Pressure-not-emergency reframe",
                "instruction": "One option is to answer the stress thought with one sentence like: 'This is pressure, not an emergency.' Would you be willing to try that once this week?",
                "detail": "The sentence should reduce catastrophe, not deny that pressure is real.",
                "implementation": "Use it at the exact moment the mind jumps from stress to urgency."
            },
            {
                "label": "not_only_way_reframe",
                "title": "Not-the-only-way reframe",
                "instruction": "A second option is to remind yourself: 'Smoking is one way I’ve handled this, but it isn’t the only way.' Would that fit better?",
                "detail": "This keeps the reframe realistic rather than preachy.",
                "implementation": "Use it once before choosing the next concrete coping move."
            },
            {
                "label": "friend_voice_reframe",
                "title": "Friend-voice reframe",
                "instruction": "A third option is to ask: 'If a friend were in this exact moment, what would I tell them to do first?' Would that feel more natural?",
                "detail": "This makes the thinking less harsh and more practical.",
                "implementation": "Use it in one hard moment, then choose the first action you would recommend to that friend."
            },
        ],
    },
    "mindfulness_observation": {
        "strategy_families": ["Mindfulness-Based Interventions (MBIs)"],
        "description": "Observe cravings, body sensations, and stress reactions without reacting immediately.",
        "method_pool": [
            {
                "label": "one_breath_observation",
                "title": "One-breath observation",
                "instruction": "One option is to stay with the urge for just one full breath before deciding anything. Would you be willing to try that once?",
                "detail": "This is not about making the urge disappear. It is about noticing it before acting.",
                "implementation": "Use it in one specific urge this week and stop there."
            },
            {
                "label": "body_sensation_notice",
                "title": "Body-sensation notice",
                "instruction": "A second option is to notice the first body sensation that shows up with the urge — like tight chest, restless hands, or jaw tension. Would that feel okay to try?",
                "detail": "You only need to notice one sensation.",
                "implementation": "Use it in the first few seconds of one urge, then move to the next planned step."
            },
            {
                "label": "urge_wave_name",
                "title": "Urge-wave name",
                "instruction": "A third option is to silently label the moment as 'urge wave' or 'stress wave' once before you act. Would that fit better?",
                "detail": "This helps treat the urge like an event rather than a command.",
                "implementation": "Use it once during one craving spike this week."
            },
        ],
    },
    "grounding_regulation": {
        "strategy_families": ["Coping Skill Development", "Harm Reduction Framework"],
        "description": "Bring the patient back into the present and lower physiological escalation slightly.",
        "method_pool": [
            {
                "label": "five_senses_grounding",
                "title": "Five-senses grounding",
                "instruction": "One option is a quick five-senses reset: name five things you see, four you can touch, three you hear, two you smell, and one you taste. Would you be willing to try that once when cravings hit?",
                "detail": "This helps shift attention from the urge to the present moment.",
                "implementation": "Use it during one strong craving or anxious moment this week."
            },
            {
                "label": "cold_water_reset",
                "title": "Cold-water reset",
                "instruction": "A second option is to run your hands under cold water before you decide about the cigarette. Would that feel realistic?",
                "detail": "The goal is a brief nervous-system reset, not a dramatic change.",
                "implementation": "Use it in one specific trigger moment this week."
            },
            {
                "label": "brief_walk_reset",
                "title": "Brief walk reset",
                "instruction": "A third option is to take a very short walk — even just to the sink, hallway, or outside door — before deciding about smoking. Would that be worth testing once?",
                "detail": "This creates movement and a small break in the automatic chain.",
                "implementation": "Use it in one predictable trigger this week."
            },
        ],
    },
    "routine_stabilization": {
        "strategy_families": ["Behavioral Activation (BA)", "Coping Skill Development"],
        "description": "Add structure to the day to reduce idle time and support stability.",
        "method_pool": [
            {
                "label": "morning_stretch_start",
                "title": "Morning stretch start",
                "instruction": "One option is to add a very short morning reset, like two minutes of stretching after you get up. Would that feel manageable?",
                "detail": "This is about creating a steadier start to the day, not building a perfect routine.",
                "implementation": "Do it once each morning for the next few days and notice whether it changes the tone of the day."
            },
            {
                "label": "after_work_transition_block",
                "title": "After-work transition block",
                "instruction": "A second option is to create one short after-work transition block — for example tea, shower, or 10 minutes of reading — before the time when you usually smoke. Would that fit better?",
                "detail": "This helps replace the old automatic after-work routine.",
                "implementation": "Choose one activity and tie it to the first 10–15 minutes after work."
            },
            {
                "label": "daily_schedule_brainstorm",
                "title": "Daily schedule brainstorm",
                "instruction": "A third option is to sketch a simple day structure with one morning anchor, one afternoon anchor, and one evening anchor. Would that feel useful to try?",
                "detail": "The schedule should be simple enough to actually use.",
                "implementation": "Write it once, then test it for one day before deciding whether to keep it."
            },
        ],
    },
    "activity_replacement": {
        "strategy_families": ["Behavioral Activation (BA)"],
        "description": "Replace use-linked time with meaningful or engaging activities.",
        "method_pool": [
            {
                "label": "reading_unwind_block",
                "title": "Reading unwind block",
                "instruction": "One option is to use reading as your unwind activity during the time when you would usually smoke. Would that be worth trying once or twice this week?",
                "detail": "Choose something easy to start, not something demanding.",
                "implementation": "Set aside one short reading block in the exact window where cravings usually rise."
            },
            {
                "label": "painting_restart_slot",
                "title": "Painting restart slot",
                "instruction": "A second option is to restart painting or drawing for a short block when cravings usually hit. Could that be realistic?",
                "detail": "This works best if it is tied to a specific time rather than left vague.",
                "implementation": "Prepare the materials ahead of time and use them in one predictable craving window."
            },
            {
                "label": "short_walk_hobby_swap",
                "title": "Short-walk hobby swap",
                "instruction": "A third option is to swap one smoking moment for a short walk or a hobby restart — even 10 minutes counts. Would that feel doable?",
                "detail": "This is about changing what happens first, not finding the perfect hobby.",
                "implementation": "Use it in one exact smoking window this week."
            },
        ],
    },
    "support_connection": {
        "strategy_families": ["Peer Support Programs", "Family and Social Support Involvement"],
        "description": "Use people, groups, or trusted relationships to reduce isolation and increase accountability.",
        "method_pool": [
            {
                "label": "online_support_group_explore",
                "title": "Online support group explore",
                "instruction": "One option is to look at one online support group or recovery community without committing to anything yet. Would that feel okay as a first step?",
                "detail": "Exploring is enough for now; this is not about forcing participation.",
                "implementation": "Spend 10 minutes looking at one option this week and just notice what it is like."
            },
            {
                "label": "listen_only_support_group",
                "title": "Listen-only support group",
                "instruction": "A second option is to attend or join one support space in listen-only mode, with no pressure to share. Would that be more realistic?",
                "detail": "Some patients do better starting by listening rather than speaking.",
                "implementation": "Choose one session or one online room and let yourself stay in observer mode."
            },
            {
                "label": "trusted_person_checkin",
                "title": "Trusted-person check-in",
                "instruction": "A third option is to tell one trusted person that this is a hard week and ask them to check in once. Would that feel more natural than a group?",
                "detail": "Support does not have to mean a big formal network.",
                "implementation": "Pick one person and send one short message this week."
            },
        ],
    },
    "psychoeducation_normalization": {
        "strategy_families": ["Psychoeducation on Addiction and Recovery"],
        "description": "Help the patient understand cravings, stress responses, and recovery as normal processes rather than personal failure.",
        "method_pool": [
            {
                "label": "stress_urge_explanation",
                "title": "Stress-urge explanation",
                "instruction": "One option is to pause and remind yourself that under stress the brain will often push for a fast relief habit, even when you do not want it. Would it help to hold that idea in mind in one hard moment?",
                "detail": "The point is to reduce shame and make the pattern more understandable.",
                "implementation": "Use the explanation in one real urge moment, then move into the next planned step."
            },
            {
                "label": "recovery_is_not_linear_note",
                "title": "Recovery-is-not-linear note",
                "instruction": "A second option is to use one normalization line like: 'Recovery is not linear, and one hard day does not erase my progress.' Would that be useful?",
                "detail": "This is meant to soften all-or-nothing thinking after slips or strong cravings.",
                "implementation": "Use it after a craving spike or setback, not as a generic slogan."
            },
            {
                "label": "sleep_food_stress_check",
                "title": "Sleep-food-stress check",
                "instruction": "A third option is to quickly check whether sleep, food, or stress load is making the urge louder. Would that be worth trying?",
                "detail": "This helps connect cravings to body load and daily conditions.",
                "implementation": "Use it once during a craving and note which factor seems most relevant."
            },
        ],
    },
    "relapse_prevention_planning": {
        "strategy_families": ["Relapse Prevention Strategies"],
        "description": "Prepare for high-risk moments with specific first moves, backup moves, and crisis planning.",
        "method_pool": [
            {
                "label": "if_then_trigger_plan",
                "title": "If-then trigger plan",
                "instruction": "One option is to build one if-then plan: 'If I hit my main trigger, then I do this first before deciding about smoking.' Would that be worth building together?",
                "detail": "A good plan has one trigger and one first action only.",
                "implementation": "Say the plan once now and use it the next time that exact trigger happens."
            },
            {
                "label": "backup_move_plan",
                "title": "Backup move plan",
                "instruction": "A second option is to choose one backup move if the first plan is not enough. Would having that second step ready help?",
                "detail": "This reduces the feeling that one imperfect moment ruins the whole effort.",
                "implementation": "Keep it to two steps only: first move, then one backup."
            },
            {
                "label": "crisis_contact_plan",
                "title": "Crisis contact plan",
                "instruction": "A third option is to write down one person to contact or one place to go if cravings spike hard. Would that feel useful?",
                "detail": "This is for higher-risk moments when the urge feels too big to manage alone.",
                "implementation": "Write down the contact or place ahead of time, before the next hard moment."
            },
        ],
    },
    "self_compassion_reframing": {
        "strategy_families": ["Self-Compassion Practices"],
        "description": "Reduce self-attack and build a kinder, steadier internal response.",
        "method_pool": [
            {
                "label": "friend_voice_reframe",
                "title": "Friend-voice reframe",
                "instruction": "One option is to ask what you would say to a friend in this same situation, then try saying that to yourself once. Would that feel worth trying?",
                "detail": "The point is not to become artificially positive, but less harsh and more useful.",
                "implementation": "Use it after a setback or during a shame-heavy craving moment."
            },
            {
                "label": "one_step_at_a_time_phrase",
                "title": "One-step-at-a-time phrase",
                "instruction": "A second option is to use one short phrase like 'one step at a time' when the pressure feels too big. Could that fit for you?",
                "detail": "Short phrases can work best when the mind feels overloaded.",
                "implementation": "Use it when you feel the urge to judge yourself or to give up."
            },
            {
                "label": "effort_acknowledgment_note",
                "title": "Effort-acknowledgment note",
                "instruction": "A third option is to acknowledge one effort you made that day, even if the day was hard. Would that be realistic?",
                "detail": "This shifts attention from failure-only scanning to effort recognition.",
                "implementation": "Do it once at the end of the day or after a hard craving moment."
            },
        ],
    },
}

FACTOR_STRATEGY_BLUEPRINTS = {
    "work": [
        {
            "strategy_id": "work_cbt",
            "name": "Work-trigger CBT plan",
            "family": "Cognitive Behavioral Therapy (CBT)",
            "target": "work",
            "pitch": "One work direction is to get clearer about the trigger chain itself, so the work urge is less automatic.",
            "strategy_brief": "CBT: identify work triggers, thoughts, and first warning signs.",
            "label": "trigger_pattern_mapping",
        },
        {
            "strategy_id": "work_coping",
            "name": "Work-grounding coping plan",
            "family": "Coping Skill Development",
            "target": "work",
            "pitch": "A second work direction is to use a concrete grounding skill to lower the stress spike a little before smoking happens.",
            "strategy_brief": "Coping skills: use grounding or regulation in the work trigger moment.",
            "label": "grounding_regulation",
        },
        {
            "strategy_id": "work_relapse",
            "name": "Work relapse-prevention plan",
            "family": "Relapse Prevention Strategies",
            "target": "work",
            "pitch": "A third work direction is to make one exact plan for the high-risk moment instead of trying to solve every cigarette at once.",
            "strategy_brief": "Relapse prevention: one trigger, one first move, and one backup move.",
            "label": "relapse_prevention_planning",
        },
    ],
    "family": [
        {
            "strategy_id": "family_support",
            "name": "Family-support plan",
            "family": "Family and Social Support Involvement",
            "target": "family",
            "pitch": "One family direction is to reduce isolation and build one small form of support around the hardest family moments.",
            "strategy_brief": "Family/social support: use people, trusted contact, or low-pressure support to reduce isolation.",
            "label": "support_connection",
        },
        {
            "strategy_id": "family_self_compassion",
            "name": "Family self-compassion plan",
            "family": "Self-Compassion Practices",
            "target": "family",
            "pitch": "A second family direction is to reduce the self-attack that often makes painful family moments even harder to carry.",
            "strategy_brief": "Self-compassion: respond to painful family moments with less self-attack and more steadiness.",
            "label": "self_compassion_reframing",
        },
        {
            "strategy_id": "family_mindfulness",
            "name": "Family mindfulness plan",
            "family": "Mindfulness-Based Interventions (MBIs)",
            "target": "family",
            "pitch": "A third family direction is to notice the emotional wave earlier, before the smoking urge fully takes over.",
            "strategy_brief": "Mindfulness: observe the emotional wave and the urge before reacting.",
            "label": "mindfulness_observation",
        },
    ],
    "money": [
        {
            "strategy_id": "money_psychoeducation",
            "name": "Money-stress psychoeducation plan",
            "family": "Psychoeducation on Addiction and Recovery",
            "target": "money",
            "pitch": "One money direction is to understand how constant stress is making the urge feel more immediate and convincing.",
            "strategy_brief": "Psychoeducation: understand stress, craving, and recovery without shame.",
            "label": "psychoeducation_normalization",
        },
        {
            "strategy_id": "money_routine",
            "name": "Money-routine stabilization plan",
            "family": "Behavioral Activation (BA)",
            "target": "money",
            "pitch": "A second money direction is to build a steadier routine around the times when money stress tends to pull you toward smoking.",
            "strategy_brief": "BA: reduce idle or chaotic time and create steadier daily anchors.",
            "label": "routine_stabilization",
        },
        {
            "strategy_id": "money_trigger",
            "name": "Money-trigger mapping plan",
            "family": "Cognitive Behavioral Therapy (CBT)",
            "target": "money",
            "pitch": "A third money direction is to map the money-trigger chain more clearly, so the urge is easier to catch earlier.",
            "strategy_brief": "CBT: identify money-linked triggers, thoughts, and warning signs.",
            "label": "trigger_pattern_mapping",
        },
    ],
    "social": [
        {
            "strategy_id": "social_peer",
            "name": "Social peer-support plan",
            "family": "Peer Support Programs",
            "target": "social",
            "pitch": "One social direction is to widen your sense of connection, so smoking is not the only way to feel linked to other people.",
            "strategy_brief": "Peer support: explore low-pressure support and belonging outside smoking.",
            "label": "support_connection",
        },
        {
            "strategy_id": "social_activity",
            "name": "Social activity-replacement plan",
            "family": "Behavioral Activation (BA)",
            "target": "social",
            "pitch": "A second social direction is to build activities and interests that compete with smoking-related social time.",
            "strategy_brief": "BA: use hobbies and meaningful activity to replace smoking-linked time.",
            "label": "activity_replacement",
        },
        {
            "strategy_id": "social_values",
            "name": "Social motivation plan",
            "family": "Motivational Interviewing (MI)",
            "target": "social",
            "pitch": "A third social direction is to reconnect with what kind of social life you actually want, beyond smoking-based belonging.",
            "strategy_brief": "MI: explore what kind of social life and identity matter most to you.",
            "label": "values_goal_exploration",
        },
    ],
    "other": [
        {
            "strategy_id": "other_values",
            "name": "General motivation plan",
            "family": "Motivational Interviewing (MI)",
            "target": "other",
            "pitch": "One direction is to reconnect with what matters most in the middle of this pattern.",
            "strategy_brief": "MI: clarify what matters and why change is important.",
            "label": "values_goal_exploration",
        },
        {
            "strategy_id": "other_grounding",
            "name": "General grounding plan",
            "family": "Coping Skill Development",
            "target": "other",
            "pitch": "A second direction is to build one concrete regulation skill for the hardest moments.",
            "strategy_brief": "Coping skills: use grounding or regulation before reacting.",
            "label": "grounding_regulation",
        },
        {
            "strategy_id": "other_routine",
            "name": "General routine plan",
            "family": "Behavioral Activation (BA)",
            "target": "other",
            "pitch": "A third direction is to add a little more structure and replacement activity around the hardest windows.",
            "strategy_brief": "BA: reduce idle time and add steadier anchors.",
            "label": "routine_stabilization",
        },
    ],
}

def initial_method_feedback_map() -> Dict[str, Any]:
    return {}

def get_method_feedback(session: Dict[str, Any], method_label: str) -> Dict[str, int]:
    feedback = session["treatment_table"].setdefault("method_feedback", {})
    if method_label not in feedback:
        feedback[method_label] = {"accept": 0, "reject": 0, "mentioned": 0}
    return feedback[method_label]

def get_label_feedback(session: Dict[str, Any], label: str) -> Dict[str, int]:
    feedback = session["treatment_table"].setdefault("label_feedback", {})
    if label not in feedback:
        feedback[label] = {"accept": 0, "reject": 0, "mentioned": 0}
    return feedback[label]

def method_obj_from_library(method_id: str, intervention_label: str, record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "method_id": method_id,
        "label": record["label"],
        "title": record["title"],
        "instruction": record["instruction"],
        "detail": record["detail"],
        "implementation": record["implementation"],
        "status": "candidate",
        "rejected_reason": "",
        "implementation_started": False,
        "patient_generated": False,
        "accept_count": 0,
        "reject_count": 0,
        "mentioned_count": 0,
    }

def step_obj_from_label(step_id: str, title: str, rationale: str, intervention_label: str) -> Dict[str, Any]:
    info = INTERVENTION_LABEL_LIBRARY[intervention_label]
    methods = [
        method_obj_from_library(f"{step_id}_m{i+1}", intervention_label, m)
        for i, m in enumerate(info["method_pool"][:3])
    ]
    return {
        "step_id": step_id,
        "title": title,
        "rationale": rationale,
        "intervention_label": intervention_label,
        "label_explainer": info["description"],
        "suggested_methods": methods,
        "active_method_index": 0,
        "status": "active",
        "patient_generated_option": "",
        "asked_for_patient_option": False,
        "patient_option_ask_count": 0,
    }

def strategy_obj_from_blueprint(bp: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    factor = bp["target"]
    situation = brief_factor_value(row, "situation") or factor
    smoking_link = brief_factor_value(row, "smoking_link") or "feel better for a moment"
    rationale_map = {
        "values_goal_exploration": f"It sounds like this {factor} pattern is tied to something important to the patient, and smoking may feel linked to coping or holding onto something meaningful.",
        "trigger_pattern_mapping": f"The {factor} trigger may be {situation}, and smoking may feel linked to {smoking_link}. Mapping that chain more clearly can make the urge easier to catch earlier.",
        "cognitive_restructuring": f"In the {factor} moments, the mind may be making the urge feel more urgent or necessary than it actually is.",
        "mindfulness_observation": f"In this {factor} pattern, the urge may rise fast. Observing it earlier may make the moment less automatic.",
        "grounding_regulation": f"The {factor} moment may be pushing the body into stress quickly. A concrete grounding move may help lower the spike a little.",
        "routine_stabilization": f"The {factor} pattern may be worse when the day feels chaotic, empty, or unstructured.",
        "activity_replacement": f"In the {factor} window, smoking may have become part of how the patient fills time or unwinds.",
        "support_connection": f"The {factor} pattern may feel heavier when the patient is carrying it alone or without enough support.",
        "psychoeducation_normalization": f"This {factor} pressure may be making the urge feel more immediate and convincing. Understanding the stress loop can reduce shame and confusion.",
        "relapse_prevention_planning": f"The {factor} problem may be most workable if we target one high-risk moment and plan for it ahead of time.",
        "self_compassion_reframing": f"In this {factor} pattern, self-criticism may be making the moment even harder to carry.",
    }
    step = step_obj_from_label(
        step_id=f"{bp['strategy_id']}_step1",
        title=bp["name"],
        rationale=rationale_map.get(bp["label"], f"This {factor} pattern may be more workable if we use this intervention direction."),
        intervention_label=bp["label"],
    )
    return {
        "strategy_id": bp["strategy_id"],
        "name": bp["name"],
        "family": bp["family"],
        "target": bp["target"],
        "pitch": bp["pitch"],
        "strategy_brief": bp["strategy_brief"],
        "steps": [step],
        "primary_label": bp["label"],
        "active_step_index": 0,
        "status": "candidate",
        "accepted": False,
        "needs_pitch": False,
        "implementation_mode": False,
        "last_feedback_type": "pending",
    }

def build_analysis_summary(session: Dict[str, Any]) -> str:
    pieces = []
    for factor in SOURCE_ORDER:
        row = session["factor_table"]["rows"].get(factor)
        if row and row.get("done"):
            situation = brief_factor_value(row, "situation")
            link = brief_factor_value(row, "smoking_link")
            stuck = brief_factor_value(row, "stuck_reason") or brief_factor_value(row, "pattern_note")
            if situation or link or stuck:
                pieces.append(f"{factor}: {situation}; smoking seems to {link}; this stays in place because {stuck}")
    if not pieces:
        return "Smoking seems tied to a few sources of pressure, and we are still mapping the pattern."
    return "Here is the pattern I am hearing: " + " | ".join(pieces)

def build_factor_strategies(factor: str, row: Dict[str, Any], session: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    blueprints = copy.deepcopy(FACTOR_STRATEGY_BLUEPRINTS.get(factor, FACTOR_STRATEGY_BLUEPRINTS["other"]))
    blocked_labels = set()
    blocked_methods = set()
    if session:
        blocked_labels = set(session["treatment_table"].get("global_blocked_labels", []))
        blocked_methods = set(session["treatment_table"].get("global_blocked_methods", []))
    strategies = []
    used_primary_labels = set()
    for bp in blueprints:
        if bp["label"] in blocked_labels:
            continue
        if bp["label"] in used_primary_labels:
            continue
        strategy = strategy_obj_from_blueprint(bp, row)
        # remove methods that have been blocked too many times
        step = strategy["steps"][0]
        filtered_methods = []
        for m in step["suggested_methods"]:
            if m["label"] in blocked_methods:
                continue
            filtered_methods.append(m)
        step["suggested_methods"] = filtered_methods[:3]
        if not step["suggested_methods"]:
            continue
        used_primary_labels.add(bp["label"])
        strategies.append(strategy)
    return strategies[:3]

def factor_treatment_obj(factor_id: str, strategies: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "factor_id": factor_id,
        "status": "candidate",
        "strategies": strategies,
        "active_strategy_index": 0,
        "accepted_strategy_count": 0,
        "required_accepted_strategies": 2,
        "can_exit_factor": False,
        "round_index": 1,
        "failed_rounds": 0,
        "succeeded_rounds": 0,
    }

def build_treatment_table(session: Dict[str, Any]) -> None:
    rows = session["factor_table"]["rows"]
    t = initial_treatment_table()
    t["ready"] = True
    t["analysis_summary"] = build_analysis_summary(session)
    factor_order = [f for f in SOURCE_ORDER if rows.get(f, {}).get("done")]
    if not factor_order:
        factor_order = ["other"]
        if "other" not in rows:
            rows["other"] = new_factor_row("other")
            rows["other"]["done"] = True
    t["factor_order"] = factor_order
    t["active_factor"] = factor_order[0]
    for factor in factor_order:
        strategies = build_factor_strategies(factor, rows[factor], session)
        if strategies:
            strategies[0]["status"] = "active"
            strategies[0]["needs_pitch"] = True
        t["factors"][factor] = factor_treatment_obj(factor, strategies)
    t["factors"][factor_order[0]]["status"] = "active"
    session["treatment_table"] = t
    refresh_checker_reports(session)

def current_factor_obj(session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    t = session["treatment_table"]
    factor_id = t.get("active_factor")
    return t.get("factors", {}).get(factor_id)

def current_strategy_obj(session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    factor_obj = current_factor_obj(session)
    if not factor_obj:
        return None
    idx = factor_obj.get("active_strategy_index", 0)
    strategies = factor_obj.get("strategies", [])
    if 0 <= idx < len(strategies):
        return strategies[idx]
    return None

def current_step_obj(strategy: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not strategy:
        return None
    idx = strategy.get("active_step_index", 0)
    steps = strategy.get("steps", [])
    if 0 <= idx < len(steps):
        return steps[idx]
    return None

def current_method_obj(step: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not step:
        return None
    idx = step.get("active_method_index", 0)
    methods = step.get("suggested_methods", [])
    if 0 <= idx < len(methods):
        return methods[idx]
    return None

def maybe_allow_factor_exit(factor_obj: Dict[str, Any]) -> None:
    factor_obj["can_exit_factor"] = factor_obj.get("accepted_strategy_count", 0) >= factor_obj.get("required_accepted_strategies", 2)

def next_factor(session: Dict[str, Any]) -> bool:
    t = session["treatment_table"]
    order = t.get("factor_order", [])
    cur = t.get("active_factor")
    if cur not in order:
        return False
    cur_idx = order.index(cur)
    for j in range(cur_idx + 1, len(order)):
        nxt_id = order[j]
        nxt = t["factors"][nxt_id]
        t["active_factor"] = nxt_id
        nxt["status"] = "active"
        if nxt.get("strategies"):
            nxt["active_strategy_index"] = 0
            nxt["strategies"][0]["status"] = "active"
            nxt["strategies"][0]["needs_pitch"] = True
        t["transition_note"] = cur
        refresh_checker_reports(session)
        return True
    return False

def regenerate_factor_strategies(session: Dict[str, Any], factor_id: str) -> bool:
    factor_obj = session["treatment_table"]["factors"].get(factor_id)
    row = session["factor_table"]["rows"].get(factor_id)
    if not factor_obj or not row:
        return False
    fresh = build_factor_strategies(factor_id, row, session)
    if len(fresh) < 3:
        return False
    factor_obj["strategies"] = fresh
    factor_obj["active_strategy_index"] = 0
    factor_obj["round_index"] = factor_obj.get("round_index", 1) + 1
    factor_obj["failed_rounds"] = factor_obj.get("failed_rounds", 0) + 1
    factor_obj["status"] = "active"
    fresh[0]["status"] = "active"
    fresh[0]["needs_pitch"] = True
    for s in fresh[1:]:
        s["status"] = "candidate"
        s["needs_pitch"] = False
    session["treatment_table"]["generation_round"] += 1
    refresh_checker_reports(session)
    return True

def next_available_strategy_within_factor(session: Dict[str, Any]) -> bool:
    factor_obj = current_factor_obj(session)
    if not factor_obj:
        return False
    strategies = factor_obj.get("strategies", [])
    start = factor_obj.get("active_strategy_index", 0) + 1
    for i in range(start, len(strategies)):
        strategy = strategies[i]
        if strategy.get("status") in {"accepted", "exhausted"}:
            continue
        factor_obj["active_strategy_index"] = i
        strategy["status"] = "active"
        strategy["needs_pitch"] = True
        session["treatment_table"]["transition_note"] = ""
        refresh_checker_reports(session)
        return True
    accepted = factor_obj.get("accepted_strategy_count", 0)
    if accepted <= 0:
        return regenerate_factor_strategies(session, factor_obj.get("factor_id", ""))
    return False

def advance_step_or_complete_strategy(session: Dict[str, Any]) -> None:
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    if not strategy or not step:
        return
    step["status"] = "completed"
    strategy["active_step_index"] += 1
    next_step = current_step_obj(strategy)
    if next_step is None:
        strategy["status"] = "accepted"
        strategy["accepted"] = True
        strategy["implementation_mode"] = False
        if factor_obj:
            factor_obj["accepted_strategy_count"] += 1
            factor_obj["succeeded_rounds"] = factor_obj.get("succeeded_rounds", 0) + 1
            maybe_allow_factor_exit(factor_obj)
            if factor_obj["can_exit_factor"]:
                factor_obj["status"] = "completed"
                if not next_factor(session):
                    session["treatment_table"]["done"] = True
                    session["treatment_table"]["session_close_offered"] = True
            else:
                if not next_available_strategy_within_factor(session):
                    session["treatment_table"]["done"] = True
                    session["treatment_table"]["session_close_offered"] = True
    refresh_checker_reports(session)

def add_blocked_label(session: Dict[str, Any], label: str) -> None:
    items = session["treatment_table"].setdefault("global_blocked_labels", [])
    if label and label not in items:
        items.append(label)

def add_blocked_method(session: Dict[str, Any], method_label: str) -> None:
    items = session["treatment_table"].setdefault("global_blocked_methods", [])
    if method_label and method_label not in items:
        items.append(method_label)

def update_method_feedback(session: Dict[str, Any], method: Dict[str, Any], verdict: str) -> None:
    method_fb = get_method_feedback(session, method["label"])
    label_fb = get_label_feedback(session, current_step_obj(current_strategy_obj(session))["intervention_label"])
    method_fb["mentioned"] += 1
    label_fb["mentioned"] += 1
    method["mentioned_count"] += 1
    if verdict == "accepted":
        method_fb["accept"] += 1
        label_fb["accept"] += 1
        method["accept_count"] += 1
    elif verdict in {"rejected", "confused"}:
        method_fb["reject"] += 1
        label_fb["reject"] += 1
        method["reject_count"] += 1
        if method_fb["reject"] >= 3:
            add_blocked_method(session, method["label"])
        if label_fb["reject"] >= 3:
            add_blocked_label(session, current_step_obj(current_strategy_obj(session))["intervention_label"])

def refresh_checker_reports(session: Dict[str, Any]) -> None:
    t = session["treatment_table"]
    reports = []
    factor_obj = current_factor_obj(session)
    if factor_obj:
        families = [s.get("family", "") for s in factor_obj.get("strategies", [])]
        labels = [s.get("primary_label", "") for s in factor_obj.get("strategies", [])]
        reports.append({
            "checker": "factor_design_checker",
            "ok": len(factor_obj.get("strategies", [])) == 3 and len(set(families)) == len(families) and len(set(labels)) == len(labels),
            "reason": "same factor must have exactly 3 strategies with different strategy families and different intervention labels",
            "families": families,
            "labels": labels,
        })
        method_labels = []
        for s in factor_obj.get("strategies", []):
            for step in s.get("steps", []):
                for method in step.get("suggested_methods", []):
                    method_labels.append(method.get("label", ""))
        reports.append({
            "checker": "method_diversity_checker",
            "ok": len(method_labels) == len(set(method_labels)),
            "reason": "method labels within the same factor must be distinct",
            "method_labels": method_labels,
        })
        active_strategy = current_strategy_obj(session)
        active_step = current_step_obj(active_strategy)
        active_method = current_method_obj(active_step)
        blocked_methods = set(t.get("global_blocked_methods", []))
        blocked_labels = set(t.get("global_blocked_labels", []))
        reports.append({
            "checker": "plan_agent_guard",
            "ok": not (
                active_method and active_method.get("label") in blocked_methods
            ) and not (
                active_step and active_step.get("intervention_label") in blocked_labels
            ),
            "reason": "current active method/label must not have been blocked by repeated rejection",
            "active_method": active_method.get("label", "") if active_method else "",
            "active_label": active_step.get("intervention_label", "") if active_step else "",
            "blocked_methods": sorted(blocked_methods),
            "blocked_labels": sorted(blocked_labels),
        })
    t["checker_reports"] = reports

def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return
    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict
    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)
    if not factor_obj or not strategy or not step or not method:
        refresh_checker_reports(session)
        return

    strategy["last_feedback_type"] = verdict

    if strategy.get("needs_pitch"):
        if verdict in {"accepted", "detail_request"}:
            strategy["needs_pitch"] = False
            refresh_checker_reports(session)
            return
        if verdict in {"rejected", "confused"}:
            strategy["status"] = "exhausted"
            next_available_strategy_within_factor(session)
            refresh_checker_reports(session)
            return

    if verdict == "detail_request":
        method["status"] = "accepted"
        method["implementation_started"] = True
        strategy["implementation_mode"] = True
        update_method_feedback(session, method, "accepted")
        refresh_checker_reports(session)
        return

    if verdict == "accepted":
        method["status"] = "accepted"
        if not method.get("implementation_started"):
            method["implementation_started"] = True
            strategy["implementation_mode"] = True
            update_method_feedback(session, method, "accepted")
        else:
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
        refresh_checker_reports(session)
        return

    if verdict in {"rejected", "confused"}:
        method["status"] = "rejected"
        method["rejected_reason"] = reply.strip()
        update_method_feedback(session, method, "rejected")
        # move to next method within this strategy
        methods = step.get("suggested_methods", [])
        nxt = step.get("active_method_index", 0) + 1
        while nxt < len(methods) and methods[nxt].get("label") in set(t.get("global_blocked_methods", [])):
            nxt += 1
        if nxt < len(methods):
            step["active_method_index"] = nxt
            methods[nxt]["status"] = "active"
        else:
            strategy["status"] = "exhausted"
            if not next_available_strategy_within_factor(session):
                maybe_allow_factor_exit(factor_obj)
                if factor_obj.get("can_exit_factor"):
                    factor_obj["status"] = "completed"
                    if not next_factor(session):
                        t["done"] = True
                        t["session_close_offered"] = True
                else:
                    t["done"] = True
                    t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    refresh_checker_reports(session)

def render_family_examples(family: str, limit: int = 2) -> str:
    family_examples = {
        "Motivational Interviewing (MI)": [
            "explore what matters most",
            "connect change to the patient's future goals",
            "draw out the patient's own reasons for change",
        ],
        "Cognitive Behavioral Therapy (CBT)": [
            "identify triggers and automatic thoughts",
            "map the urge chain more clearly",
            "catch the first warning sign earlier",
        ],
        "Mindfulness-Based Interventions (MBIs)": [
            "notice body sensations and urges without reacting immediately",
            "use one breath or one observation first",
        ],
        "Behavioral Activation (BA)": [
            "replace high-risk windows with meaningful activity",
            "add simple routine anchors to reduce idle time",
        ],
        "Relapse Prevention Strategies": [
            "make one if-then plan for the high-risk moment",
            "prepare a backup move before the next urge",
        ],
        "Peer Support Programs": [
            "explore low-pressure support options",
            "use belonging and accountability to reduce isolation",
        ],
        "Self-Compassion Practices": [
            "reduce self-attack after hard moments",
            "practice a kinder and steadier inner response",
        ],
        "Psychoeducation on Addiction and Recovery": [
            "understand craving and stress as patterns, not personal failure",
            "normalize recovery as non-linear",
        ],
        "Family and Social Support Involvement": [
            "use one trusted person or one small support step",
            "reduce isolation around the hardest moments",
        ],
        "Coping Skill Development": [
            "use a concrete grounding or regulation skill",
            "build a practical first move before smoking",
        ],
    }
    items = family_examples.get(family, [])[:limit]
    if not items:
        return ""
    return " Common ways to work from this direction include: " + "; ".join(items) + "."

def render_anchor_bridge(session: Dict[str, Any]) -> str:
    anchor = session["treatment_table"].get("semantic_anchor", {})
    theme = (anchor.get("theme") or "").strip()
    patient_words = (anchor.get("patient_words") or "").strip()
    replacement_goal = (anchor.get("replacement_goal") or "").strip()
    if not theme and not patient_words:
        return ""
    if patient_words:
        return f" I want to keep this tied to what you named earlier — {patient_words}. {replacement_goal}".strip()
    return f" I want to keep this tied to the same theme we already found here: {theme}. {replacement_goal}".strip()

def update_semantic_anchor(session: Dict[str, Any], label: str, patient_text: str) -> None:
    low = normalize_text(patient_text)
    anchor = session["treatment_table"].setdefault("semantic_anchor", {})
    if label == "values_goal_exploration":
        if any(x in low for x in ["family", "future", "health", "baby", "child"]):
            anchor["theme"] = "future goals and health"
            anchor["patient_words"] = patient_text.strip()
            anchor["source_label"] = label
            anchor["replacement_goal"] = "The next step should feel connected to that future, not like a random trick."
        elif any(x in low for x in ["stability", "steady", "keep going"]):
            anchor["theme"] = "protecting stability"
            anchor["patient_words"] = patient_text.strip()
            anchor["source_label"] = label
            anchor["replacement_goal"] = "The next step should act like a non-smoking way of getting a little steadier."
    elif label == "support_connection":
        anchor["theme"] = "not carrying it alone"
        anchor["patient_words"] = patient_text.strip()
        anchor["source_label"] = label
        anchor["replacement_goal"] = "The next step should make the burden feel a little more shared."
    elif label == "self_compassion_reframing":
        anchor["theme"] = "less self-attack"
        anchor["patient_words"] = patient_text.strip()
        anchor["source_label"] = label
        anchor["replacement_goal"] = "The next step should make the moment easier to carry, not harsher."
    elif label in {"grounding_regulation", "mindfulness_observation"}:
        anchor["theme"] = "getting more grounded"
        anchor["patient_words"] = patient_text.strip()
        anchor["source_label"] = label
        anchor["replacement_goal"] = "The next step should help bring you back into the moment a little."

def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        if strategy:
            return (
                f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
                f"One place I’d start is the {t.get('active_factor', '')} side of this, because it seems to have a strong link to smoking right now. "
                f"{strategy.get('pitch', '')}{render_family_examples(strategy.get('family', ''))} Does that direction feel like a reasonable place to begin?"
            )
        return f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')}"

    if t.get("done"):
        if t.get("session_close_offered"):
            return "That makes sense. We can stop here for today. You’ve already done something important by making the pattern clearer and trying to shape what could actually work for you."
        return "We do not have to force anything else right now. We can pause here, keep what we learned, and come back to it another time."

    if t.get("transition_note"):
        from_factor = t["transition_note"]
        to_factor = t.get("active_factor", "")
        t["transition_note"] = ""
        return f"We’ve done useful work on the {from_factor} side. I also want to make room for the {to_factor} side now, because it seems important too. {current_strategy_obj(session).get('pitch', '')}"

    if not factor_obj or not strategy or not step or not method:
        return "I want to stay with what feels most important and workable for you right now."

    if strategy.get("needs_pitch"):
        return f"{strategy.get('pitch', '')}{render_family_examples(strategy.get('family', ''))} Does that feel like a good place to work next?"

    if strategy.get("implementation_mode"):
        return (render_anchor_bridge(session) + " " + method.get("implementation", "")).strip()

    verdict = t.get("last_feedback_type")
    if verdict == "detail_request":
        return (render_anchor_bridge(session) + " " + method.get("detail", "") + " " + method.get("implementation", "")).strip()

    if verdict in {"rejected", "confused"}:
        return (
            f"I can understand why you wouldn’t feel confident in that one. "
            f"Let’s stay in the same overall direction but try a different concrete option. "
            f"{method.get('instruction', '')}"
        )

    return (render_anchor_bridge(session) + " " + method.get("instruction", "")).strip()


# =============================================================================
# TREATMENT INTERACTION OVERRIDES (intent-based progression)
# Only treatment feedback interpretation / prompting is changed below.
# Intake / factor table / load history are intentionally untouched.
# =============================================================================

def classify_treatment_feedback(text: str) -> str:
    low = normalize_text(text)

    if any(x in low for x in ["thanks", "thank you", "let's stop", "we can stop", "stop here", "enough for today", "that's enough"]):
        return "close"

    if any(x in low for x in [
        "what do you mean", "i don't understand", "what does that mean",
        "what do you mean by", "sign?", "what is that", "what's that",
        "i don't get it", "can you explain", "explain that"
    ]):
        return "clarification_request"

    if any(x in low for x in [
        "how should i do", "how do i do", "how exactly", "more details", "details",
        "what do i do first", "what would that look like", "how can i actually do it",
        "be more specific", "more specific", "how to use it", "how do i use it",
        "what should i do"
    ]):
        return "detail_request"

    if any(x in low for x in ["i don't know", "not sure what would help", "i have no idea", "don't know"]):
        return "dont_know"

    if any(x in low for x in [
        "i can try", "i could try", "i am willing", "i'll try", "i will try",
        "that sounds doable", "that seems doable", "that could work", "let's do that",
        "yes let's do that", "yes i can try", "maybe i could try", "sounds good to try",
        "so what do i do", "okay what should i do", "ok what should i do", "what's the next step",
        "can we try that", "i'm open to that"
    ]):
        return "ready_for_next_step"

    # acknowledgment without clear commitment
    if low in {"ok", "okay", "alright", "all right", "got it", "i see", "sure"} or any(
        x in low for x in ["okay.", "ok.", "alright.", "i see.", "got it."]
    ):
        return "acknowledgment_only"

    if any(x in low for x in NEGATIVE) or any(x in low for x in [
        "doesn't work", "didn't work", "i tried before", "i tried these", "i said",
        "i don't think this could work", "small action doesn't work", "say something could help me",
        "write something could work", "silently label doesn't work", "these kind of small action doesn't work",
        "i don't want to use this way", "i don't want this", "this won't help", "that won't help"
    ]):
        return "rejected"

    if any(x in low for x in POSITIVE) or any(x in low for x in ["fits", "that fits", "makes sense"]):
        return "acknowledgment_only"

    return "other"


def render_method_clarification(step: Dict[str, Any], method: Dict[str, Any]) -> str:
    label = step.get("intervention_label", "")
    title = method.get("title", "").strip()
    detail = method.get("detail", "").strip()
    implementation = method.get("implementation", "").strip()
    label_examples = render_label_examples(label)
    method_examples = {
        "trigger_pattern_mapping": "By a sign, I mean the earliest clue that the smoking chain is starting — for example a tight chest, wanting to leave, getting irritated quickly, or thoughts starting to race.",
        "grounding_regulation": "This just means a short reset that helps your body come down a little — for example cold water, a brief walk, or a five-senses exercise.",
        "mindfulness_observation": "This means noticing the urge or body sensation for a brief moment before reacting — for example one breath, one body sensation, or silently naming the urge as a wave.",
        "routine_stabilization": "This means building one small predictable part of the day — for example a short morning stretch, a brief after-work routine, or one simple daily anchor.",
        "activity_replacement": "This means putting another activity into the time when smoking usually happens — for example reading, painting, drawing, or a short walk.",
        "relapse_prevention_planning": "This means deciding ahead of time what happens in the high-risk moment — one trigger, one first move, and if needed one backup move.",
        "values_goal_exploration": "This means reconnecting the hard moment to something that genuinely matters to you — like health, family, stability, or the kind of life you want.",
        "cognitive_restructuring": "This means catching the thought that makes smoking feel necessary and answering it in a steadier way.",
        "support_connection": "This means finding one way not to carry the whole moment alone — for example one trusted person, one listen-only group, or one low-pressure support option.",
        "psychoeducation_normalization": "This means making sense of cravings and stress as patterns that happen under pressure, rather than treating them as proof that you are failing.",
        "self_compassion_reframing": "This means responding to the hard moment with less self-attack and a more useful inner voice."
    }
    explanation = method_examples.get(label, "This is just one concrete way of doing that step.")
    return f"{explanation} {detail} {label_examples} For this specific option, {title.lower()} would mean: {implementation}"


def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        if strategy:
            return (
                f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
                f"One place I’d start is the {t.get('active_factor', '')} side of this, because it seems to have a strong link to smoking right now. "
                f"{strategy.get('pitch', '')} Does that direction feel like a reasonable place to begin?"
            )
        return f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')}"

    if t.get("done"):
        if t.get("session_close_offered"):
            return "We can pause here for today. You have already helped make the pattern much clearer, and that gives us something real to build on next time."
        return "We do not have to force anything else right now. We can pause here and keep what we learned."

    if t.get("transition_note"):
        from_factor = t["transition_note"]
        to_factor = t.get("active_factor", "")
        t["transition_note"] = ""
        if strategy:
            return generate_factor_transition_text(from_factor, to_factor, t.get("last_patient_feedback", ""), session, f"{strategy.get('pitch', '')} Does that feel like a good place to go next?")
        return generate_factor_transition_text(from_factor, to_factor, t.get("last_patient_feedback", ""), session)

    if not factor_obj or not strategy or not step or not method:
        return "I want to stay with what feels most important and workable for you right now."

    if strategy.get("needs_pitch"):
        return f"{strategy.get('pitch', '')} Does that feel like a good place to work next?"

    verdict = t.get("last_feedback_type")

    if strategy.get("implementation_mode"):
        return (render_anchor_bridge(session) + " " + method.get("implementation", "")).strip()

    if verdict == "clarification_request":
        return (render_anchor_bridge(session) + " " + render_method_clarification(step, method)).strip()

    if verdict == "detail_request":
        return (render_anchor_bridge(session) + " " + method.get("detail", "") + " " + method.get("implementation", "")).strip()

    if verdict == "dont_know":
        return (
            "That’s okay. You do not have to come up with something on the spot. "
            + method.get("instruction", "")
        )

    if verdict == "acknowledgment_only":
        return (
            "Right. I just want to make sure the idea itself feels clear before we decide whether it is worth trying. "
            + render_method_clarification(step, method)
        )

    if verdict == "rejected":
        return (
            "I can understand why you would not feel much confidence in that one right now. "
            "Let’s stay in the same overall strategy only if there is a meaningfully different concrete option available; otherwise we will switch direction. "
            + method.get("instruction", "")
        )

    # default / ready-for-next-step / first presentation
    return (render_anchor_bridge(session) + " " + method.get("instruction", "")).strip()


def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return

    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict

    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)
    if not factor_obj or not strategy or not step or not method:
        refresh_checker_reports(session)
        return

    strategy["last_feedback_type"] = verdict

    # Strategy pitch stage: only explicit willingness should advance.
    if strategy.get("needs_pitch"):
        if verdict in {"ready_for_next_step", "detail_request"}:
            strategy["needs_pitch"] = False
            refresh_checker_reports(session)
            return
        if verdict in {"rejected"}:
            strategy["status"] = "exhausted"
            next_available_strategy_within_factor(session)
            refresh_checker_reports(session)
            return
        # clarification / acknowledgment / dont_know -> stay on same strategy and explain more
        refresh_checker_reports(session)
        return

    # clarification or simple acknowledgment should NOT advance and should NOT reject
    if verdict in {"clarification_request", "acknowledgment_only", "other"}:
        refresh_checker_reports(session)
        return

    if verdict == "dont_know":
        # stay on current method; prompt layer will guide with concrete option
        refresh_checker_reports(session)
        return

    if verdict in {"detail_request", "ready_for_next_step"}:
        method["status"] = "accepted"
        if not method.get("implementation_started"):
            method["implementation_started"] = True
            strategy["implementation_mode"] = True
            update_method_feedback(session, method, "accepted")
        else:
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
        refresh_checker_reports(session)
        return

    if verdict == "rejected":
        method["status"] = "rejected"
        method["rejected_reason"] = reply.strip()
        update_method_feedback(session, method, "rejected")

        methods = step.get("suggested_methods", [])
        nxt = step.get("active_method_index", 0) + 1
        while nxt < len(methods) and methods[nxt].get("label") in set(t.get("global_blocked_methods", [])):
            nxt += 1

        if nxt < len(methods):
            step["active_method_index"] = nxt
            methods[nxt]["status"] = "active"
        else:
            strategy["status"] = "exhausted"
            if not next_available_strategy_within_factor(session):
                maybe_allow_factor_exit(factor_obj)
                if factor_obj.get("can_exit_factor"):
                    factor_obj["status"] = "completed"
                    if not next_factor(session):
                        t["done"] = True
                        t["session_close_offered"] = True
                else:
                    t["done"] = True
                    t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    refresh_checker_reports(session)



# =============================================================================
# TREATMENT SIMPLIFIED OVERRIDES
# Keep intake / factor table / load history intact. Only simplify treatment.
# =============================================================================

def classify_treatment_feedback(text: str) -> str:
    low = normalize_text(text)
    if any(x in low for x in ["thanks", "thank you", "let's stop", "stop here", "enough for today"]):
        return "close"
    if any(x in low for x in ["what do you mean", "i don't understand", "sign?", "what is that", "explain"]):
        return "clarification_request"
    if any(x in low for x in ["how", "how exactly", "what should i do", "more specific", "next step", "what do i do first"]):
        return "detail_request"
    if any(x in low for x in ["i don't know", "not sure", "no idea"]):
        return "dont_know"
    if any(x in low for x in ["i can try", "that sounds doable", "let's do that", "i could try", "yes", "yeah", "sure", "i'll try", "willing"]):
        return "ready_for_next_step"
    if low in {"ok", "okay", "alright", "got it", "i see"}:
        return "acknowledgment_only"
    if any(x in low for x in ["doesn't work", "didn't work", "won't help", "don't want", "i don't think this could help", "no"]):
        return "rejected"
    return "other"

SIMPLIFIED_LABEL_GUIDE = {
    "values_goal_exploration": {
        "plain_name": "motivation and values",
        "purpose": "connect the smoking pattern to what matters to the patient",
        "examples": "future health, family plans, being steadier, feeling more in control",
    },
    "trigger_pattern_mapping": {
        "plain_name": "catching the trigger earlier",
        "purpose": "notice the trigger and the first sign that the smoking chain is starting",
        "examples": "after criticism, after work, when stressed, when alone, tight chest, wanting to leave, getting irritated",
    },
    "cognitive_restructuring": {
        "plain_name": "working with the thought pattern",
        "purpose": "soften the thought that smoking is the only or necessary answer in that moment",
        "examples": "pressure feels like emergency, 'i need a cigarette right now', 'i can't handle this without smoking'",
    },
    "mindfulness_observation": {
        "plain_name": "observing the urge",
        "purpose": "notice the urge and body sensations before reacting",
        "examples": "one breath, body sensation, noticing the wave of craving",
    },
    "grounding_regulation": {
        "plain_name": "grounding and calming the body",
        "purpose": "bring the body down a little before acting on the urge",
        "examples": "five senses grounding, cold water, brief walk, one slow breath",
    },
    "routine_stabilization": {
        "plain_name": "building more structure",
        "purpose": "reduce idle or chaotic time and create steadier anchors",
        "examples": "morning stretch, after-work transition, simple daily routine",
    },
    "activity_replacement": {
        "plain_name": "replacing the smoking window",
        "purpose": "use another activity in the time slot that usually goes to smoking",
        "examples": "reading, painting, drawing, walking, yoga",
    },
    "support_connection": {
        "plain_name": "using support",
        "purpose": "reduce isolation and make the burden less private",
        "examples": "one trusted person, online support group, listen-only group",
    },
    "psychoeducation_normalization": {
        "plain_name": "understanding the pattern",
        "purpose": "make cravings and stress responses more understandable and less shame-based",
        "examples": "stress makes urges feel urgent, recovery is not linear, sleep/food/stress load matters",
    },
    "relapse_prevention_planning": {
        "plain_name": "planning for the high-risk moment",
        "purpose": "prepare one first step and one backup step for a predictable trigger",
        "examples": "if-then plan, backup plan, crisis contact",
    },
    "self_compassion_reframing": {
        "plain_name": "being less hard on yourself",
        "purpose": "reduce self-attack and make the moment easier to carry",
        "examples": "what would you say to a friend, one step at a time, effort still counts",
    },
}

def simplified_label_info(label: str) -> Dict[str, str]:
    return SIMPLIFIED_LABEL_GUIDE.get(label, {
        "plain_name": label.replace("_", " "),
        "purpose": "work with this part of the smoking pattern in a practical way",
        "examples": "",
    })

def simplified_method_explanation(step: Dict[str, Any], method: Dict[str, Any]) -> str:
    info = simplified_label_info(step.get("intervention_label", ""))
    examples = info.get("examples", "")
    explanation = (
        f"What I mean here is {info['plain_name']}. "
        f"The point is to {info['purpose']}."
    )
    if examples:
        explanation += f" In real life that can look like {examples}."
    explanation += f" For this option, the concrete step is: {method.get('instruction', '')}"
    return explanation

def simplified_first_step(step: Dict[str, Any], method: Dict[str, Any]) -> str:
    return (
        f"Let’s keep it very small. {method.get('implementation', '')} "
        f"You do not have to change everything at once. Just try it in one real moment first."
    )

def refresh_checker_reports(session: Dict[str, Any]) -> None:
    # keep checker simple but still present
    t = session["treatment_table"]
    reports = []
    factor_obj = current_factor_obj(session)
    if factor_obj:
        families = [s.get("family", "") for s in factor_obj.get("strategies", [])]
        labels = [s.get("primary_label", "") for s in factor_obj.get("strategies", [])]
        reports.append({
            "checker": "factor_design_checker",
            "ok": len(factor_obj.get("strategies", [])) == 3 and len(set(families)) == len(families) and len(set(labels)) == len(labels),
            "reason": "same factor should keep 3 different strategy families and 3 different intervention labels",
            "families": families,
            "labels": labels,
        })
    t["checker_reports"] = reports

def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return

    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict

    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)
    if not factor_obj or not strategy or not step or not method:
        refresh_checker_reports(session)
        return

    strategy["last_feedback_type"] = verdict

    # accept strategy pitch
    if strategy.get("needs_pitch"):
        if verdict in {"ready_for_next_step", "detail_request", "acknowledgment_only"}:
            strategy["needs_pitch"] = False
            refresh_checker_reports(session)
            return
        if verdict == "rejected":
            strategy["status"] = "exhausted"
            next_available_strategy_within_factor(session)
            refresh_checker_reports(session)
            return
        refresh_checker_reports(session)
        return

    # clarification stays on same method
    if verdict == "clarification_request":
        refresh_checker_reports(session)
        return

    # asking how / wants concrete step -> stay on same method and go concrete
    if verdict == "detail_request":
        method["status"] = "accepted"
        method["implementation_started"] = True
        strategy["implementation_mode"] = True
        update_method_feedback(session, method, "accepted")
        refresh_checker_reports(session)
        return

    # simple acknowledgement does not automatically advance
    if verdict == "acknowledgment_only":
        refresh_checker_reports(session)
        return

    # don't know -> therapist should guide, no more asking patient again
    if verdict == "dont_know":
        t["patient_generation_asks_used"] = t.get("patient_generation_max_asks", 1)
        refresh_checker_reports(session)
        return

    if verdict == "ready_for_next_step":
        method["status"] = "accepted"
        if not method.get("implementation_started"):
            method["implementation_started"] = True
            strategy["implementation_mode"] = True
            update_method_feedback(session, method, "accepted")
        else:
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
        refresh_checker_reports(session)
        return

    if verdict == "rejected":
        method["status"] = "rejected"
        method["rejected_reason"] = reply.strip()
        update_method_feedback(session, method, "rejected")
        methods = step.get("suggested_methods", [])
        nxt = step.get("active_method_index", 0) + 1
        if nxt < len(methods):
            step["active_method_index"] = nxt
            methods[nxt]["status"] = "active"
        else:
            strategy["status"] = "exhausted"
            if not next_available_strategy_within_factor(session):
                maybe_allow_factor_exit(factor_obj)
                if factor_obj.get("can_exit_factor"):
                    factor_obj["status"] = "completed"
                    if not next_factor(session):
                        t["done"] = True
                        t["session_close_offered"] = True
                else:
                    t["done"] = True
                    t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    refresh_checker_reports(session)

def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        if strategy:
            return (
                f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
                f"One place I’d start is the {t.get('active_factor', '')} side of this, because it seems to have a strong link to smoking right now. "
                f"{strategy.get('pitch', '')} Does that direction feel like a reasonable place to begin?"
            )
        return f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')}"

    if t.get("done"):
        if t.get("session_close_offered"):
            return "That makes sense. We can stop here for today. You’ve already done something important by making the pattern clearer and starting to find directions that may actually help."
        return "We do not have to force anything else right now. We can pause here and come back another time."

    if t.get("transition_note"):
        from_factor = t["transition_note"]
        to_factor = t.get("active_factor", "")
        t["transition_note"] = ""
        strategy = current_strategy_obj(session)
        if strategy:
            return f"We have done some useful work on the {from_factor} side. I also want to make room for the {to_factor} side now. {strategy.get('pitch', '')} Does that feel okay?"
        return f"We have done some useful work on the {from_factor} side. I also want to make room for the {to_factor} side now."

    if not factor_obj or not strategy or not step or not method:
        return "I want to stay with what feels most important and workable for you right now."

    if strategy.get("needs_pitch"):
        return f"{strategy.get('pitch', '')} Does that feel like a good place to work next?"

    verdict = t.get("last_feedback_type")

    if verdict == "clarification_request":
        return simplified_method_explanation(step, method)

    if verdict == "detail_request":
        return simplified_first_step(step, method)

    if verdict == "dont_know":
        return (
            f"That’s okay. You do not have to figure it out on the spot. "
            f"{simplified_method_explanation(step, method)}"
        )

    if verdict == "acknowledgment_only":
        return (
            f"Right. I’m not trying to make it too complicated. "
            f"{simplified_method_explanation(step, method)} "
            f"Does that part feel clearer now?"
        )

    if verdict == "rejected":
        strategy = current_strategy_obj(session)
        step = current_step_obj(strategy)
        method = current_method_obj(step)
        if strategy and step and method:
            return (
                f"I can understand why that one would not feel useful to you. "
                f"Let’s stay in the same overall area, but try a different concrete option. "
                f"{method.get('instruction', '')}"
            )
        return "I can understand why that would not feel useful. Let’s try a different direction."

    if strategy.get("implementation_mode"):
        return simplified_first_step(step, method)

    # default: be simple and concrete
    return method.get("instruction", "")


# =============================================================================
# TREATMENT GENERALIZATION OVERRIDES v9
# Keep intake / factor table / load history intact. Only improve treatment.
# =============================================================================

def classify_treatment_feedback(text: str) -> str:
    low = normalize_text(text)
    if any(x in low for x in ["thanks", "thank you", "let's stop", "stop here", "enough for today"]):
        return "close"
    if any(x in low for x in ["what do you mean", "i don't understand", "what is that", "explain", "mean trigger", "mean sign"]):
        return "clarification_request"
    if any(x in low for x in ["how", "how exactly", "what should i do", "more specific", "next step", "what do i do first"]):
        return "detail_request"
    if any(x in low for x in ["i don't know", "not sure", "no idea"]):
        return "dont_know"
    if any(x in low for x in ["doesn't work", "didn't work", "won't help", "don't want", "i don't think this could help", "no"]):
        return "rejected"

    # If the user is supplying concrete content, treat it as progress rather than generic acknowledgment.
    token_count = len(low.split())
    if token_count >= 6 and any(x in low for x in ["when ", "because ", "trigger", "sign", "first", "usually", "boss", "after ", "wanting to", "getting "]):
        return "ready_for_next_step"

    if any(x in low for x in ["i can try", "that sounds doable", "let's do that", "i could try", "yes", "yeah", "sure", "i'll try", "willing"]):
        return "ready_for_next_step"
    if low in {"ok", "okay", "alright", "got it", "i see"}:
        return "acknowledgment_only"
    return "other"

def ensure_step_memory(step: Dict[str, Any]) -> None:
    step.setdefault("captured_details", {
        "trigger_text": "",
        "sign_text": "",
        "other_text": "",
    })

def capture_step_specific_details(step: Dict[str, Any], reply: str) -> None:
    ensure_step_memory(step)
    low = normalize_text(reply)
    mem = step["captured_details"]

    # Light-touch extraction for trigger-pattern work without making prompts too rigid.
    if step.get("intervention_label") == "trigger_pattern_mapping":
        # Trigger
        if "trigger" in low or "when " in low or "after " in low or "boss" in low:
            mem["trigger_text"] = reply.strip()
        # Sign
        if "sign" in low or "irritat" in low or "wanting to leave" in low or "get away" in low or "tight chest" in low or "racing" in low:
            mem["sign_text"] = reply.strip()

    elif step.get("intervention_label") == "values_goal_exploration":
        mem["other_text"] = reply.strip()

    elif step.get("intervention_label") in {"grounding_regulation", "mindfulness_observation", "routine_stabilization", "activity_replacement", "support_connection", "psychoeducation_normalization", "relapse_prevention_planning", "self_compassion_reframing"}:
        mem["other_text"] = reply.strip()

def current_progress_summary(step: Dict[str, Any]) -> str:
    ensure_step_memory(step)
    mem = step["captured_details"]
    parts = []
    if mem.get("trigger_text"):
        parts.append(f"the trigger seems to be {mem['trigger_text']}")
    if mem.get("sign_text"):
        parts.append(f"the first signs seem to be {mem['sign_text']}")
    if mem.get("other_text"):
        parts.append(mem["other_text"])
    return " and ".join(parts).strip()

def simplified_first_step(step: Dict[str, Any], method: Dict[str, Any]) -> str:
    summary = current_progress_summary(step)
    if step.get("intervention_label") == "trigger_pattern_mapping" and summary:
        return (
            f"Good. Now we have something concrete. {summary.capitalize()}. "
            f"For this week, you do not need to change everything. In that one moment, your only job is to notice: 'this is the start.' "
            f"If you want, you can just mentally mark it and stop there. We are only trying to catch it earlier, not force the cigarette away yet."
        )
    return (
        f"Let’s keep it very small. {method.get('implementation', '')} "
        f"You do not have to change everything at once. Just try it in one real moment first."
    )

def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return

    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict

    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)
    if not factor_obj or not strategy or not step or not method:
        refresh_checker_reports(session)
        return

    ensure_step_memory(step)
    if verdict in {"ready_for_next_step", "detail_request", "acknowledgment_only", "other"}:
        capture_step_specific_details(step, reply)

    strategy["last_feedback_type"] = verdict

    if strategy.get("needs_pitch"):
        if verdict in {"ready_for_next_step", "detail_request", "acknowledgment_only"}:
            strategy["needs_pitch"] = False
            refresh_checker_reports(session)
            return
        if verdict == "rejected":
            strategy["status"] = "exhausted"
            next_available_strategy_within_factor(session)
            refresh_checker_reports(session)
            return
        refresh_checker_reports(session)
        return

    if verdict == "clarification_request":
        refresh_checker_reports(session)
        return

    if verdict == "detail_request":
        method["status"] = "accepted"
        method["implementation_started"] = True
        strategy["implementation_mode"] = True
        update_method_feedback(session, method, "accepted")
        refresh_checker_reports(session)
        return

    if verdict == "acknowledgment_only":
        # Do not advance; just hold state.
        refresh_checker_reports(session)
        return

    if verdict == "dont_know":
        t["patient_generation_asks_used"] = t.get("patient_generation_max_asks", 1)
        refresh_checker_reports(session)
        return

    if verdict == "ready_for_next_step":
        method["status"] = "accepted"
        if not method.get("implementation_started"):
            method["implementation_started"] = True
            strategy["implementation_mode"] = True
            update_method_feedback(session, method, "accepted")
        else:
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
        refresh_checker_reports(session)
        return

    if verdict == "rejected":
        method["status"] = "rejected"
        method["rejected_reason"] = reply.strip()
        update_method_feedback(session, method, "rejected")
        methods = step.get("suggested_methods", [])
        nxt = step.get("active_method_index", 0) + 1
        if nxt < len(methods):
            step["active_method_index"] = nxt
            methods[nxt]["status"] = "active"
        else:
            strategy["status"] = "exhausted"
            if not next_available_strategy_within_factor(session):
                maybe_allow_factor_exit(factor_obj)
                if factor_obj.get("can_exit_factor"):
                    factor_obj["status"] = "completed"
                    if not next_factor(session):
                        t["done"] = True
                        t["session_close_offered"] = True
                else:
                    t["done"] = True
                    t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    refresh_checker_reports(session)

def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        if strategy:
            return (
                f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
                f"One place I’d start is the {t.get('active_factor', '')} side of this, because it seems to have a strong link to smoking right now. "
                f"{strategy.get('pitch', '')} Does that direction feel like a reasonable place to begin?"
            )
        return f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')}"

    if t.get("done"):
        if t.get("session_close_offered"):
            return "That makes sense. We can stop here for today. You’ve already done something important by making the pattern clearer and starting to find directions that may actually help."
        return "We do not have to force anything else right now. We can pause here and come back another time."

    if t.get("transition_note"):
        from_factor = t["transition_note"]
        to_factor = t.get("active_factor", "")
        t["transition_note"] = ""
        strategy = current_strategy_obj(session)
        if strategy:
            return f"We have done some useful work on the {from_factor} side. I also want to make room for the {to_factor} side now. {strategy.get('pitch', '')} Does that feel okay?"
        return f"We have done some useful work on the {from_factor} side. I also want to make room for the {to_factor} side now."

    if not factor_obj or not strategy or not step or not method:
        return "I want to stay with what feels most important and workable for you right now."

    if strategy.get("needs_pitch"):
        return f"{strategy.get('pitch', '')} Does that feel like a good place to work next?"

    verdict = t.get("last_feedback_type")
    ensure_step_memory(step)

    if verdict == "clarification_request":
        return simplified_method_explanation(step, method)

    if verdict == "detail_request":
        return simplified_first_step(step, method)

    if verdict == "dont_know":
        return (
            f"That’s okay. You do not have to figure it out on the spot. "
            f"{simplified_method_explanation(step, method)}"
        )

    if verdict == "acknowledgment_only":
        summary = current_progress_summary(step)
        if summary:
            return f"Right. So far, {summary}. We can stay with that and go one step at a time."
        return "Right. We can stay with this and keep it simple."

    if verdict == "rejected":
        strategy = current_strategy_obj(session)
        step = current_step_obj(strategy)
        method = current_method_obj(step)
        if strategy and step and method:
            return (
                f"I can understand why that one would not feel useful to you. "
                f"Let’s stay in the same overall area, but try a different concrete option. "
                f"{method.get('instruction', '')}"
            )
        return "I can understand why that would not feel useful. Let’s try a different direction."

    if strategy.get("implementation_mode"):
        return simplified_first_step(step, method)

    if verdict == "ready_for_next_step":
        progress = current_progress_summary(step)
        if progress:
            return simplified_first_step(step, method)
        return method.get("instruction", "")

    # default: be short and concrete
    return method.get("instruction", "")


# =============================================================================
# TREATMENT CONTEXT-SENSITIVE FLOW OVERRIDES v10
# Keep intake / factor table / load history intact. Only improve treatment flow.
# =============================================================================

def step_has_enough_info(step: Dict[str, Any]) -> bool:
    ensure_step_memory(step)
    mem = step["captured_details"]
    label = step.get("intervention_label")
    if label == "trigger_pattern_mapping":
        return bool(mem.get("trigger_text")) and bool(mem.get("sign_text"))
    return bool(mem.get("other_text")) or bool(mem.get("trigger_text")) or bool(mem.get("sign_text"))

def next_missing_question(step: Dict[str, Any]) -> str:
    ensure_step_memory(step)
    mem = step["captured_details"]
    label = step.get("intervention_label")
    if label == "trigger_pattern_mapping":
        if not mem.get("trigger_text"):
            return "What’s one trigger that comes up a lot for you?"
        if not mem.get("sign_text"):
            return "And when that happens, what is the first sign in you that tells you the smoking chain has started — for example wanting to get away, getting irritated, tight chest, or racing thoughts?"
    return "What part of this feels most true or most workable for you?"

def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return

    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict

    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)
    if not factor_obj or not strategy or not step or not method:
        refresh_checker_reports(session)
        return

    ensure_step_memory(step)

    if verdict in {"ready_for_next_step", "detail_request", "acknowledgment_only", "other"}:
        capture_step_specific_details(step, reply)

    strategy["last_feedback_type"] = verdict

    # Accept strategy pitch.
    if strategy.get("needs_pitch"):
        if verdict in {"ready_for_next_step", "detail_request", "acknowledgment_only"}:
            strategy["needs_pitch"] = False
            refresh_checker_reports(session)
            return
        if verdict == "rejected":
            strategy["status"] = "exhausted"
            next_available_strategy_within_factor(session)
            refresh_checker_reports(session)
            return
        refresh_checker_reports(session)
        return

    if verdict == "clarification_request":
        refresh_checker_reports(session)
        return

    # If the user wants specifics, enter implementation mode.
    if verdict == "detail_request":
        method["status"] = "accepted"
        method["implementation_started"] = True
        strategy["implementation_mode"] = True
        update_method_feedback(session, method, "accepted")
        refresh_checker_reports(session)
        return

    # "I don't know" means therapist should guide, not ask again.
    if verdict == "dont_know":
        t["patient_generation_asks_used"] = t.get("patient_generation_max_asks", 1)
        refresh_checker_reports(session)
        return

    # A plain acknowledgment should behave according to context.
    if verdict == "acknowledgment_only":
        # If we are already in implementation mode, acknowledgment usually means continue.
        if strategy.get("implementation_mode"):
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
            refresh_checker_reports(session)
            return

        # If the step still needs information, do not advance; just keep collecting.
        if not step_has_enough_info(step):
            refresh_checker_reports(session)
            return

        # If the step already has enough information, acknowledgment means it's workable enough.
        method["status"] = "accepted"
        if not method.get("implementation_started"):
            method["implementation_started"] = True
            strategy["implementation_mode"] = True
            update_method_feedback(session, method, "accepted")
        else:
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
        refresh_checker_reports(session)
        return

    if verdict == "ready_for_next_step":
        # If user has already supplied concrete content for this step, move forward.
        method["status"] = "accepted"
        if not method.get("implementation_started"):
            method["implementation_started"] = True
            strategy["implementation_mode"] = True
            update_method_feedback(session, method, "accepted")
        else:
            update_method_feedback(session, method, "accepted")
            strategy["implementation_mode"] = False
            advance_step_or_complete_strategy(session)
        refresh_checker_reports(session)
        return

    if verdict == "rejected":
        method["status"] = "rejected"
        method["rejected_reason"] = reply.strip()
        update_method_feedback(session, method, "rejected")
        methods = step.get("suggested_methods", [])
        nxt = step.get("active_method_index", 0) + 1
        if nxt < len(methods):
            step["active_method_index"] = nxt
            methods[nxt]["status"] = "active"
        else:
            strategy["status"] = "exhausted"
            if not next_available_strategy_within_factor(session):
                maybe_allow_factor_exit(factor_obj)
                if factor_obj.get("can_exit_factor"):
                    factor_obj["status"] = "completed"
                    if not next_factor(session):
                        t["done"] = True
                        t["session_close_offered"] = True
                else:
                    t["done"] = True
                    t["session_close_offered"] = True
        refresh_checker_reports(session)
        return

    refresh_checker_reports(session)

def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    factor_obj = current_factor_obj(session)
    strategy = current_strategy_obj(session)
    step = current_step_obj(strategy)
    method = current_method_obj(step)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        if strategy:
            return (
                f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
                f"One place I’d start is the {t.get('active_factor', '')} side of this, because it seems to have a strong link to smoking right now. "
                f"{strategy.get('pitch', '')} Does that direction feel like a reasonable place to begin?"
            )
        return f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')}"

    if t.get("done"):
        if t.get("session_close_offered"):
            return "That makes sense. We can stop here for today. You’ve already done something important by making the pattern clearer and starting to find directions that may actually help."
        return "We do not have to force anything else right now. We can pause here and come back another time."

    if t.get("transition_note"):
        from_factor = t["transition_note"]
        to_factor = t.get("active_factor", "")
        t["transition_note"] = ""
        strategy = current_strategy_obj(session)
        if strategy:
            return f"We have done some useful work on the {from_factor} side. I also want to make room for the {to_factor} side now. {strategy.get('pitch', '')} Does that feel okay?"
        return f"We have done some useful work on the {from_factor} side. I also want to make room for the {to_factor} side now."

    if not factor_obj or not strategy or not step or not method:
        return "I want to stay with what feels most important and workable for you right now."

    if strategy.get("needs_pitch"):
        return f"{strategy.get('pitch', '')} Does that feel like a good place to work next?"

    verdict = t.get("last_feedback_type")
    ensure_step_memory(step)

    if verdict == "clarification_request":
        return simplified_method_explanation(step, method)

    if verdict == "detail_request":
        return simplified_first_step(step, method)

    if verdict == "dont_know":
        return (
            f"That’s okay. You do not have to figure it out on the spot. "
            f"{simplified_method_explanation(step, method)}"
        )

    if verdict == "acknowledgment_only":
        # If we still need concrete information, ask only for the missing piece.
        if not step_has_enough_info(step):
            return next_missing_question(step)

        # If enough info is already present, move into the concrete first step.
        return simplified_first_step(step, method)

    if verdict == "rejected":
        strategy = current_strategy_obj(session)
        step = current_step_obj(strategy)
        method = current_method_obj(step)
        if strategy and step and method:
            return (
                f"I can understand why that one would not feel useful to you. "
                f"Let’s stay in the same overall area, but try a different concrete option. "
                f"{method.get('instruction', '')}"
            )
        return "I can understand why that would not feel useful. Let’s try a different direction."

    if strategy.get("implementation_mode"):
        return simplified_first_step(step, method)

    if verdict == "ready_for_next_step":
        # If the user already gave useful detail, do not repeat the same abstract prompt.
        if not step_has_enough_info(step):
            return next_missing_question(step)
        return simplified_first_step(step, method)

    return method.get("instruction", "")

# =============================================================================
# FREEFORM TREATMENT OVERRIDES
# Keep intake / factor table / load history intact.
# Replace only treatment-stage generation with a freer therapist mode.
# =============================================================================

FREEFORM_STRATEGIES = [
    "Motivational Interviewing (MI): Explore the individual's values and goals to ignite their motivation for change.",
    "Cognitive Behavioral Therapy (CBT): Identify and modify negative thought patterns and behaviors linked to substance use.",
    "Solution-Focused Brief Therapy (SFBT): Focus on the individual's strengths and past successes to achieve their recovery goals.",
    "Peer Support Programs: Leverage group support or mutual-help networks to foster accountability and a sense of belonging.",
    "Mindfulness-Based Interventions (MBIs): Incorporate mindfulness practices to improve emotional regulation and reduce cravings.",
    "Behavioral Activation (BA): Promote engaging in meaningful activities to replace substance-related behaviors.",
    "Relapse Prevention Strategies: Develop skills to recognize triggers and implement coping mechanisms to avoid relapse.",
    "Strength-Based Approach: Highlight the individual's resilience and personal resources to empower recovery efforts.",
    "Psychoeducation on Addiction and Recovery: Educate the individual about the effects of substances and the benefits of recovery.",
    "Harm Reduction Framework: Provide strategies to minimize immediate harm while working towards cessation.",
    "Family and Social Support Involvement: Engage family or trusted individuals in the process to strengthen the support network.",
    "Self-Compassion Practices: Encourage self-kindness to build confidence and reduce guilt associated with substance use.",
    "Coping Skill Development: Equip the individual with practical skills to manage stress, anxiety, and other challenges without substances.",
]

FREEFORM_ACTIONABLES = [
    "Explore specific hobbies or interests the patient can engage in to replace addictive behaviors.",
    "Develop a structured daily routine to bring stability and reduce idle time that might trigger relapse.",
    "Introduce grounding techniques such as sensory exercises or physical activities to manage anxiety or cravings.",
    "Suggest joining a support group or community to build social connections with individuals on similar journeys.",
    "Provide psychoeducation on how addiction affects the brain and emotional regulation.",
    "Work on identifying and addressing specific emotional triggers through reflective exercises.",
    "Practice assertive communication techniques for setting boundaries with peers or environments that encourage substance use.",
    "Encourage the patient to journal thoughts and emotions to identify patterns related to cravings or triggers.",
    "Introduce relaxation techniques such as progressive muscle relaxation or guided imagery.",
    "Help the patient set short-term and long-term goals to maintain focus and motivation.",
    "Explore mindfulness-based activities like meditation, yoga, or tai chi.",
    "Identify and reinforce the patient’s personal strengths and past successes.",
    "Provide education on the importance of nutrition, sleep, and exercise in supporting recovery.",
    "Develop a crisis plan for high-risk situations or intense cravings, including emergency contacts and actions.",
    "Encourage the patient to create a vision board or list of positive outcomes hoped for through recovery.",
    "Discuss gratitude practices to maintain perspective.",
    "Offer resources or referrals for complementary therapies such as art therapy, music therapy, or animal-assisted therapy.",
    "Support the patient in finding meaningful ways to contribute to community and purpose.",
]


def initial_treatment_table() -> Dict[str, Any]:
    return {
        "ready": False,
        "analysis_summary": "",
        "factor_order": [],
        "active_factor": "",
        "delivered_analysis": False,
        "done": False,
        "session_close_offered": False,
        "last_patient_feedback": "",
        "last_feedback_type": "pending",
        "strategies_catalog": FREEFORM_STRATEGIES,
        "actionable_catalog": FREEFORM_ACTIONABLES,
        "manual_interventions": [],
        "strategy_tracker": _make_strategy_tracker(),
    }

def build_analysis_summary(session: Dict[str, Any]) -> str:
    pieces = []
    for factor in SOURCE_ORDER:
        row = session["factor_table"]["rows"].get(factor)
        if row and row.get("done"):
            situation = brief_factor_value(row, "situation")
            link = brief_factor_value(row, "smoking_link")
            stuck = brief_factor_value(row, "stuck_reason") or brief_factor_value(row, "pattern_note")
            if situation or link or stuck:
                pieces.append(f"{factor}: {situation}; smoking seems to {link}; this stays in place because {stuck}")
    if not pieces:
        return "Smoking seems tied to a few sources of pressure, and we are still mapping the pattern."
    return "Here is the pattern I am hearing: " + " | ".join(pieces)

def build_treatment_table(session: Dict[str, Any]) -> None:
    rows = session["factor_table"]["rows"]
    t = initial_treatment_table()
    t["ready"] = True
    t["analysis_summary"] = build_analysis_summary(session)
    factor_order = [f for f in SOURCE_ORDER if rows.get(f, {}).get("done")]
    if not factor_order:
        factor_order = []
    t["factor_order"] = factor_order
    t["active_factor"] = factor_order[0] if factor_order else ""
    session["treatment_table"] = t
    _ensure_manual_interventions(session)
    _ensure_strategy_tracker(session)

def classify_treatment_feedback(text: str) -> str:
    low = normalize_text(text)
    if any(x in low for x in ["thanks", "thank you", "let's stop", "stop here", "enough for today"]):
        return "close"
    return "continue"

def update_treatment_table(session: Dict[str, Any], reply: str) -> None:
    t = session["treatment_table"]
    if not t.get("ready"):
        return
    verdict = classify_treatment_feedback(reply)
    t["last_patient_feedback"] = reply.strip()
    t["last_feedback_type"] = verdict
    if verdict == "close":
        t["done"] = True
        t["session_close_offered"] = True

def _treatment_factor_context(session: Dict[str, Any]) -> str:
    rows = session["factor_table"]["rows"]
    chunks = []
    for factor in SOURCE_ORDER:
        row = rows.get(factor)
        if not row or not row.get("done"):
            continue
        parts = []
        for key in ["situation", "smoking_link", "pattern_note", "stuck_reason"]:
            val = brief_factor_value(row, key)
            if val:
                parts.append(f"{key}={val}")
        if parts:
            chunks.append(f"{factor}: " + "; ".join(parts))
    return "\n".join(chunks)

def _recent_treatment_messages(session: Dict[str, Any], limit: int = 10) -> List[Dict[str, str]]:
    msgs = [m for m in session.get("messages", []) if m.get("role") in {"user", "assistant"}]
    return msgs[-limit:]


def _freeform_treatment_fallback(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    user_text = ""
    for m in reversed(session.get("messages", [])):
        if m.get("role") == "user":
            user_text = m.get("content", "")
            break

    forced_name = _first_forced_strategy_name(session)

    if not t.get("delivered_analysis"):
        t["delivered_analysis"] = True
        return (
            f"I want to pull the pattern together for a second. {t.get('analysis_summary', '')} "
            f"One place we could start is the {t.get('active_factor', 'work')} side of this, because it seems important right now. "
            f"What feels most true there when the urge starts?"
        )

    if forced_name:
        return (
            f"I want to take the next step from a {forced_name} direction and keep it practical. "
            f"Let’s make it concrete for the exact moment the urge shows up. "
            f"What feels most workable there right now?"
        )

    if "what should i do" in normalize_text(user_text) or "next step" in normalize_text(user_text):
        return "Let’s keep it very small and concrete. Choose one real moment this week when the urge is likely to show up, and we’ll build around that one moment first. What is that moment?"
    return "That makes sense. Let’s stay with the part that feels most important right now and make it concrete. What part of the pattern feels most pressing to you in this moment?"


def treatment_prompt(session: Dict[str, Any]) -> str:
    t = session["treatment_table"]
    if t.get("done"):
        if t.get("session_close_offered"):
            return "We can pause here for today. You’ve already helped make the pattern much clearer, and that gives us something real to build on next time."
        return "We do not have to force anything else right now. We can pause here and keep what we learned."

    if client is None:
        return _freeform_treatment_fallback(session)

    recent = _recent_treatment_messages(session, limit=10)
    transcript = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in recent])
    stage_note = "first_treatment_turn" if not t.get("delivered_analysis") else "ongoing_treatment_turn"
    manual_notes = _manual_intervention_context(session)
    forced_strategy_notes = _forced_strategy_context(session)
    forced_strategy_notes_detailed = _forced_strategy_context_detailed(session)
    first_forced_strategy = _first_forced_strategy_name(session)

    system_prompt = (
        "You are a warm, skilled psychotherapist working with a patient who is trying to stop smoking or using substances. "
        "You are now in the treatment stage, not the intake stage. "
        "You have already been given the case formulation and a menu of therapy strategies. "
        "Your job is to respond naturally and clinically, not as a state machine. "
        "Do not mention internal tables, labels, strategies, factors, checks, or prompts. "
        "Use the case and strategy menu only as background guidance. "
        "Be concrete, human, and adaptive. "
        "If the patient already answered a question, do not repeat the same question. Build on what they said. "
        "If the patient says yes, ok, or clearly gives permission to continue, move the work forward rather than looping. "
        "If the patient gives concrete content like a trigger, sign, value, coping habit, or fear, treat that as useful progress and go deeper. "
        "If you introduce a new therapeutic direction, follow it up with a concrete next move instead of leaving it hanging. "
        "You may stay with one factor long enough to make real progress, but over the course of treatment you must gradually address all major factors already collected in the case summary and factor details, rather than solving only one factor and stopping there. "
        "When one factor has a workable first step, you can later transition naturally to another collected factor that is also maintaining the smoking pattern. "
        "Ask at most one question. "
        "Prefer short, natural therapist responses with one concrete next step when appropriate. "
        "If the human doctor has forced one or more strategy families, you must prioritize them in the next reply if clinically possible. "
        "If the patient just rejected the current direction, pivot first to the doctor-forced strategy instead of repeating the rejected one. "
        "Treat manual clinical guidance from the human doctor as high-priority supervision."
    )

    user_prompt = (
        f"Treatment stage mode: {stage_note}\n\n"
        f"Case summary:\n{t.get('analysis_summary', '')}\n\n"
        f"Factor details:\n{_treatment_factor_context(session)}\n\n"
        + "Factors that should eventually be addressed during treatment: " + ", ".join(t.get('factor_order', [])) + "\n\n"
        + (f"Doctor-forced strategy families that should be prioritized in the next reply if clinically possible:\n{forced_strategy_notes_detailed}\n\n" if forced_strategy_notes_detailed else "")
        + (f"Highest-priority doctor-forced strategy for the next reply: {first_forced_strategy}\n\n" if first_forced_strategy else "")
        + (f"Manual clinical guidance from the human supervisor:\n{manual_notes}\n\n" if manual_notes else "")
        + "Available strategy families for inspiration:\n- " + "\n- ".join(FREEFORM_STRATEGIES) + "\n\n"
        + "Available therapeutic directions/examples for inspiration:\n- " + "\n- ".join(FREEFORM_ACTIONABLES) + "\n\n"
        + f"Recent conversation:\n{transcript}\n\n"
        + "Write the therapist's next response only."
    )

    try:
        resp = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_completion_tokens=260,
        )
        out = (resp.choices[0].message.content or "").strip()
        if out:
            t["delivered_analysis"] = True
            return out
    except Exception:
        pass
    return _freeform_treatment_fallback(session)

if __name__ == "__main__":
    main()
