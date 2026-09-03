import os
import re
import json
import copy
import hashlib
import gradio as gr
from typing import Any, Dict, List, Optional
from openai import OpenAI


# =========================
# 0. Config
# =========================
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
if not OPENAI_API_KEY:
    raise ValueError('Please set OPENAI_API_KEY in your environment.')

OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-5.4')
client = OpenAI(api_key=OPENAI_API_KEY)

TREATMENT_SCHEMA_VERSION = 2


# =========================
# 1. Domain Knowledge
# =========================
STAGES = ["ENGAGE", "ASSESS", "PLAN", "IMPLEMENT", "REASSESS"]

CONVERSATION_DOMAINS = ["UNKNOWN", "SMOKING_CESSATION", "OTHER"]

ASSESSMENT_MICRO_STEPS = [
    "CLARIFY_DOMAIN",
    "RAPPORT_AND_PRESENTING_CONCERN",
    "FOLLOW_UP_SALIENT_FACTOR",
    "SMOKING_HISTORY",
    "TRIGGERS_AND_FUNCTION",
    "ENVIRONMENT_AND_SOCIAL",
    "QUIT_HISTORY",
    "MOTIVATION_AND_AMBIVALENCE",
    "SYNTHESIZE_FACTORS",
    "PLAN_SELECTION",
    "IMPLEMENT_FIRST_STEP",
]

FIXED_ASSESSMENT_ORDER = [
    "SMOKING_HISTORY",
    "TRIGGERS_AND_FUNCTION",
    "ENVIRONMENT_AND_SOCIAL",
    "QUIT_HISTORY",
    "MOTIVATION_AND_AMBIVALENCE",
]

DOMAIN_TO_HUMAN_NAME = {
    "SMOKING_HISTORY": "smoking history",
    "TRIGGERS_AND_FUNCTION": "triggers and function of smoking",
    "ENVIRONMENT_AND_SOCIAL": "environment and social context",
    "QUIT_HISTORY": "quit history",
    "MOTIVATION_AND_AMBIVALENCE": "motivation and ambivalence",
}

DOMAIN_DEFAULTS = {
    "SMOKING_HISTORY": {
        "one_turn_goal": "Understand the basic smoking history.",
        "question_goal": "Learn duration and basic smoking exposure.",
        "recommended_question": "About how long has smoking been part of your life?",
        "emotion_to_reflect": "neutral",
        "reflection_style": "neutral_ack",
        "should_add_supportive_line": False,
    },
    "TRIGGERS_AND_FUNCTION": {
        "one_turn_goal": "Understand what tends to trigger smoking and what smoking does for the patient.",
        "question_goal": "Identify the hardest trigger moments.",
        "recommended_question": "When does the urge to smoke usually hit you the hardest?",
        "emotion_to_reflect": "neutral",
        "reflection_style": "neutral_ack",
        "should_add_supportive_line": False,
    },
    "ENVIRONMENT_AND_SOCIAL": {
        "one_turn_goal": "Understand who and what around the patient makes smoking easier or harder to resist.",
        "question_goal": "Learn about people, places, and routines around smoking.",
        "recommended_question": "Are there certain people, places, or routines around you that make it harder not to smoke?",
        "emotion_to_reflect": "neutral",
        "reflection_style": "neutral_ack",
        "should_add_supportive_line": False,
    },
    "QUIT_HISTORY": {
        "one_turn_goal": "Understand what happened in past quit attempts.",
        "question_goal": "Learn where past quit attempts started to break down.",
        "recommended_question": "When you tried to quit before, where did it usually start to get hardest?",
        "emotion_to_reflect": "discouraged",
        "reflection_style": "gentle_reflection",
        "should_add_supportive_line": False,
    },
    "MOTIVATION_AND_AMBIVALENCE": {
        "one_turn_goal": "Understand what matters to the patient about quitting right now.",
        "question_goal": "Learn what quitting means to the patient and what makes it hard.",
        "recommended_question": "What makes quitting matter to you right now?",
        "emotion_to_reflect": "torn",
        "reflection_style": "gentle_reflection",
        "should_add_supportive_line": False,
    },
}

SMOKING_TERMS = [
    "smoke", "smoking", "cigarette", "cigarettes", "nicotine",
    "tobacco", "vape", "vaping", "quit smoking", "stop smoking",
]

TREATMENT_KEYWORDS = [
    "patch", "gum", "lozenge", "nicotine replacement", "nrt",
    "varenicline", "bupropion", "chantix", "zyban",
    "medication", "medicine", "prescription", "quitline",
]

BANNED_STYLE_PHRASES = [
    "helpful starting point", "clearer picture", "smoking pattern", "your pattern",
    "that kind of awareness is useful", "gives us useful information",
    "helps me understand your routine", "helps me understand your pattern",
    "that helps me get a clearer picture", "that gives me a clearer picture",
    "thanks—that helps me understand", "thanks, that helps me understand",
    "helpful context", "useful context", "that makes sense in the context of",
    "it sounds like an important pattern", "what stands out to me is",
    "this gives me a better sense", "that helps me get a sense of",
    "this helps me understand", "awareness is useful", "helpful information",
    "useful information",
]

BANNED_CLICHE_PHRASES = [
    "wanting this to be different", "feeling pulled back", "can wear people down",
    "i can hear how frustrating that is", "that sounds really tiring",
    "that sounds really discouraging", "that can really take the wind out of you",
    "it has a lot of weight to it", "that's a big step", "that is a big step",
]

EMPATHY_LOW_QUALITY_PHRASES = [
    "that makes sense", "thanks for sharing that", "that is a big step",
    "that's a big step", "i appreciate you sharing that",
]

EMPATHY_WORDS = [
    "hard", "frustrating", "exhausting", "discouraging", "heavy",
    "overwhelming", "stuck", "tiring", "draining", "painful",
    "lonely", "worn down", "tough", "stressful", "pressured",
]

STRATEGIES = [
    "Motivational Interviewing (MI): Explore the individual's values and goals to support motivation for change.",
    "Cognitive Behavioral Therapy (CBT): Explore thoughts, triggers, and behaviors linked to smoking.",
    "Solution-Focused Brief Therapy (SFBT): Highlight strengths and exceptions when things went better.",
    "Mindfulness-Based Interventions (MBIs): Explore craving awareness and emotional regulation.",
    "Relapse Prevention Strategies: Understand relapse patterns and high-risk moments.",
    "Strength-Based Approach: Highlight persistence without sounding formulaic.",
    "Self-Compassion Practices: Reduce shame and self-criticism around past attempts.",
]

PREDEFINED_STRATEGIES = [
    "Explore the situations in which cravings hit the hardest.",
    "Identify what smoking seems to do for the patient emotionally or practically.",
    "Understand what happened in the most recent quit attempt.",
    "Explore the role of stress, routine, and social context.",
    "Clarify what makes quitting matter right now.",
    "Understand what makes quitting feel hard or costly.",
]


# =========================
# 2. JSON Schemas
# =========================
def anyof_string_or_null() -> Dict[str, Any]:
    return {"anyOf": [{"type": "string"}, {"type": "null"}]}


def anyof_int_or_null() -> Dict[str, Any]:
    return {"anyOf": [{"type": "integer"}, {"type": "null"}]}


def anyof_bool_or_null() -> Dict[str, Any]:
    return {"anyOf": [{"type": "boolean"}, {"type": "null"}]}


STATE_TRACKER_SCHEMA = {
    "type": "object",
    "properties": {
        "current_stage": {"type": "string", "enum": STAGES},
        "conversation_domain": {"type": "string", "enum": CONVERSATION_DOMAINS},
        "domain_confirmed": {"type": "boolean"},
        "assessment_micro_step": {"type": "string", "enum": ASSESSMENT_MICRO_STEPS},
        "presenting_concern": {"type": "string"},
        "domain_evidence": {"type": "array", "items": {"type": "string"}},
        "smoking_history": {
            "type": "object",
            "properties": {
                "years_smoking": anyof_string_or_null(),
                "typical_amount": anyof_string_or_null(),
                "first_cigarette_timing": anyof_string_or_null(),
                "peak_times": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["years_smoking", "typical_amount", "first_cigarette_timing", "peak_times"],
            "additionalProperties": False,
        },
        "triggers_and_function": {
            "type": "object",
            "properties": {
                "triggers": {"type": "array", "items": {"type": "string"}},
                "function_of_smoking": {"type": "array", "items": {"type": "string"}},
                "high_risk_moments": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["triggers", "function_of_smoking", "high_risk_moments"],
            "additionalProperties": False,
        },
        "environment_and_social": {
            "type": "object",
            "properties": {
                "people_around_smoke": {"type": "array", "items": {"type": "string"}},
                "environmental_cues": {"type": "array", "items": {"type": "string"}},
                "stress_contexts": {"type": "array", "items": {"type": "string"}},
                "support_people": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["people_around_smoke", "environmental_cues", "stress_contexts", "support_people"],
            "additionalProperties": False,
        },
        "quit_history": {
            "type": "object",
            "properties": {
                "has_tried_before": anyof_bool_or_null(),
                "recent_attempt_summary": anyof_string_or_null(),
                "longest_quit_duration": anyof_string_or_null(),
                "what_helped": {"type": "array", "items": {"type": "string"}},
                "what_did_not_help": {"type": "array", "items": {"type": "string"}},
                "relapse_patterns": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "has_tried_before", "recent_attempt_summary", "longest_quit_duration",
                "what_helped", "what_did_not_help", "relapse_patterns",
            ],
            "additionalProperties": False,
        },
        "motivation_and_ambivalence": {
            "type": "object",
            "properties": {
                "reasons_to_quit": {"type": "array", "items": {"type": "string"}},
                "reasons_it_is_hard": {"type": "array", "items": {"type": "string"}},
                "readiness_0_to_10": anyof_int_or_null(),
                "confidence_0_to_10": anyof_int_or_null(),
            },
            "required": [
                "reasons_to_quit", "reasons_it_is_hard", "readiness_0_to_10", "confidence_0_to_10",
            ],
            "additionalProperties": False,
        },
        "info_gaps": {"type": "array", "items": {"type": "string"}},
        "case_summary": {"type": "string"},
    },
    "required": [
        "current_stage", "conversation_domain", "domain_confirmed", "assessment_micro_step",
        "presenting_concern", "domain_evidence", "smoking_history", "triggers_and_function",
        "environment_and_social", "quit_history", "motivation_and_ambivalence", "info_gaps",
        "case_summary",
    ],
    "additionalProperties": False,
}

PLANNER_SCHEMA = {
    "type": "object",
    "properties": {
        "current_stage": {"type": "string", "enum": STAGES},
        "conversation_domain": {"type": "string", "enum": CONVERSATION_DOMAINS},
        "domain_confirmed": {"type": "boolean"},
        "assessment_micro_step": {"type": "string", "enum": ASSESSMENT_MICRO_STEPS},
        "one_turn_goal": {"type": "string"},
        "emotional_priority": {"type": "string", "enum": ["low", "medium", "high"]},
        "emotion_to_reflect": {"type": "string"},
        "reflection_style": {
            "type": "string",
            "enum": ["neutral_ack", "brief_validation", "gentle_reflection", "deeper_reflection"],
        },
        "should_add_supportive_line": {"type": "boolean"},
        "question_goal": {"type": "string"},
        "should_ask_question": {"type": "boolean"},
        "question_budget": {"type": "integer", "minimum": 0, "maximum": 1},
        "question_style": {
            "type": "string",
            "enum": ["none", "single_gentle_open_question", "single_specific_question"],
        },
        "target_domain": {"type": "string"},
        "recommended_question": {"type": "string"},
        "should_transition_to_plan": {"type": "boolean"},
        "treatment_discussion_allowed": {"type": "boolean"},
        "plan_outline": {"type": "array", "items": {"type": "string"}},
        "reasoning_brief": {"type": "string"},
    },
    "required": [
        "current_stage", "conversation_domain", "domain_confirmed", "assessment_micro_step",
        "one_turn_goal", "emotional_priority", "emotion_to_reflect", "reflection_style",
        "should_add_supportive_line", "question_goal", "should_ask_question", "question_budget",
        "question_style", "target_domain", "recommended_question", "should_transition_to_plan",
        "treatment_discussion_allowed", "plan_outline", "reasoning_brief",
    ],
    "additionalProperties": False,
}

FOLLOWUP_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_followup": {"type": "boolean"},
        "followup_target": {"type": "string"},
        "why_followup_matters": {"type": "string"},
        "followup_question": {"type": "string"},
        "followup_emotion": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": [
        "needs_followup", "followup_target", "why_followup_matters",
        "followup_question", "followup_emotion", "confidence",
    ],
    "additionalProperties": False,
}

STRATEGY_SCHEMA = {
    "type": "object",
    "properties": {
        "primary_strategy": {"type": "string"},
        "secondary_strategy": {"type": "string"},
        "selected_tactics": {"type": "array", "items": {"type": "string"}},
        "why_this_fits_now": {"type": "string"},
        "tone_guidance": {"type": "string"},
        "what_to_avoid": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "primary_strategy", "secondary_strategy", "selected_tactics",
        "why_this_fits_now", "tone_guidance", "what_to_avoid",
    ],
    "additionalProperties": False,
}

STYLE_CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_rewrite": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "kept_micro_goal": {"type": "string"},
        "contains_treatment_leak": {"type": "boolean"},
        "contains_domain_leak": {"type": "boolean"},
        "sounds_llmish": {"type": "boolean"},
        "sounds_cliche": {"type": "boolean"},
        "lacks_empathy": {"type": "boolean"},
        "final_response": {"type": "string"},
    },
    "required": [
        "needs_rewrite", "issues", "kept_micro_goal", "contains_treatment_leak",
        "contains_domain_leak", "sounds_llmish", "sounds_cliche", "lacks_empathy",
        "final_response",
    ],
    "additionalProperties": False,
}


# =========================
# 4. Core Utilities
# =========================
def initial_session_state() -> Dict[str, Any]:
    return {
        "messages": [],
        "clinical_state": {
            "current_stage": "ENGAGE",
            "conversation_domain": "UNKNOWN",
            "domain_confirmed": False,
            "assessment_micro_step": "CLARIFY_DOMAIN",
            "presenting_concern": "",
            "domain_evidence": [],
            "smoking_history": {
                "years_smoking": None,
                "typical_amount": None,
                "first_cigarette_timing": None,
                "peak_times": [],
            },
            "triggers_and_function": {
                "triggers": [],
                "function_of_smoking": [],
                "high_risk_moments": [],
            },
            "environment_and_social": {
                "people_around_smoke": [],
                "environmental_cues": [],
                "stress_contexts": [],
                "support_people": [],
            },
            "quit_history": {
                "has_tried_before": None,
                "recent_attempt_summary": None,
                "longest_quit_duration": None,
                "what_helped": [],
                "what_did_not_help": [],
                "relapse_patterns": [],
            },
            "motivation_and_ambivalence": {
                "reasons_to_quit": [],
                "reasons_it_is_hard": [],
                "readiness_0_to_10": None,
                "confidence_0_to_10": None,
            },
            "info_gaps": ["conversation topic not yet confirmed"],
            "case_summary": "The patient has not yet explicitly confirmed that the topic is smoking. First clarify what change they are trying to make before asking domain-specific questions.",
        },
        "planner_output": {},
        "followup_output": {},
        "strategy_output": {},
        "style_output": {},
        "treatment_memory": {
            "enabled": False,
            "schema_version": TREATMENT_SCHEMA_VERSION,
            "source": "intake_only",
            "summary_delivered": False,
            "factor_order": [],
            "active_factor": "",
            "required_accepted": 2,
            "accepted_plan_ids": [],
            "rejected_plan_ids": [],
            "factors": {},
            "session_close_allowed": False,
            "generated_from_case_summary": "",
        },
        "turn_id": 0,
        "session_meta": {
            "history_sanitized": True,
            "treatment_restore_policy": "drop_and_rebuild_from_intake",
            "treatment_initialized_once": False,
        },
    }


def pretty(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError(f"Failed to parse JSON from:\n{text}")


def schema_response_format(name: str, schema: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def transcript_text(messages: List[Dict[str, str]], max_turns: int = 12) -> str:
    recent = messages[-max_turns:]
    lines = []
    for m in recent:
        role = "Patient" if m["role"] == "user" else "Clinician"
        lines.append(f"{role}: {m['content']}")
    return "\n".join(lines)


def ui_chat_history(messages: List[Dict[str, str]]) -> List[tuple]:
    display = []
    current_user = None
    for m in messages:
        if m["role"] == "user":
            current_user = m["content"]
        elif m["role"] == "assistant":
            display.append((current_user, m["content"]))
            current_user = None
    return display


def call_json_agent(
    developer_prompt: str,
    user_prompt: str,
    schema_name: str,
    schema: Dict[str, Any],
    model: str = OPENAI_MODEL,
    temperature: float = 0.2,
    max_completion_tokens: int = 900,
) -> Dict[str, Any]:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "developer", "content": developer_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        response_format=schema_response_format(schema_name, schema),
    )
    return extract_json(resp.choices[0].message.content)


def call_text_agent(
    messages: List[Dict[str, str]],
    model: str = OPENAI_MODEL,
    temperature: float = 0.25,
    max_completion_tokens: int = 200,
) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def stable_pick(options: List[str], key: str) -> str:
    if not options:
        return ""
    idx = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % len(options)
    return options[idx]


def recent_assistant_text(messages: List[Dict[str, str]], n: int = 3) -> str:
    texts = [m["content"].lower() for m in messages if m["role"] == "assistant"]
    return " ".join(texts[-n:])


def pick_non_repetitive(options: List[str], key: str, recent_text: str) -> str:
    clean = [x for x in options if x.lower() not in recent_text]
    if clean:
        return stable_pick(clean, key)
    return stable_pick(options, key)


def count_question_marks(text: str) -> int:
    return text.count("?") + text.count("？")


def has_any_content(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(isinstance(x, str) and x.strip() for x in value)
    return bool(value)


def contains_treatment_leak(text: str) -> bool:
    lower = text.lower()
    return any(k in lower for k in TREATMENT_KEYWORDS)


def contains_banned_style_phrase(text: str) -> bool:
    lower = text.lower()
    return any(p.lower() in lower for p in BANNED_STYLE_PHRASES)


def contains_cliche_phrase(text: str) -> bool:
    lower = text.lower()
    return any(p.lower() in lower for p in BANNED_CLICHE_PHRASES)


def contains_smoking_leak(text: str) -> bool:
    lower = text.lower()
    return any(term in lower for term in SMOKING_TERMS)


def get_latest_patient_message(messages: List[Dict[str, str]]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            return m["content"]
    return ""


def detect_surface_emotion(patient_text: str, fallback: str = "") -> str:
    t = (patient_text or "").lower()

    if any(x in t for x in ["stress", "pressure", "pressured", "nervous", "anxious", "anxiety"]):
        return "stressed"
    if any(x in t for x in ["frustrat", "annoy", "irritat"]):
        return "frustrated"
    if any(x in t for x in ["discourag", "hopeless", "what's the point"]):
        return "discouraged"
    if any(x in t for x in ["stuck", "same place", "going in circles"]):
        return "stuck"
    if any(x in t for x in ["tired", "exhaust", "drain", "worn out", "wearing me out"]):
        return "tired"
    if any(x in t for x in ["shame", "ashamed", "guilty", "failure", "failing"]):
        return "ashamed"

    # plain factual answers should not trigger heavy empathy
    if re.search(r"\b\d+\s*(year|years|times|cigarette|cigarettes|pack)\b", t):
        return "neutral"
    if len(t.split()) <= 5 and not any(x in t for x in ["hard", "stress", "pressure", "anxiety", "nervous"]):
        return "neutral"

    return fallback or "hard"


def render_reflection(emotion_to_reflect: str, reflection_style: str, patient_text: str, key: str, recent_text: str) -> str:
    emotion = detect_surface_emotion(patient_text, emotion_to_reflect)
    t = (patient_text or "").lower()

    if reflection_style == "neutral_ack" or emotion == "neutral":
        return pick_non_repetitive(
            ["Okay.", "I see.", "Got it.", "Alright."],
            key + "_neutral",
            recent_text,
        )

    if "stress" in t or "pressure" in t or emotion == "stressed":
        if reflection_style == "deeper_reflection":
            return pick_non_repetitive(
                [
                    "That sounds like a lot to be carrying.",
                    "That sounds really stressful.",
                    "That sounds like a lot of pressure.",
                ],
                key + "_stress_deep",
                recent_text,
            )
        return pick_non_repetitive(
            [
                "That sounds really stressful.",
                "That sounds like a lot of pressure.",
                "That sounds hard under that kind of stress.",
            ],
            key + "_stress",
            recent_text,
        )

    if emotion == "frustrated":
        return pick_non_repetitive(
            [
                "That sounds really frustrating.",
                "That sounds frustrating.",
                "That sounds hard and frustrating.",
            ],
            key + "_frustrated",
            recent_text,
        )

    if emotion == "discouraged":
        return pick_non_repetitive(
            [
                "That sounds really discouraging.",
                "That sounds discouraging.",
                "That sounds hard, especially if it keeps going this way.",
            ],
            key + "_discouraged",
            recent_text,
        )

    if emotion == "tired":
        return pick_non_repetitive(
            [
                "That sounds exhausting.",
                "That sounds really tiring.",
                "That sounds like it has been wearing on you.",
            ],
            key + "_tired",
            recent_text,
        )

    if emotion == "stuck":
        return pick_non_repetitive(
            [
                "It sounds like you’ve been feeling really stuck.",
                "That sounds like a really stuck place to be in.",
                "It sounds like you’ve been going in circles with this.",
            ],
            key + "_stuck",
            recent_text,
        )

    if emotion == "ashamed":
        return pick_non_repetitive(
            [
                "That sounds really hard to carry.",
                "That sounds painful.",
                "That sounds like a heavy feeling.",
            ],
            key + "_ashamed",
            recent_text,
        )

    return pick_non_repetitive(
        ["That sounds hard.", "That sounds really hard.", "That sounds tough."],
        key + "_generic",
        recent_text,
    )


def maybe_render_supportive_line(
    micro_step: str,
    latest_patient_text: str,
    emotion_to_reflect: str,
    should_add_supportive_line: bool,
    key: str,
    recent_text: str,
) -> str:
    if not should_add_supportive_line:
        return ""

    text = (latest_patient_text or "").lower()

    if any(x in text for x in ["fail", "failing", "ashamed", "guilty"]):
        return pick_non_repetitive(
            [
                "A lot of people start being hard on themselves when this keeps happening.",
                "It’s easy to start blaming yourself when it keeps going this way.",
                "A lot of people end up carrying a lot of self-blame around this.",
            ],
            key + "_shame",
            recent_text,
        )

    if micro_step == "FOLLOW_UP_SALIENT_FACTOR" and any(x in text for x in ["stress", "pressure", "nervous", "anxious"]):
        return pick_non_repetitive(
            [
                "Those moments can become really strong triggers.",
                "A lot of people find smoking gets tied to those moments.",
                "That kind of moment can end up becoming a powerful pull.",
            ],
            key + "_followup_stress",
            recent_text,
        )

    if micro_step == "QUIT_HISTORY":
        return pick_non_repetitive(
            [
                "Past attempts can show us where things get hardest.",
                "Those past moments can tell us a lot about what gets in the way.",
                "Looking closely at that can help us understand where things start to slip.",
            ],
            key + "_quit",
            recent_text,
        )

    return ""


def get_missing_assessment_domains(clinical_state: Dict[str, Any]) -> List[str]:
    missing = []

    smoking_history = clinical_state.get("smoking_history", {})
    triggers_and_function = clinical_state.get("triggers_and_function", {})
    environment_and_social = clinical_state.get("environment_and_social", {})
    quit_history = clinical_state.get("quit_history", {})
    motivation = clinical_state.get("motivation_and_ambivalence", {})

    smoking_history_ok = any([
        has_any_content(smoking_history.get("years_smoking")),
        has_any_content(smoking_history.get("typical_amount")),
        has_any_content(smoking_history.get("first_cigarette_timing")),
        has_any_content(smoking_history.get("peak_times")),
    ])
    triggers_ok = any([
        has_any_content(triggers_and_function.get("triggers")),
        has_any_content(triggers_and_function.get("function_of_smoking")),
        has_any_content(triggers_and_function.get("high_risk_moments")),
    ])
    environment_ok = any([
        has_any_content(environment_and_social.get("people_around_smoke")),
        has_any_content(environment_and_social.get("environmental_cues")),
        has_any_content(environment_and_social.get("stress_contexts")),
        has_any_content(environment_and_social.get("support_people")),
    ])
    quit_history_ok = (
        quit_history.get("has_tried_before") is not None
        and any([
            has_any_content(quit_history.get("recent_attempt_summary")),
            has_any_content(quit_history.get("longest_quit_duration")),
            has_any_content(quit_history.get("what_helped")),
            has_any_content(quit_history.get("what_did_not_help")),
            has_any_content(quit_history.get("relapse_patterns")),
        ])
    )
    motivation_ok = any([
        has_any_content(motivation.get("reasons_to_quit")),
        has_any_content(motivation.get("reasons_it_is_hard")),
        motivation.get("readiness_0_to_10") is not None,
        motivation.get("confidence_0_to_10") is not None,
    ])

    if not smoking_history_ok:
        missing.append("SMOKING_HISTORY")
    if not triggers_ok:
        missing.append("TRIGGERS_AND_FUNCTION")
    if not environment_ok:
        missing.append("ENVIRONMENT_AND_SOCIAL")
    if not quit_history_ok:
        missing.append("QUIT_HISTORY")
    if not motivation_ok:
        missing.append("MOTIVATION_AND_AMBIVALENCE")

    return missing


def next_missing_domain_in_fixed_order(missing_domains: List[str]) -> Optional[str]:
    for domain in FIXED_ASSESSMENT_ORDER:
        if domain in missing_domains:
            return domain
    return None


def heuristic_followup_decision(latest_patient: str, domain_confirmed: bool, conversation_domain: str) -> Dict[str, Any]:
    text = (latest_patient or "").lower().strip()
    default = {
        "needs_followup": False,
        "followup_target": "",
        "why_followup_matters": "",
        "followup_question": "",
        "followup_emotion": "hard",
        "confidence": "low",
    }

    if not domain_confirmed or conversation_domain != "SMOKING_CESSATION":
        return default

    # factual duration / amount answers should not force follow-up
    if re.search(r"\b\d+\s*(year|years)\b", text) or re.search(r"\b\d+\s*(time|times|pack|packs|cigarette|cigarettes)\b", text):
        if not any(x in text for x in ["stress", "pressure", "boss", "work", "anxiety", "nervous", "because", "when"]):
            return default

    # boss/work criticism
    if "boss" in text and any(x in text for x in ["not working hard", "lazy", "get out", "fire", "fired", "company"]):
        return {
            "needs_followup": True,
            "followup_target": "boss criticism at work",
            "why_followup_matters": "The patient named a very specific work stressor that may be directly driving smoking.",
            "followup_question": "What has been happening with your boss that leaves you feeling that way?",
            "followup_emotion": "stressed",
            "confidence": "high",
        }

    # work pressure
    if any(x in text for x in ["work", "working", "job"]) and any(x in text for x in ["pressure", "stress", "stressed", "nervous", "anxiety", "anxious"]):
        return {
            "needs_followup": True,
            "followup_target": "work pressure",
            "why_followup_matters": "The patient linked smoking to a concrete work-related stress context.",
            "followup_question": "What is usually going on at work right before the urge to smoke hits?",
            "followup_emotion": "stressed",
            "confidence": "high",
        }

    # debt/loan and pressure
    if any(x in text for x in ["loan", "debt", "money", "rent", "bills"]) and any(x in text for x in ["pressure", "stress", "worry", "anxiety", "anxious"]):
        return {
            "needs_followup": True,
            "followup_target": "financial pressure",
            "why_followup_matters": "The patient named financial pressure as part of the stress chain.",
            "followup_question": "How much of that pressure feels tied to money or debt right now?",
            "followup_emotion": "stressed",
            "confidence": "high",
        }

    # stress/anxiety generic
    if any(x in text for x in ["stress", "pressure", "nervous", "anxiety", "anxious"]):
        return {
            "needs_followup": True,
            "followup_target": "stress trigger",
            "why_followup_matters": "The patient identified a potentially key trigger.",
            "followup_question": "What is usually going on when that stress starts building?",
            "followup_emotion": "stressed",
            "confidence": "medium",
        }

    # smoking as relief
    if any(x in text for x in ["relax", "relief", "calm down", "calm me down", "only way"]) and "smok" in text:
        return {
            "needs_followup": True,
            "followup_target": "relief from smoking",
            "why_followup_matters": "The patient is describing the function smoking serves in the moment.",
            "followup_question": "In that moment, what does smoking seem to do for you most—slow things down, give you a break, or something else?",
            "followup_emotion": "hard",
            "confidence": "medium",
        }

    return default


def lacks_empathy(text: str) -> bool:
    lower = text.lower()
    has_emotion_word = any(w in lower for w in EMPATHY_WORDS)
    starts_too_flat = any(lower.startswith(p) for p in EMPATHY_LOW_QUALITY_PHRASES)
    generic_big_step = "big step" in lower

    if count_question_marks(text) >= 1 and not has_emotion_word:
        return True
    if starts_too_flat:
        return True
    if generic_big_step:
        return True
    return False


# =========================
# 5. Gates
# =========================
def enforce_domain_gate(clinical_state: Dict[str, Any], planner_output: Dict[str, Any]) -> Dict[str, Any]:
    planner_output = copy.deepcopy(planner_output)

    if not clinical_state.get("domain_confirmed", False):
        planner_output["current_stage"] = "ENGAGE"
        planner_output["conversation_domain"] = "UNKNOWN"
        planner_output["domain_confirmed"] = False
        planner_output["assessment_micro_step"] = "CLARIFY_DOMAIN"
        planner_output["one_turn_goal"] = "Clarify what change or issue the patient is actually talking about before making domain-specific assumptions."
        planner_output["emotional_priority"] = "high"
        planner_output["emotion_to_reflect"] = "stuck"
        planner_output["reflection_style"] = "gentle_reflection"
        planner_output["should_add_supportive_line"] = False
        planner_output["question_goal"] = "Clarify the conversation topic."
        planner_output["should_ask_question"] = True
        planner_output["question_budget"] = 1
        planner_output["question_style"] = "single_gentle_open_question"
        planner_output["target_domain"] = "conversation topic"
        planner_output["recommended_question"] = "Can you tell me a little more about what changes you’ve been trying to make?"
        planner_output["should_transition_to_plan"] = False
        planner_output["treatment_discussion_allowed"] = False
        planner_output["plan_outline"] = []
        return planner_output

    return planner_output


def enforce_followup_gate(
    clinical_state: Dict[str, Any],
    followup_output: Dict[str, Any],
    planner_output: Dict[str, Any],
) -> Dict[str, Any]:
    planner_output = copy.deepcopy(planner_output)

    if clinical_state.get("conversation_domain") != "SMOKING_CESSATION":
        return planner_output
    if not clinical_state.get("domain_confirmed", False):
        return planner_output
    if not followup_output.get("needs_followup", False):
        return planner_output

    planner_output["current_stage"] = "ASSESS"
    planner_output["conversation_domain"] = "SMOKING_CESSATION"
    planner_output["domain_confirmed"] = True
    planner_output["assessment_micro_step"] = "FOLLOW_UP_SALIENT_FACTOR"
    planner_output["one_turn_goal"] = f"Understand the factor '{followup_output.get('followup_target', '')}' more specifically before moving on."
    planner_output["emotional_priority"] = "high"
    planner_output["emotion_to_reflect"] = followup_output.get("followup_emotion", "hard")
    planner_output["reflection_style"] = "gentle_reflection"
    planner_output["should_add_supportive_line"] = False
    planner_output["question_goal"] = f"Clarify the factor '{followup_output.get('followup_target', '')}'."
    planner_output["should_ask_question"] = True
    planner_output["question_budget"] = 1
    planner_output["question_style"] = "single_specific_question"
    planner_output["target_domain"] = followup_output.get("followup_target", "salient factor")
    planner_output["recommended_question"] = followup_output.get("followup_question", "")
    planner_output["should_transition_to_plan"] = False
    planner_output["treatment_discussion_allowed"] = False
    planner_output["plan_outline"] = []
    return planner_output


def enforce_assessment_gate(clinical_state: Dict[str, Any], planner_output: Dict[str, Any]) -> Dict[str, Any]:
    planner_output = copy.deepcopy(planner_output)

    if clinical_state.get("conversation_domain") != "SMOKING_CESSATION" or not clinical_state.get("domain_confirmed", False):
        clinical_state["info_gaps"] = ["conversation topic not yet confirmed"]
        clinical_state["case_summary"] = (
            "The patient has not yet explicitly confirmed that the topic is smoking. "
            "Do not ask smoking-related questions yet."
        )
        return planner_output

    if planner_output.get("assessment_micro_step") == "FOLLOW_UP_SALIENT_FACTOR":
        return planner_output

    missing_domains = get_missing_assessment_domains(clinical_state)
    clinical_state["info_gaps"] = [DOMAIN_TO_HUMAN_NAME[d] for d in missing_domains]

    next_domain = next_missing_domain_in_fixed_order(missing_domains)

    if next_domain is not None:
        defaults = DOMAIN_DEFAULTS[next_domain]
        planner_output["current_stage"] = "ASSESS"
        planner_output["conversation_domain"] = "SMOKING_CESSATION"
        planner_output["domain_confirmed"] = True
        planner_output["assessment_micro_step"] = next_domain
        planner_output["one_turn_goal"] = defaults["one_turn_goal"]
        planner_output["emotional_priority"] = "medium"
        planner_output["emotion_to_reflect"] = defaults["emotion_to_reflect"]
        planner_output["reflection_style"] = defaults["reflection_style"]
        planner_output["should_add_supportive_line"] = defaults["should_add_supportive_line"]
        planner_output["question_goal"] = defaults["question_goal"]
        planner_output["should_ask_question"] = True
        planner_output["question_budget"] = 1
        planner_output["question_style"] = "single_specific_question"
        planner_output["target_domain"] = DOMAIN_TO_HUMAN_NAME[next_domain]
        planner_output["recommended_question"] = defaults["recommended_question"]
        planner_output["should_transition_to_plan"] = False
        planner_output["treatment_discussion_allowed"] = False
        planner_output["plan_outline"] = []
        return planner_output

    planner_output["assessment_micro_step"] = "SYNTHESIZE_FACTORS"
    planner_output["treatment_discussion_allowed"] = True
    planner_output["should_transition_to_plan"] = True
    return planner_output


# =========================
# 6. Prompts
# =========================
STATE_TRACKER_SYSTEM = f"""
You are a clinical state tracking agent.

Most important rule:
Do NOT assume the patient is talking about smoking unless the patient explicitly mentions smoking, cigarettes, nicotine, vaping, tobacco, or quitting smoking.

Your job:
1. Read the prior structured state.
2. Read the recent conversation.
3. Update the state conservatively using ONLY information explicitly provided or strongly implied by the patient.
4. Do NOT hallucinate.
5. Preserve prior valid facts unless the patient corrects them.
6. Only set conversation_domain = SMOKING_CESSATION if the patient explicitly makes that clear.
7. If the topic is not explicit, keep conversation_domain = UNKNOWN and domain_confirmed = false.
8. Return ONLY valid JSON.

If the topic is not confirmed, do not populate smoking-specific fields unless the patient explicitly mentioned smoking.
Allowed stages: {STAGES}
Allowed domains: {CONVERSATION_DOMAINS}
"""

PLANNER_SYSTEM = f"""
You are the planning agent.

Most important rule:
Do NOT assume the topic is smoking unless the patient explicitly said so.

If the domain is not yet confirmed:
- First clarify what change or issue the patient is talking about.

If smoking is confirmed:
- Do NOT jump straight into cold factual questioning.
- Use control signals, not polished empathy prose.
- Keep empathy light and natural. Do not force it every turn.
- If the patient's latest message is mostly factual, a neutral acknowledgment is often better than a dramatic emotional reflection.

If smoking is confirmed, the larger assessment order is:
1. smoking history
2. triggers and function of smoking
3. environment and social context
4. quit history
5. motivation and ambivalence

But if the patient just mentioned a meaningful, specific factor that may be driving smoking or relapse, it can be appropriate to stay with that factor before moving on.

Output rules:
- question_budget must be 0 or 1
- if should_ask_question is false, recommended_question should be empty
- treatment_discussion_allowed should be false unless assessment is complete
"""

FOLLOWUP_JUDGE_SYSTEM = """
You are a follow-up judge for a clinician-style interview.

Your job:
Decide whether the LATEST patient message introduced a salient factor that deserves immediate follow-up before returning to the general assessment checklist.

Follow up IS usually needed when the patient mentions:
- stress, pressure, anxiety, nervousness
- conflict, loneliness, boredom, shame, anger
- work stress, family stress, relationship issues
- alcohol, social situations, specific people, specific places
- a concrete cue or situation linked to smoking
- something that sounds like a key maintaining factor

Follow up is usually NOT needed when the patient only gives:
- a plain duration like "10 years"
- a plain quantity like "about a pack"
- a generic yes/no answer
- a background fact that does not open a clinically important thread

Good follow-up questions:
- stay with the same factor
- ask what is driving it, what is happening around it, or what makes that moment hard
- remain concrete and one-step-at-a-time

Bad follow-up questions:
- jump to a different checklist domain
- ask multiple things at once
- jump to treatment

Return ONLY JSON.
"""

STRATEGY_SYSTEM = f"""
You are the persuasion-strategy selection agent.

Choose the most suitable counseling strategy for the CURRENT moment.
Use the patient state, current stage, domain status, micro-step, and recent transcript.
Prefer one primary strategy and optionally one secondary strategy.
Also choose 1-3 executable tactics from the predefined tactic list.

Available high-level strategies:
{chr(10).join(f"- {x}" for x in STRATEGIES)}

Executable tactics:
{chr(10).join(f"- {x}" for x in PREDEFINED_STRATEGIES)}

Guidance:
- If the domain is not confirmed, stay generic and exploratory.
- Do not select smoking-specific tactics until smoking is explicitly confirmed.
- If the latest patient message introduced a salient factor, prefer staying with that factor.
- Early assessment should focus on empathy and careful clarification.
"""

STYLE_CRITIC_SYSTEM = """
You are a clinician-style critic and rewriter.

Judge whether the response sounds like something a real clinician would actually say out loud.

Flag problems such as:
- abstract / analytical language
- writerly or therapist-manual phrasing
- repeated reflection wording across turns
- overdoing empathy on factual answers
- missing an obvious needed follow-up
- jumping away from a salient factor too fast
- domain leakage or treatment leakage

A good response should be short, natural, and varied.
Return ONLY JSON.
"""


# =========================
# 7. Agents
# =========================
def state_tracker_agent(clinical_state: Dict[str, Any], messages: List[Dict[str, str]]) -> Dict[str, Any]:
    user_prompt = f"""
Previous structured state:
{pretty(clinical_state)}

Recent transcript:
{transcript_text(messages, max_turns=12)}
"""
    return call_json_agent(
        developer_prompt=STATE_TRACKER_SYSTEM,
        user_prompt=user_prompt,
        schema_name="state_tracker",
        schema=STATE_TRACKER_SCHEMA,
        temperature=0.1,
        max_completion_tokens=1000,
    )


def planner_visible_treatment_table(session: Dict[str, Any]) -> Dict[str, Any]:
    """Only expose the new treatment table schema to planner/UI. Legacy tables are dropped."""
    tm = copy.deepcopy(session.get("treatment_memory", {}) or {})
    if not treatment_memory_is_fresh(tm):
        return {}
    return tm


def planner_agent(clinical_state: Dict[str, Any], messages: List[Dict[str, str]], treatment_table: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    user_prompt = f"""
Clinical state:
{pretty(clinical_state)}

Current treatment table (new schema only; may be empty before formal treatment starts):
{pretty(treatment_table or {})}

Recent transcript:
{transcript_text(messages, max_turns=12)}
"""
    return call_json_agent(
        developer_prompt=PLANNER_SYSTEM,
        user_prompt=user_prompt,
        schema_name="planner_output",
        schema=PLANNER_SCHEMA,
        temperature=0.1,
        max_completion_tokens=900,
    )


def followup_judge_agent(clinical_state: Dict[str, Any], messages: List[Dict[str, str]]) -> Dict[str, Any]:
    latest_patient = get_latest_patient_message(messages)
    heuristic = heuristic_followup_decision(
        latest_patient,
        domain_confirmed=clinical_state.get("domain_confirmed", False),
        conversation_domain=clinical_state.get("conversation_domain", "UNKNOWN"),
    )
    if heuristic.get("confidence") == "high":
        return heuristic

    user_prompt = f"""
Clinical state:
{pretty(clinical_state)}

Recent transcript:
{transcript_text(messages, max_turns=12)}

Latest patient message:
{latest_patient}
"""
    llm = call_json_agent(
        developer_prompt=FOLLOWUP_JUDGE_SYSTEM,
        user_prompt=user_prompt,
        schema_name="followup_output",
        schema=FOLLOWUP_SCHEMA,
        temperature=0.1,
        max_completion_tokens=500,
    )

    if heuristic.get("needs_followup") and llm.get("confidence") != "high":
        return heuristic
    return llm


def strategy_agent(
    clinical_state: Dict[str, Any],
    planner_output: Dict[str, Any],
    messages: List[Dict[str, str]],
    treatment_table: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    user_prompt = f"""
Clinical state:
{pretty(clinical_state)}

Planner output:
{pretty(planner_output)}

Current treatment table (new schema only; may be empty before formal treatment starts):
{pretty(treatment_table or {})}

Recent transcript:
{transcript_text(messages, max_turns=12)}
"""
    return call_json_agent(
        developer_prompt=STRATEGY_SYSTEM,
        user_prompt=user_prompt,
        schema_name="strategy_output",
        schema=STRATEGY_SCHEMA,
        temperature=0.2,
        max_completion_tokens=700,
    )


def style_critic_agent(
    messages: List[Dict[str, str]],
    draft: str,
    planner_output: Dict[str, Any],
    followup_output: Dict[str, Any],
    strategy_output: Dict[str, Any],
) -> Dict[str, Any]:
    user_prompt = f"""
Recent transcript:
{transcript_text(messages, max_turns=12)}

Planner output:
{pretty(planner_output)}

Follow-up output:
{pretty(followup_output)}

Strategy output:
{pretty(strategy_output)}

Draft response:
{draft}
"""
    return call_json_agent(
        developer_prompt=STYLE_CRITIC_SYSTEM,
        user_prompt=user_prompt,
        schema_name="style_critic_output",
        schema=STYLE_CRITIC_SCHEMA,
        temperature=0.1,
        max_completion_tokens=600,
    )


# =========================
# 8. Response rendering
# =========================
def drafter_agent(
    clinical_state: Dict[str, Any],
    planner_output: Dict[str, Any],
    followup_output: Dict[str, Any],
    strategy_output: Dict[str, Any],
    messages: List[Dict[str, str]],
    turn_id: int,
) -> str:
    latest_patient = get_latest_patient_message(messages)
    micro_step = planner_output.get("assessment_micro_step", "CLARIFY_DOMAIN")
    recent_text = recent_assistant_text(messages, n=3)

    render_key = f"{turn_id}_{micro_step}_{latest_patient[:120]}"

    reflection = render_reflection(
        planner_output.get("emotion_to_reflect", ""),
        planner_output.get("reflection_style", "neutral_ack"),
        latest_patient,
        render_key,
        recent_text,
    )

    supportive = maybe_render_supportive_line(
        micro_step=micro_step,
        latest_patient_text=latest_patient,
        emotion_to_reflect=planner_output.get("emotion_to_reflect", ""),
        should_add_supportive_line=planner_output.get("should_add_supportive_line", False),
        key=render_key,
        recent_text=recent_text,
    )

    question = planner_output.get("recommended_question", "").strip()

    parts: List[str] = []
    if reflection:
        parts.append(reflection)
    if supportive:
        parts.append(supportive)
    if question:
        parts.append(question)

    draft = " ".join(p.strip() for p in parts if p and p.strip())
    if not draft:
        draft = "Can you tell me a little more?"

    return draft


# =========================
# 9. Rewrite helpers
# =========================
def rewrite_draft_for_natural_flow(
    draft: str,
    latest_patient_text: str,
    one_turn_goal: str,
    domain_confirmed: bool,
) -> str:
    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response so it sounds like natural spoken English from a real doctor or therapist. "
                    "Keep the same emotional intent and the same single question. "
                    "Keep it concise. "
                    "Avoid writerly phrasing and repeated stock empathy. "
                    "If the latest patient message is mostly factual, keep the acknowledgment lighter. "
                    "Do not add a second question."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Domain confirmed as smoking: {domain_confirmed}\n\n"
                    f"Patient said:\n{latest_patient_text}\n\n"
                    f"Goal:\n{one_turn_goal}\n\n"
                    f"Draft:\n{draft}"
                ),
            },
        ],
        model=OPENAI_MODEL,
        temperature=0.12,
        max_completion_tokens=140,
    )
    return rewritten.strip() or draft


def rewrite_llmish_clinical_text(text: str, one_turn_goal: str) -> str:
    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response so it sounds like a real doctor or therapist speaking naturally. "
                    "Remove abstract or overly analytical language. "
                    "Keep it warm, simple, and conversational. "
                    "Use short spoken sentences. "
                    "Do not add extra questions. "
                    "Preserve the same one-turn goal."
                ),
            },
            {"role": "user", "content": f"One-turn goal: {one_turn_goal}\n\nResponse:\n{text}"},
        ],
        model=OPENAI_MODEL,
        temperature=0.12,
        max_completion_tokens=160,
    )
    return rewritten.strip() or text


def rewrite_for_more_empathy(text: str, one_turn_goal: str, recent_patient_text: str) -> str:
    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response to make it a little more emotionally attuned, but still natural. "
                    "Use only one brief empathic sentence before the question unless the patient's message clearly carries strong emotion. "
                    "Do not sound dramatic or over-crafted. "
                    "Do not add more than one question. "
                    "Keep the same one-turn goal."
                ),
            },
            {
                "role": "user",
                "content": f"Patient just said:\n{recent_patient_text}\n\nOne-turn goal: {one_turn_goal}\n\nResponse:\n{text}",
            },
        ],
        model=OPENAI_MODEL,
        temperature=0.12,
        max_completion_tokens=160,
    )
    return rewritten.strip() or text


def rewrite_if_cliche(text: str, one_turn_goal: str, latest_patient_text: str) -> str:
    if not contains_cliche_phrase(text):
        return text

    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response so it sounds more like natural spoken English. "
                    "Remove therapist-y or writerly phrases. "
                    "Use short, plain sentences. "
                    "Keep the same emotional tone and the same single question."
                ),
            },
            {
                "role": "user",
                "content": f"Patient said:\n{latest_patient_text}\n\nGoal:\n{one_turn_goal}\n\nResponse:\n{text}",
            },
        ],
        model=OPENAI_MODEL,
        temperature=0.1,
        max_completion_tokens=120,
    )
    return rewritten.strip() or text


def remove_treatment_leak_if_needed(text: str, treatment_allowed: bool, one_turn_goal: str) -> str:
    if treatment_allowed or not contains_treatment_leak(text):
        return text
    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response so it does NOT mention treatment options, medications, nicotine replacement, "
                    "patch, gum, lozenge, prescription options, or quitline. "
                    "Keep the same supportive tone and the same one-turn goal. Stay in assessment mode only."
                ),
            },
            {"role": "user", "content": f"One-turn goal: {one_turn_goal}\n\nResponse:\n{text}"},
        ],
        model=OPENAI_MODEL,
        temperature=0.1,
        max_completion_tokens=140,
    )
    return rewritten.strip() or text


def remove_smoking_leak_if_needed(text: str, domain_confirmed: bool, one_turn_goal: str) -> str:
    if domain_confirmed or not contains_smoking_leak(text):
        return text
    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response so it does NOT mention smoking, cigarettes, nicotine, tobacco, vaping, cravings, "
                    "or quitting smoking. The patient has not explicitly said the issue is smoking yet. "
                    "Keep the same warm tone and the same one-turn goal, but ask only a generic clarifying question."
                ),
            },
            {"role": "user", "content": f"One-turn goal: {one_turn_goal}\n\nResponse:\n{text}"},
        ],
        model=OPENAI_MODEL,
        temperature=0.1,
        max_completion_tokens=140,
    )
    return rewritten.strip() or text


def enforce_single_question_turn(text: str) -> str:
    if count_question_marks(text) <= 1:
        return text
    rewritten = call_text_agent(
        messages=[
            {
                "role": "developer",
                "content": (
                    "Rewrite this clinician response so it asks at most one question, "
                    "keeps the same intent, and sounds natural and spoken."
                ),
            },
            {"role": "user", "content": text},
        ],
        model=OPENAI_MODEL,
        temperature=0.12,
        max_completion_tokens=120,
    )
    return rewritten.strip() or text


# =========================
# 9b. Treatment memory (patch only)
# =========================
TREATMENT_FEEDBACK_POSITIVE = {"yes", "yeah", "yep", "ok", "okay", "sure", "maybe", "i could try", "i can try", "worth trying"}
TREATMENT_REJECTION_PATTERNS = [
    "doesn't work", "does not work", "won't work", "will not work", "not work",
    "can't help", "cannot help", "doesn't help", "does not help", "i don't think",
    "write", "sentences", "saying something", "say something", "write something",
]


def _contains_any(text: str, patterns: List[str]) -> bool:
    low = (text or "").lower()
    return any(p in low for p in patterns)


def classify_treatment_feedback(text: str) -> str:
    low = (text or "").strip().lower()
    if any(x in low for x in ["how", "how should", "how do", "what should i do", "more details", "details", "examples", "具体", "怎么做"]):
        return "detail_request"
    if any(low == x or x in low for x in ["ok", "okay", "yes", "sure", "maybe", "i could try", "worth trying", "sounds possible", "can try"]):
        return "accept"
    generic_rejects = [
        "doesn't work", "does not work", "won't work", "will not work", "i don't believe", "cannot help", "can't help",
        "i don't think so", "not realistic", "doesn't help", "does not help", "pointless", "fake", "i still want to smoke",
        "i tried this before", "i tried lots of time", "i tried before", "i tried these", "i tried similar ways",
        "i don't think it could work", "it doesn't work", "it could not work"
    ]
    if _contains_any(low, generic_rejects):
        return "reject"
    if any(word in low for word in ["write", "sentence", "say", "words", "note", "notes", "down"]) and any(neg in low for neg in ["don't think", "doesn't", "does not", "can't", "cannot", "won't", "not help", "not work"]):
        return "reject"
    if any(word in low for word in ["walk", "outside", "water", "breathe", "breath", "timer", "delay", "pause"]) and any(neg in low for neg in ["don't think", "doesn't", "does not", "can't", "cannot", "won't", "not help", "not work"]):
        return "reject"
    return "neutral"


def treatment_factor_mentions(state: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    out = {}
    tf = state.get("triggers_and_function", {})
    env = state.get("environment_and_social", {})
    all_text = " ".join(
        tf.get("triggers", [])
        + tf.get("function_of_smoking", [])
        + tf.get("high_risk_moments", [])
        + env.get("stress_contexts", [])
        + env.get("people_around_smoke", [])
        + env.get("environmental_cues", [])
    )
    low = all_text.lower() + " " + state.get("case_summary", "").lower()
    mapping = {
        "work": ["work", "job", "boss", "office", "company"],
        "family": ["family", "wife", "husband", "partner", "relationship", "argu", "misunderstood"],
        "money": ["money", "loan", "debt", "bill", "rent", "afford"],
        "social": ["friend", "party", "social", "fit in", "say no", "people around smoke"],
    }
    for factor, keys in mapping.items():
        if any(k in low for k in keys):
            out[factor] = {"factor": factor}
    if not out:
        out["general"] = {"factor": "general"}
    return out


def _variant(vid: str, instruction: str, why_help: str, mode: str) -> Dict[str, Any]:
    return {
        "id": vid,
        "instruction": instruction,
        "why_help": why_help,
        "mode": mode,
        "rejected": False,
    }


def _step(title: str, purpose: str, variants: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "title": title,
        "purpose": purpose,
        "variants": variants,
        "current_variant": 0,
        "accepted": False,
        "failed": False,
        "variant_attempts": 0,
        "blocked_modes": [],
    }


def build_plan_variants_for_factor(factor: str) -> List[Dict[str, Any]]:
    if factor == "work":
        return [
            {
                "id": "work_cbt",
                "factor": "work",
                "strategy": "CBT",
                "why_fit": "Work pressure and job-loss fear seem tightly linked to cigarettes feeling like fast relief.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Create a tiny pause before the cigarette", "Break the automatic work-pressure -> cigarette chain.", [
                        _variant("write_words", "Before one work cigarette, write just 3 words in your phone: 'boss / fear / smoke'.", "This makes the trigger visible before the cigarette takes full control.", "write"),
                        _variant("say_words", "If writing feels pointless, silently say 3 words in your head while walking: 'boss / fear / smoke'.", "This keeps the same CBT move but removes writing.", "say"),
                        _variant("walk_pause", "If words do not help, step outside and walk for 60 seconds before deciding about the cigarette.", "This creates a physical pause in the same moment instead of a writing task.", "move"),
                    ]),
                    _step("Use a fast non-smoking reset", "Give the body another way to come down in the exact moment.", [
                        _variant("cold_water", "Drink cold water first before the first work cigarette.", "Cold sensation can interrupt the stress-smoke link quickly.", "sensory"),
                        _variant("shoulders_breath", "Unclench your shoulders and exhale slowly three times before deciding.", "This gives the body a different route to relief.", "body"),
                        _variant("walk_lap", "Walk one short lap or to the bathroom before smoking.", "Movement can discharge some of the threat energy without nicotine.", "move"),
                    ]),
                    _step("Loosen the job-catastrophe thought", "Reduce the 'pressure means immediate disaster' link.", [
                        _variant("sentence", "Use one line once a day at work: 'This is pressure, not proof I am losing everything right now.'", "A short line can create space between pressure and catastrophe.", "say"),
                        _variant("question", "Ask yourself once: 'What is happening right now, and what am I predicting?'", "Question form can work better if statements feel fake.", "question"),
                        _variant("body_only", "If words feel fake, just notice: 'job fear is here' and put one hand on the desk for 5 seconds.", "This keeps the same CBT goal but uses a body anchor instead of a sentence.", "body"),
                    ]),
                ],
            },
            {
                "id": "work_mindfulness",
                "factor": "work",
                "strategy": "Mindfulness-Based Intervention",
                "why_fit": "At work the urge may be more body-level alarm than belief; a body-first approach can help if cognitive lines feel fake.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Name one body signal", "Shift from automatic smoking to observing the urge as a body event.", [
                        _variant("body_spot", "For one work urge, name one body spot only: chest, throat, jaw, shoulders, or stomach.", "This changes the moment from 'must smoke' to 'something is happening in my body'.", "body"),
                        _variant("walk_scan", "If standing still is hard, notice one body spot while walking 10 steps.", "Lets you do mindfulness without sitting or writing.", "move"),
                        _variant("touch_anchor", "Touch your desk or pocket and say to yourself just one label like 'jaw tight'.", "A tiny sensory anchor can be easier than reflection.", "sensory"),
                    ]),
                    _step("Ride the urge for one minute", "Show the body that urge can rise and fall without immediate smoking.", [
                        _variant("timer", "Set a 60-second timer and do nothing except feel the urge rise and fall once.", "Urges often peak and shift; seeing that weakens the 'now or never' feeling.", "timer"),
                        _variant("sip_water", "Take 5 slow sips of water before deciding about the cigarette.", "This fills the same minute with a grounding act.", "sensory"),
                        _variant("window", "Look out a window for one minute before deciding.", "Simple visual grounding can lower urge intensity without words.", "visual"),
                    ]),
                    _step("Build a tiny delay", "Create choice instead of full automatic reaction.", [
                        _variant("delay_two", "After the 60-second pause, delay smoking by just 2 more minutes once a day.", "A tiny delay trains choice, not perfection.", "delay"),
                        _variant("first_half", "Smoke after the pause if needed, but delay the first 3 puffs for one minute.", "This is harm reduction when no-cigarette feels impossible.", "harm_reduction"),
                        _variant("skip_one", "Try making just one work urge this week a no-cigarette minute instead of an immediate cigarette.", "This keeps the goal very small and realistic.", "delay"),
                    ]),
                ],
            },
            {
                "id": "work_ba",
                "factor": "work",
                "strategy": "Behavioral Activation + Coping Skills",
                "why_fit": "If smoking is the only break the day offers, another kind of break has to be built on purpose.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Build a non-smoking break", "Replace the function of the cigarette, not just the object.", [
                        _variant("outside_no_smoke", "Take one outside break without smoking for 90 seconds this week.", "This keeps the 'breather' while removing the cigarette.", "move"),
                        _variant("bathroom_reset", "Go wash your hands or face instead of taking one cigarette break.", "A concrete sensory break can copy part of the relief function.", "sensory"),
                        _variant("stairs", "Walk one flight of stairs before one cigarette this week.", "Movement can become the break instead of nicotine.", "move"),
                    ]),
                    _step("Add one relief action after work", "Reduce the sense that smoking is the only relief route in the day.", [
                        _variant("music", "Play one song after work before the first evening cigarette.", "Starts building a second relief pathway.", "activity"),
                        _variant("tea", "Make tea or a simple snack before smoking in the evening.", "Pairs relief with care instead of nicotine.", "activity"),
                        _variant("walk_home", "Take a 5-minute walk before the first home cigarette.", "Links decompression to movement rather than smoking.", "move"),
                    ]),
                    _step("Protect one high-risk work window", "Choose a predictable point in the day to practice the new link.", [
                        _variant("morning", "Pick the first work urge of the day and use the non-smoking break there.", "One fixed window is easier than trying all day.", "schedule"),
                        _variant("after_boss", "Pick the urge after boss pressure as the one you always delay slightly.", "Targets the strongest loop directly.", "schedule"),
                        _variant("break_time", "Use the break-time cigarette as the one to replace once this week.", "Targets the most routinized version of the habit.", "schedule"),
                    ]),
                ],
            },
        ]
    if factor == "family":
        return [
            {
                "id": "family_support",
                "factor": "family",
                "strategy": "Family/Social Support + Coping Skills",
                "why_fit": "Smoking seems tied to feeling alone, misunderstood, and needing space quickly.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Name the family trigger", "Separate the emotional hit from the cigarette.", [
                        _variant("one_word", "When a family urge hits, use one short label only: 'argument', 'misunderstood', or 'alone'.", "This helps the pain become nameable instead of automatic smoking fuel.", "label"),
                        _variant("mind_label", "If writing feels pointless, say the label quietly in your head while stepping away.", "Same goal, no writing.", "say"),
                        _variant("hand_pause", "Put your hand on a doorway or wall for 5 seconds and name the feeling with one word.", "A body anchor can replace writing.", "body"),
                    ]),
                    _step("Create non-smoking space", "Keep the need for space, but unlink it from the cigarette.", [
                        _variant("ten_minutes", "Use one line in real life: 'I need ten minutes and I will come back.'", "This gives space without handing the whole job to smoking.", "social"),
                        _variant("bathroom_water", "Go to the bathroom and splash water for one minute before smoking.", "Builds space physically instead of with nicotine.", "sensory"),
                        _variant("outside_two", "Step outside with no cigarette for 2 minutes when the argument spikes.", "Keeps the distance function while changing the method.", "move"),
                    ]),
                    _step("Build one comfort replacement", "Give the system another place to go besides smoking.", [
                        _variant("music", "Put on one calming song after the family trigger before smoking.", "Starts pairing comfort with something other than nicotine.", "activity"),
                        _variant("tea", "Make tea or cold water your first 'space' move instead of a cigarette once this week.", "Simple care can start sharing the comfort job.", "activity"),
                        _variant("text_friend", "Text one safe person or type one note to yourself saying 'I need space' before smoking.", "Keeps the focus on support, not nicotine.", "support"),
                    ]),
                ],
            },
            {
                "id": "family_selfcompassion",
                "factor": "family",
                "strategy": "Self-Compassion + Emotion Regulation",
                "why_fit": "When smoking becomes company or comfort, shame and loneliness may be part of the loop.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Soften the self-attack", "Reduce the inner harshness that fuels the urge.", [
                        _variant("kind_line", "Try one softer line: 'This is a painful moment, and I need care, not punishment.'", "Self-kindness can reduce the need to escape immediately.", "say"),
                        _variant("hand_chest", "Put a hand on your chest for 5 seconds instead of saying anything.", "Body compassion can work better than words.", "body"),
                        _variant("exhale", "Do one long exhale while saying only 'painful moment'.", "Minimal language, still regulating.", "body"),
                    ]),
                    _step("Make one safe space move", "Give yourself brief emotional room without nicotine.", [
                        _variant("room_change", "Change rooms for 2 minutes before smoking.", "Distance can lower emotional flooding.", "move"),
                        _variant("water", "Wash your face or hands before deciding about the cigarette.", "Sensory reset can stand in for the cigarette for a moment.", "sensory"),
                        _variant("chair_pause", "Sit down for one minute with both feet on the floor before smoking.", "Creates containment without writing.", "body"),
                    ]),
                    _step("Reconnect after the wave", "Prevent the cigarette from being the only repair move.", [
                        _variant("text_line", "Send one short line later such as 'I needed space; I'm back now.'", "Shows the mind that repair can happen without smoking carrying the whole moment.", "social"),
                        _variant("journal_one", "If you prefer privacy, type one sentence later about what hurt most.", "Moves reflection out of the hot moment.", "write"),
                        _variant("walk_return", "Take a short walk and come back when the first wave drops.", "Uses movement as the bridge back.", "move"),
                    ]),
                ],
            },
            {
                "id": "family_mi_values",
                "factor": "family",
                "strategy": "Motivational Interviewing + Values",
                "why_fit": "If family pain keeps pulling you back to smoking, values may help create a different direction than just relief.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Pick the relationship value", "Reconnect to what matters under the conflict.", [
                        _variant("one_value", "Pick one word for what you want this relationship space to stand for: calm, honesty, respect, or stability.", "A value can guide the moment better than the urge alone.", "value"),
                        _variant("silent_value", "If saying it feels strange, just think the value word once when the urge hits.", "Keeps the move internal and light.", "value"),
                        _variant("pocket_note", "Keep that one value word in your pocket notes and glance at it before smoking.", "External cue without long writing.", "value"),
                    ]),
                    _step("Make one values-based move", "Let one tiny action match the value before the cigarette.", [
                        _variant("step_back", "If the value is calm, take 2 minutes of distance before reacting.", "Small action aligned with the chosen value.", "move"),
                        _variant("low_voice", "If the value is respect, lower your voice and say one short sentence instead of smoking immediately.", "Behavior change can express the value in real time.", "social"),
                        _variant("delay", "Delay one family cigarette by 2 minutes while holding the value word in mind.", "Links the urge to a chosen direction, not only habit.", "delay"),
                    ]),
                    _step("Review what changed", "Strengthen any small sign that another path is possible.", [
                        _variant("one_change", "Notice one thing that was even 5% different when you used the value first.", "MI grows change by noticing what already moved.", "reflect"),
                        _variant("say_to_self", "Say once: 'That was a different move than smoking first.'", "Strengthens agency without long analysis.", "say"),
                        _variant("tiny_note", "If you want, save one word like 'calmer' or 'less sharp' afterward.", "Captures success in minimal form.", "write"),
                    ]),
                ],
            },
        ]
    if factor == "money":
        return [
            {
                "id": "money_sfbt",
                "factor": "money",
                "strategy": "Solution-Focused + Harm Reduction",
                "why_fit": "Money pressure may need practical containment, not just insight.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Name the money-panic moment", "Make the money urge specific instead of one big blur.", [
                        _variant("one_label", "When the money urge hits, name it with one phrase only: 'loan panic' or 'money strain'.", "Specific labels reduce diffuse panic.", "label"),
                        _variant("body_label", "If words feel pointless, notice one body sign and call it 'money stress'.", "Body label is simpler than journaling.", "body"),
                        _variant("look_number", "Look at the bill or amount once before smoking, then step back.", "Makes the stress concrete instead of endless.", "visual"),
                    ]),
                    _step("Do one money-facing move", "Replace helpless blur with one small contact with reality.", [
                        _variant("write_amount", "Write only the amount owed or the next payment date before the first money-triggered cigarette.", "One concrete number can reduce vague panic.", "write"),
                        _variant("open_app", "Open the banking or notes app for 30 seconds before smoking.", "Facing the number directly can weaken avoidance.", "visual"),
                        _variant("say_date", "If writing feels pointless, just say the next payment date to yourself once.", "Keeps the move concrete without journaling.", "say"),
                    ]),
                    _step("Pair pressure with grounding, not nicotine first", "Give the body another immediate answer to money alarm.", [
                        _variant("water", "Take 5 slow sips of water before the cigarette.", "A small body reset can lower urgency enough to choose.", "sensory"),
                        _variant("feet", "Press both feet into the floor for 10 seconds before smoking.", "Grounding helps when the problem itself cannot be solved instantly.", "body"),
                        _variant("walk", "Walk to the end of the hall and back before deciding.", "Adds a physical break to the loop.", "move"),
                    ]),
                ],
            },
            {
                "id": "money_mindfulness",
                "factor": "money",
                "strategy": "Mindfulness-Based Intervention",
                "why_fit": "If money strain is ongoing, learning to ride the surge may help more than arguing with it.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Notice where money stress lands", "Observe the strain as body experience.", [
                        _variant("chest", "Notice where money stress lands first: chest, stomach, jaw, or shoulders.", "Body focus can be easier than thoughts when strain is constant.", "body"),
                        _variant("breath", "Take one slower exhale while naming the body spot.", "Links awareness with calming.", "body"),
                        _variant("touch", "Touch your pocket or desk and say 'money stress is here'.", "Tiny sensory cue keeps it simple.", "sensory"),
                    ]),
                    _step("Ride the alarm for one minute", "Show the body that the alarm can rise without immediate smoking.", [
                        _variant("timer", "Set a 60-second timer and just feel the urge once.", "Urges shift more than they seem to.", "timer"),
                        _variant("water", "Sip water for 60 seconds before deciding.", "A grounded minute replaces automatic smoking.", "sensory"),
                        _variant("window", "Stand at a window for one minute before deciding.", "Visual grounding can lower panic.", "visual"),
                    ]),
                    _step("Delay one money cigarette slightly", "Build choice instead of helpless urgency.", [
                        _variant("delay_two", "Delay one money-triggered cigarette by 2 minutes this week.", "Small delay is more realistic than stopping completely.", "delay"),
                        _variant("half_delay", "Delay just the first 3 puffs by one minute.", "Harm reduction version if no-cigarette feels impossible.", "harm_reduction"),
                        _variant("later_one", "Choose only one money urge this week for the delay experiment.", "Keeps the goal tiny.", "delay"),
                    ]),
                ],
            },
            {
                "id": "money_ba",
                "factor": "money",
                "strategy": "Behavioral Activation + Strength-Based Approach",
                "why_fit": "If money strain keeps life narrow, building even one non-smoking action can widen the picture.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Choose one stabilizing action", "Counter helplessness with one controllable move.", [
                        _variant("budget_glance", "Look at one expense line or the next bill for 30 seconds.", "Tiny contact with reality can reduce blur.", "visual"),
                        _variant("task_list", "Write one money task only: 'check bill', 'call lender', or 'note amount'.", "One small task can restore agency.", "write"),
                        _variant("phone_alarm", "Set one reminder for a money task instead of smoking immediately.", "Turns the urge into one practical action cue.", "task"),
                    ]),
                    _step("Use one strength statement", "Remind yourself you have handled strain before.", [
                        _variant("strength_line", "Say once: 'I have handled hard money weeks before.'", "Strength-based language can reduce total collapse thinking.", "say"),
                        _variant("evidence", "Name one past thing you did to get through a hard week.", "Anchors the mind in evidence, not only alarm.", "reflect"),
                        _variant("object", "Hold your wallet or phone and say 'I am still here handling this'.", "Concrete anchor for agency.", "body"),
                    ]),
                    _step("Pair money stress with movement", "Give the body a non-smoking outlet for strain.", [
                        _variant("walk", "Walk for 2 minutes before one money cigarette this week.", "Movement can discharge strain without nicotine.", "move"),
                        _variant("stretch", "Do one stretch sequence before the cigarette.", "Simple body move can interrupt the urge loop.", "body"),
                        _variant("outside", "Step outside with no cigarette for one minute first.", "Keeps the break but changes the method.", "move"),
                    ]),
                ],
            },
        ]
    if factor == "social":
        return [
            {
                "id": "social_peer",
                "factor": "social",
                "strategy": "Peer Support + Boundary Work",
                "why_fit": "Smoking seems tied to fitting in and fear of being left out.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Name the belonging pressure", "Make the social pull visible before smoking.", [
                        _variant("belonging_label", "When friends ask, name it silently: 'belonging pressure'.", "This shows the urge is social, not just nicotine.", "label"),
                        _variant("head_only", "If that feels odd, just think 'left-out fear' once.", "Even a private label can loosen automaticity.", "say"),
                        _variant("body", "Notice one body sign of social pressure, like chest tightness or heat.", "Body awareness can work if words don't.", "body"),
                    ]),
                    _step("Use one tiny refusal-with-connection move", "Prove that belonging and smoking are not identical.", [
                        _variant("not_now", "Say 'Not right now' while staying with the group.", "This preserves connection while changing the smoking part.", "social"),
                        _variant("hold_drink", "Keep a drink or snack in your hand when others smoke.", "Gives the body and social moment something else to do.", "activity"),
                        _variant("come_along", "Say 'I’ll come with you but I’m skipping this one.'", "Keeps belonging without the cigarette.", "social"),
                    ]),
                    _step("Build another belonging cue", "Give your system another way to feel included.", [
                        _variant("question", "Ask one question or join one topic instead of joining the cigarette.", "Shifts belonging from smoking to conversation.", "social"),
                        _variant("stand_near", "Stand with the group without smoking for one social urge this week.", "Shows your body that presence does not require the cigarette.", "move"),
                        _variant("text_support", "Text one safe person before a high-risk social situation.", "Adds a second source of belonging.", "support"),
                    ]),
                ],
            },
            {
                "id": "social_ba",
                "factor": "social",
                "strategy": "Behavioral Activation + Values",
                "why_fit": "If smoking is doing the job of belonging, you need another active way to stay connected.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Choose the social value", "Reconnect to what you want from social moments besides smoking.", [
                        _variant("value_word", "Pick one word for the kind of friend you want to be: present, easy, honest, or connected.", "Values can guide the moment better than urge alone.", "value"),
                        _variant("silent_value", "Think the value word once before a social cigarette.", "Very light MI-style cue.", "value"),
                        _variant("pocket", "Keep that value word in a note on your phone.", "External cue without long journaling.", "value"),
                    ]),
                    _step("Use one connection move", "Replace cigarette-based belonging with behavior-based belonging.", [
                        _variant("topic", "Start or join one topic before lighting up.", "Connection can come through talking, not only smoking.", "social"),
                        _variant("help_move", "Offer one small helping move in the group instead of smoking immediately.", "Purpose can replace ritual.", "activity"),
                        _variant("stay_put", "Stay physically with the group for one minute without smoking.", "Teaches your system that inclusion can remain.", "move"),
                    ]),
                    _step("Keep one social win", "Strengthen any small success.", [
                        _variant("notice", "Notice one moment you stayed connected without smoking.", "Reinforces the new pathway.", "reflect"),
                        _variant("one_word", "Save one word afterward like 'still included'.", "Tiny proof matters.", "write"),
                        _variant("say_self", "Say once: 'I stayed with people without the cigarette.'", "Builds self-efficacy.", "say"),
                    ]),
                ],
            },
            {
                "id": "social_mi",
                "factor": "social",
                "strategy": "Motivational Interviewing + Coping Skills",
                "why_fit": "If social smoking is about fitting in, motivation and coping need to be linked together.",
                "status": "candidate",
                "strategy_attempts": 0,
                "steps": [
                    _step("Name what you want from the social moment", "Clarify the need underneath smoking.", [
                        _variant("need_word", "When the social urge hits, ask: 'Do I want relief, belonging, or less awkwardness?'", "Naming the need opens other ways to meet it.", "question"),
                        _variant("choose_one", "Pick one word only: belonging, calm, or ease.", "Simpler version if a question is too much.", "label"),
                        _variant("body_need", "If words feel fake, notice whether you want to move closer, hide, or calm down.", "Body-based need check.", "body"),
                    ]),
                    _step("Meet the need without the cigarette first", "Try one alternate answer before smoking.", [
                        _variant("closer", "If it is belonging, move physically closer to the group before smoking.", "Tests whether proximity, not nicotine, is part of the relief.", "move"),
                        _variant("breath", "If it is calm, exhale slowly once before deciding.", "Gives calm a non-smoking route.", "body"),
                        _variant("talk", "If it is awkwardness, ask one easy question before deciding.", "Social skill replaces the cigarette's job.", "social"),
                    ]),
                    _step("Keep the smallest successful social substitute", "Build a repeatable replacement.", [
                        _variant("same_move", "Repeat the one substitute that felt least impossible in one more social moment.", "Repetition builds the new link.", "repeat"),
                        _variant("note", "Save one short note of what helped once.", "Captures success lightly.", "write"),
                        _variant("tell_self", "Tell yourself once: 'I can keep some connection without smoking.'", "Builds motivation from evidence.", "say"),
                    ]),
                ],
            },
        ]
    return [
        {
            "id": "general_coping",
            "factor": factor,
            "strategy": "Coping Skills",
            "why_fit": "Smoking seems linked to brief relief when stress rises.",
            "status": "candidate",
            "strategy_attempts": 0,
            "steps": [
                _step("Name the urge", "Make the urge specific.", [_variant("label", "Say 'urge is here' once.", "Naming the urge can reduce fusion with it.", "say")]),
                _step("Pause", "Insert one small break.", [_variant("walk", "Walk for 30 seconds before smoking.", "A brief pause can weaken automaticity.", "move")]),
                _step("Replace", "Use one alternate relief move.", [_variant("water", "Drink water or take a brief walk.", "Alternative relief route.", "sensory")]),
            ],
        }
    ]


def treatment_memory_is_fresh(tm: Dict[str, Any]) -> bool:
    if not isinstance(tm, dict):
        return False
    if tm.get("schema_version") != TREATMENT_SCHEMA_VERSION:
        return False
    if not tm.get("enabled"):
        return False
    factors = tm.get("factors", {})
    if not isinstance(factors, dict) or not factors:
        return False
    for fs in factors.values():
        plans = fs.get("plans", []) if isinstance(fs, dict) else []
        if not plans:
            return False
        first_plan = plans[0]
        steps = first_plan.get("steps", []) if isinstance(first_plan, dict) else []
        if not steps or "variants" not in steps[0]:
            return False
    return True


def rebuild_treatment_memory_from_intake(session: Dict[str, Any]) -> None:
    tm = {
        "enabled": True,
        "schema_version": TREATMENT_SCHEMA_VERSION,
        "source": "intake_only",
        "summary_delivered": False,
        "factor_order": [],
        "active_factor": "",
        "required_accepted": 2,
        "accepted_plan_ids": [],
        "rejected_plan_ids": [],
        "factors": {},
        "session_close_allowed": False,
        "generated_from_case_summary": session.get("clinical_state", {}).get("case_summary", ""),
    }
    factors = treatment_factor_mentions(session.get("clinical_state", {}))
    factor_order = [f for f in ["work", "family", "money", "social", "general"] if f in factors]
    if not factor_order:
        factor_order = ["general"]
    factor_state = {}
    for f in factor_order:
        factor_state[f] = {
            "plans": build_plan_variants_for_factor(f),
            "active_plan_idx": 0,
            "accepted": False,
            "exhausted": False,
        }
    tm["factor_order"] = factor_order
    tm["active_factor"] = factor_order[0]
    tm["factors"] = factor_state
    session["treatment_memory"] = tm


def initialize_treatment_memory(session: Dict[str, Any], force_reset: bool = False) -> None:
    tm = session.get("treatment_memory", {})
    if force_reset or not treatment_memory_is_fresh(tm):
        rebuild_treatment_memory_from_intake(session)


def current_treatment_plan(session: Dict[str, Any]) -> Dict[str, Any]:
    tm = session["treatment_memory"]
    factor = tm.get("active_factor")
    if not factor:
        return {}
    fs = tm["factors"].get(factor, {})
    plans = fs.get("plans", [])
    idx = fs.get("active_plan_idx", 0)
    if 0 <= idx < len(plans):
        return plans[idx]
    return {}


def current_treatment_step(plan: Dict[str, Any]) -> Dict[str, Any]:
    steps = plan.get("steps", [])
    idx = plan.get("current_step", 0)
    if 0 <= idx < len(steps):
        return steps[idx]
    return {}


def current_variant(step: Dict[str, Any]) -> Dict[str, Any]:
    variants = step.get("variants", [])
    idx = step.get("current_variant", 0)
    if 0 <= idx < len(variants):
        return variants[idx]
    return {}


def next_unrejected_variant(step: Dict[str, Any]) -> bool:
    variants = step.get("variants", [])
    start = step.get("current_variant", 0) + 1
    for i in range(start, len(variants)):
        if not variants[i].get("rejected"):
            step["current_variant"] = i
            return True
    return False


def reset_variants(step: Dict[str, Any]) -> None:
    for v in step.get("variants", []):
        v["rejected"] = False
    step["current_variant"] = 0
    step["variant_attempts"] = 0
    step["blocked_modes"] = []


def mark_current_variant_rejected(step: Dict[str, Any]) -> None:
    v = current_variant(step)
    if v:
        v["rejected"] = True
        mode = v.get("mode")
        if mode and mode not in step.get("blocked_modes", []):
            step.setdefault("blocked_modes", []).append(mode)
        step["variant_attempts"] = step.get("variant_attempts", 0) + 1


def switch_to_next_plan_same_factor(session: Dict[str, Any]) -> bool:
    tm = session["treatment_memory"]
    factor = tm.get("active_factor")
    fs = tm["factors"].get(factor, {})
    plans = fs.get("plans", [])
    idx = fs.get("active_plan_idx", 0)
    if idx < len(plans):
        plans[idx]["status"] = "rejected"
        if plans[idx]["id"] not in tm["rejected_plan_ids"]:
            tm["rejected_plan_ids"].append(plans[idx]["id"])
    for j in range(idx + 1, len(plans)):
        if plans[j].get("status") == "candidate":
            fs["active_plan_idx"] = j
            return True
    fs["exhausted"] = True
    return False


def factor_solved(fs: Dict[str, Any]) -> bool:
    return any(p.get("status") == "accepted" for p in fs.get("plans", []))


def switch_to_next_factor(session: Dict[str, Any]) -> bool:
    tm = session["treatment_memory"]
    current = tm.get("active_factor")
    order = tm.get("factor_order", [])
    if current not in order:
        return False
    i = order.index(current)
    for f in order[i+1:]:
        fs = tm["factors"].get(f, {})
        if fs and (not fs.get("exhausted")):
            tm["active_factor"] = f
            fs.setdefault("active_plan_idx", 0)
            return True
    return False


def treatment_summary_text(session: Dict[str, Any]) -> str:
    st = session["clinical_state"]
    parts = []
    if any("work" in x.lower() or "job" in x.lower() or "boss" in x.lower() for x in st.get("triggers_and_function", {}).get("triggers", []) + st.get("environment_and_social", {}).get("stress_contexts", [])):
        parts.append("work pressure seems tied to cigarettes feeling like quick relief")
    if any("family" in x.lower() or "wife" in x.lower() or "relationship" in x.lower() for x in st.get("triggers_and_function", {}).get("triggers", []) + st.get("environment_and_social", {}).get("stress_contexts", [])):
        parts.append("family pain seems tied to cigarettes giving space or relief")
    if any("money" in x.lower() or "loan" in x.lower() or "debt" in x.lower() for x in st.get("triggers_and_function", {}).get("triggers", []) + st.get("environment_and_social", {}).get("stress_contexts", [])):
        parts.append("money strain seems tied to cigarettes helping you think less about it")
    if any("social" in x.lower() or "friend" in x.lower() or "party" in x.lower() or "fit in" in x.lower() for x in st.get("environment_and_social", {}).get("people_around_smoke", []) + st.get("environment_and_social", {}).get("environmental_cues", [])):
        parts.append("social pressure seems tied to cigarettes helping you fit in or not feel left out")
    if not parts:
        parts.append("smoking seems tightly linked to brief relief when stress rises")
    return "What I’m hearing is that " + " | ".join(parts) + "."


def concrete_variant_response(step: Dict[str, Any], variant: Dict[str, Any]) -> str:
    mode = (variant.get("mode") or "").lower()
    if mode == "write":
        intro = "This version uses writing, but only in the lightest possible way."
    elif mode in {"say", "question", "label", "value"}:
        intro = "This time, no writing. Just do it quietly in your head."
    elif mode in {"move", "body", "sensory", "visual", "timer", "delay", "activity", "social", "support"}:
        intro = "This time, no writing and no long sentence. Use your body or the situation itself."
    else:
        intro = "Let me keep this concrete."
    return (
        f"{intro} {step.get('title')}: in daily life, try this version: {variant.get('instruction')} "
        f"Why this version may help: {variant.get('why_help')}"
    )


def treatment_prompt_for_plan(plan: Dict[str, Any]) -> str:
    return (
        f"The next direction I would try is {plan.get('strategy')} for the {plan.get('factor')} smoking link. "
        f"I’m choosing it because {plan.get('why_fit')} This is a different strategy, not the same idea repeated in new words. "
        f"Does that direction seem worth trying?"
    )




def normalize_legacy_treatment_memory(session: Dict[str, Any]) -> None:
    # Legacy treatment tables are intentionally discarded once treatment starts.
    # We only keep intake / factor state and regenerate a fresh treatment JSON.
    rebuild_treatment_memory_from_intake(session)


def strip_treatment_tables_from_session(session: Dict[str, Any]) -> None:
    session["treatment_memory"] = {
        "enabled": False,
        "schema_version": TREATMENT_SCHEMA_VERSION,
        "source": "cleared_after_history_restore",
        "summary_delivered": False,
        "factor_order": [],
        "active_factor": "",
        "required_accepted": 2,
        "accepted_plan_ids": [],
        "rejected_plan_ids": [],
        "factors": {},
        "session_close_allowed": False,
        "generated_from_case_summary": session.get("clinical_state", {}).get("case_summary", ""),
    }
    meta = session.setdefault("session_meta", {})
    meta["history_sanitized"] = True
    meta["treatment_initialized_once"] = False
    meta["treatment_restore_policy"] = "drop_and_rebuild_from_intake"


def sanitize_restored_session(session: Dict[str, Any]) -> None:
    meta = session.setdefault("session_meta", {})
    restore_policy = meta.get("treatment_restore_policy", "drop_and_rebuild_from_intake")
    if restore_policy != "drop_and_rebuild_from_intake":
        return

    tm = session.get("treatment_memory", {})
    looks_like_restored_legacy = False
    if not meta.get("history_sanitized", False):
        looks_like_restored_legacy = True
    elif isinstance(tm, dict) and tm:
        if tm.get("enabled") and not treatment_memory_is_fresh(tm):
            looks_like_restored_legacy = True
        if isinstance(tm.get("plans"), list):
            looks_like_restored_legacy = True

    if looks_like_restored_legacy:
        strip_treatment_tables_from_session(session)


def ensure_fresh_treatment_on_entry(session: Dict[str, Any]) -> None:
    meta = session.setdefault("session_meta", {})
    sanitize_restored_session(session)
    tm = session.get("treatment_memory", {})
    need_reset = False
    if not meta.get("treatment_initialized_once", False):
        need_reset = True
    elif not treatment_memory_is_fresh(tm):
        need_reset = True
    elif tm.get("source") != "intake_only":
        need_reset = True

    if need_reset:
        initialize_treatment_memory(session, force_reset=True)
        meta["treatment_initialized_once"] = True
        meta["history_sanitized"] = True
        meta["treatment_restore_policy"] = "drop_and_rebuild_from_intake"


def plan_mode_minimal_cleanup(text: str, planner_output: Dict[str, Any]) -> str:
    final_response = (text or "").strip()
    if not final_response:
        final_response = "Can you tell me a little more?"
    final_response = remove_smoking_leak_if_needed(
        final_response,
        domain_confirmed=planner_output.get("domain_confirmed", False),
        one_turn_goal=planner_output.get("one_turn_goal", ""),
    )
    final_response = remove_treatment_leak_if_needed(
        final_response,
        treatment_allowed=planner_output.get("treatment_discussion_allowed", False),
        one_turn_goal=planner_output.get("one_turn_goal", ""),
    )
    final_response = enforce_single_question_turn(final_response)
    return final_response.strip()


def plan_rewrite_preserves_control(draft: str, rewritten: str) -> bool:
    draft_low = (draft or "").lower()
    rewritten_low = (rewritten or "").lower()
    if not rewritten_low:
        return False
    if len(rewritten_low) > max(420, len(draft_low) * 2):
        return False

    control_phrases = [
        "same step but change the method",
        "different strategy for the same factor",
        "move to the next factor",
        "the next step is",
        "does that seem workable",
        "does that feel any more realistic",
        "does that direction seem worth trying",
    ]
    for phrase in control_phrases:
        if phrase in draft_low and phrase not in rewritten_low:
            return False

    quoted = re.findall(r"'([^']{3,120})'", draft)
    for q in quoted[:3]:
        ql = q.lower().strip()
        if ql and ql not in rewritten_low:
            return False

    if draft_low.count("does that") >= 1 and rewritten_low.count("does that") == 0 and rewritten_low.count("would you") > 0:
        return False

    draft_methods = ["write", "say", "walk", "water", "breathe", "timer", "delay", "outside", "sentence"]
    mentioned = [m for m in draft_methods if m in draft_low]
    if mentioned:
        preserved = sum(1 for m in mentioned if m in rewritten_low)
        if preserved == 0:
            return False

    return True


def render_treatment_response(session: Dict[str, Any], patient_input: str) -> str:
    tm = session["treatment_memory"]
    initialize_treatment_memory(session)

    if not tm.get("summary_delivered"):
        tm["summary_delivered"] = True
        factor = tm.get("active_factor")
        fs = tm["factors"].get(factor, {})
        plan = current_treatment_plan(session)
        plan_names = [p["strategy"] for p in fs.get("plans", [])[:3]]
        return (
            f"{treatment_summary_text(session)} I want us to work one factor at a time. "
            f"We will start with {factor}. For this factor I have three directions ready: {', '.join(plan_names)}. "
            f"The first one I would try is {plan.get('strategy')} because {plan.get('why_fit')} Does that direction seem worth trying?"
        )

    plan = current_treatment_plan(session)
    if not plan:
        return "We can stay with one factor at a time and look for the next treatment direction that fits better."
    step = current_treatment_step(plan)
    verdict = classify_treatment_feedback(patient_input)

    # candidate stage: accept/detail_request starts the plan, reject switches strategy within same factor
    if plan.get("status") == "candidate":
        if verdict in {"accept", "detail_request", "neutral"}:
            plan["status"] = "active"
            step = current_treatment_step(plan)
            variant = current_variant(step)
            if verdict == "detail_request":
                return concrete_variant_response(step, variant)
            return f"Good. We will keep this practical. {concrete_variant_response(step, variant)} Does that seem workable?"
        if verdict == "reject":
            plan["strategy_attempts"] = plan.get("strategy_attempts", 0) + 1
            if switch_to_next_plan_same_factor(session):
                return (
                    "That tells me this strategy itself is not landing, so I do not want to keep pushing it. "
                    f"Let me switch to a different strategy for the same {plan.get('factor')} factor. {treatment_prompt_for_plan(current_treatment_plan(session))}"
                )
            if switch_to_next_factor(session):
                return (
                    "I do not want to keep forcing this factor in the wrong way. "
                    f"Let me move to the next factor with a new strategy. {treatment_prompt_for_plan(current_treatment_plan(session))}"
                )
            return "I do not want to keep forcing the wrong treatment. We will need a genuinely different direction next time."

    # all steps finished -> accept plan, maybe continue same factor or next factor
    if not step:
        plan["status"] = "accepted"
        if plan.get("id") not in tm["accepted_plan_ids"]:
            tm["accepted_plan_ids"].append(plan.get("id"))
        fs = tm["factors"][tm.get("active_factor")]
        fs["accepted"] = True
        if len(tm["accepted_plan_ids"]) >= tm.get("required_accepted", 2):
            tm["session_close_allowed"] = True
            return "We now have at least two workable treatment directions that you have agreed to try. We can keep working them next time, and you can come back whenever you want to keep building them."
        if switch_to_next_factor(session):
            return f"Good. We have one workable direction in place. I do not want to stop with only one, so let’s add another. {treatment_prompt_for_plan(current_treatment_plan(session))}"
        return "We have one workable direction in place. I want at least one more before we stop, so we can keep building from here next time."

    # treatment logic inside the active step
    variant = current_variant(step)

    if verdict == "detail_request":
        return concrete_variant_response(step, variant)

    if verdict == "reject":
        old_mode = (variant.get("mode") or "").lower()
        mark_current_variant_rejected(step)
        if next_unrejected_variant(step):
            new_variant = current_variant(step)
            return (
                f"That makes sense. {old_mode or 'that approach'} is not the right way to do this step for you, so I do not want to repeat it. "
                f"Let me keep the same step but change the method. {concrete_variant_response(step, new_variant)} Does that feel any more realistic?"
            )
        step["failed"] = True
        plan["strategy_attempts"] = plan.get("strategy_attempts", 0) + 1
        if switch_to_next_plan_same_factor(session):
            return (
                "That tells me the whole strategy is not landing for this factor, not just one sentence or one exercise. "
                f"So I want to switch to a different strategy for the same factor. {treatment_prompt_for_plan(current_treatment_plan(session))}"
            )
        if switch_to_next_factor(session):
            return (
                "I do not want to keep pushing the wrong strategy for this factor. "
                f"Let me move to the next factor with a new strategy. {treatment_prompt_for_plan(current_treatment_plan(session))}"
            )
        return "I do not want to keep repeating strategies that are not landing. We can pause here and come back with new options."

    if verdict in {"accept", "neutral"}:
        if verdict == "accept":
            step["accepted"] = True
            plan["current_step"] = plan.get("current_step", 0) + 1
            next_step = current_treatment_step(plan)
            if not next_step:
                return render_treatment_response(session, "")
            next_variant = current_variant(next_step)
            return (
                f"Good. Then the next step is {next_step.get('title')}. "
                f"In daily life, here is what that looks like: {next_variant.get('instruction')} "
                f"The reason for this step is: {next_variant.get('why_help')} Does that seem workable?"
            )
        # neutral -> stay with current step but do not repeat concept; keep concrete
        return (
            f"Let’s stay concrete and not drift back into explanation. {step.get('title')}: {variant.get('instruction')} "
            f"The point of doing it this way is: {variant.get('why_help')} Does that seem workable?"
        )

    return "Let’s keep it simple and stay with one concrete next step."

def run_multi_agent_turn(patient_input: str, session: Optional[Dict[str, Any]]):
    if session is None or not isinstance(session, dict) or "messages" not in session:
        session = initial_session_state()

    patient_input = (patient_input or "").strip()
    if not patient_input:
        return (
            ui_chat_history(session["messages"]),
            session,
            session.get("clinical_state", {}),
            session.get("planner_output", {}),
            session.get("followup_output", {}),
            session.get("strategy_output", {}),
            session.get("style_output", {}),
            planner_visible_treatment_table(session),
        )

    session = copy.deepcopy(session)
    sanitize_restored_session(session)
    session.setdefault("session_meta", {}).setdefault("treatment_restore_policy", "drop_and_rebuild_from_intake")
    session["turn_id"] += 1
    session["messages"].append({"role": "user", "content": patient_input})

    updated_state = state_tracker_agent(session["clinical_state"], session["messages"])
    session["clinical_state"] = updated_state

    raw_planner_output = planner_agent(session["clinical_state"], session["messages"], planner_visible_treatment_table(session))
    followup_output = followup_judge_agent(session["clinical_state"], session["messages"])
    session["followup_output"] = followup_output

    planner_output = enforce_domain_gate(session["clinical_state"], raw_planner_output)
    planner_output = enforce_followup_gate(session["clinical_state"], followup_output, planner_output)
    planner_output = enforce_assessment_gate(session["clinical_state"], planner_output)

    session["planner_output"] = planner_output
    session["clinical_state"]["current_stage"] = planner_output["current_stage"]
    session["clinical_state"]["assessment_micro_step"] = planner_output["assessment_micro_step"]

    strategy_output = strategy_agent(session["clinical_state"], planner_output, session["messages"], planner_visible_treatment_table(session))
    session["strategy_output"] = strategy_output

    in_plan_mode = planner_output.get("treatment_discussion_allowed", False) or session.get("treatment_memory", {}).get("enabled", False)

    if in_plan_mode:
        session["clinical_state"]["current_stage"] = "PLAN"
        session["clinical_state"]["assessment_micro_step"] = "PLAN_SELECTION"
        planner_output["treatment_discussion_allowed"] = True

        # When treatment officially starts, always prefer a fresh treatment JSON
        # rebuilt from intake / factor state rather than any restored history table.
        ensure_fresh_treatment_on_entry(session)

        draft = render_treatment_response(session, patient_input)
        session["strategy_output"] = {**strategy_output, "treatment_memory": session.get("treatment_memory", {})}

        rewritten = rewrite_draft_for_natural_flow(
            draft=draft,
            latest_patient_text=patient_input,
            one_turn_goal=planner_output.get("one_turn_goal", ""),
            domain_confirmed=planner_output.get("domain_confirmed", False),
        )
        final_response = rewritten if plan_rewrite_preserves_control(draft, rewritten) else draft
        final_response = plan_mode_minimal_cleanup(final_response, planner_output)
        session["style_output"] = {
            "needs_rewrite": False,
            "issues": [],
            "kept_micro_goal": planner_output.get("one_turn_goal", ""),
            "contains_treatment_leak": False,
            "contains_domain_leak": False,
            "sounds_llmish": False,
            "sounds_cliche": False,
            "lacks_empathy": False,
            "final_response": final_response,
        }
    else:
        draft = drafter_agent(
            session["clinical_state"],
            planner_output,
            followup_output,
            strategy_output,
            session["messages"],
            session["turn_id"],
        )

        draft = rewrite_draft_for_natural_flow(
            draft=draft,
            latest_patient_text=patient_input,
            one_turn_goal=planner_output.get("one_turn_goal", ""),
            domain_confirmed=planner_output.get("domain_confirmed", False),
        )

        style_output = style_critic_agent(session["messages"], draft, planner_output, followup_output, strategy_output)
        session["style_output"] = style_output

        final_response = style_output.get("final_response", "").strip() or draft.strip()

        if style_output.get("sounds_llmish", False) or contains_banned_style_phrase(final_response):
            final_response = rewrite_llmish_clinical_text(
                final_response,
                one_turn_goal=planner_output.get("one_turn_goal", ""),
            )

        if style_output.get("sounds_cliche", False) or contains_cliche_phrase(final_response):
            final_response = rewrite_if_cliche(
                final_response,
                one_turn_goal=planner_output.get("one_turn_goal", ""),
                latest_patient_text=patient_input,
            )

        final_response = remove_smoking_leak_if_needed(
            final_response,
            domain_confirmed=planner_output.get("domain_confirmed", False),
            one_turn_goal=planner_output.get("one_turn_goal", ""),
        )

        if style_output.get("lacks_empathy", False) or lacks_empathy(final_response):
            final_response = rewrite_for_more_empathy(
                final_response,
                one_turn_goal=planner_output.get("one_turn_goal", ""),
                recent_patient_text=patient_input,
            )

        final_response = remove_treatment_leak_if_needed(
            final_response,
            treatment_allowed=planner_output.get("treatment_discussion_allowed", False),
            one_turn_goal=planner_output.get("one_turn_goal", ""),
        )

        final_response = enforce_single_question_turn(final_response)

        if contains_banned_style_phrase(final_response):
            final_response = rewrite_llmish_clinical_text(
                final_response,
                one_turn_goal=planner_output.get("one_turn_goal", ""),
            )

        if contains_cliche_phrase(final_response):
            final_response = rewrite_if_cliche(
                final_response,
                one_turn_goal=planner_output.get("one_turn_goal", ""),
                latest_patient_text=patient_input,
            )

        final_response = enforce_single_question_turn(final_response)

    session["messages"].append({"role": "assistant", "content": final_response})

    return (
        ui_chat_history(session["messages"]),
        session,
        session["clinical_state"],
        session["planner_output"],
        session["followup_output"],
        session["strategy_output"],
        session["style_output"],
        planner_visible_treatment_table(session),
    )


def restore_session_from_history(restored_session: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if restored_session is None or not isinstance(restored_session, dict):
        return initial_session_state()
    session = copy.deepcopy(restored_session)
    session.setdefault("messages", [])
    session.setdefault("clinical_state", initial_session_state()["clinical_state"])
    session.setdefault("planner_output", {})
    session.setdefault("followup_output", {})
    session.setdefault("strategy_output", {})
    session.setdefault("style_output", {})
    session.setdefault("turn_id", 0)
    session.setdefault("session_meta", {})
    strip_treatment_tables_from_session(session)
    return session


def reset_session():
    session = initial_session_state()
    return [], session, session["clinical_state"], {}, {}, {}, {}, {}


# =========================
# 11. Gradio UI
# =========================
with gr.Blocks() as demo:
    gr.Markdown("## ChatThero Multi-Agent Clinician")
    gr.Markdown(
        "Flow: **State Tracker → Planner → FollowUp Judge → Domain Gate → FollowUp Gate → Assessment Gate → Strategy Selector → Response Drafter → Doctor-Style Critic**"
    )

    session_state = gr.State(initial_session_state())

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Chat Dialogue", height=650)
            txt = gr.Textbox(
                label="Patient Input",
                placeholder="Type what the patient would say...",
                lines=4,
            )
            with gr.Row():
                send_btn = gr.Button("Send", variant="primary")
                clear_btn = gr.Button("Reset")

        with gr.Column(scale=2):
            state_json = gr.JSON(label="Clinical State")
            planner_json = gr.JSON(label="Planner Output")
            followup_json = gr.JSON(label="FollowUp Judge Output")
            strategy_json = gr.JSON(label="Strategy Output")
            style_json = gr.JSON(label="Style Critic Output")
            treatment_json = gr.JSON(label="Treatment Table (new schema only)")

    send_btn.click(
        fn=run_multi_agent_turn,
        inputs=[txt, session_state],
        outputs=[chatbot, session_state, state_json, planner_json, followup_json, strategy_json, style_json, treatment_json],
    )

    txt.submit(
        fn=run_multi_agent_turn,
        inputs=[txt, session_state],
        outputs=[chatbot, session_state, state_json, planner_json, followup_json, strategy_json, style_json, treatment_json],
    )

    clear_btn.click(
        fn=reset_session,
        inputs=[],
        outputs=[chatbot, session_state, state_json, planner_json, followup_json, strategy_json, style_json, treatment_json],
    )

demo.launch(server_name="0.0.0.0", server_port=8005, share=True)
