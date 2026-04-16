import os
import json
import random
from pathlib import Path

import pandas as pd


random.seed(42)

# =========================
# Therapist / counselor prompt
# =========================
therapist_conversation_prompt = (
    "You are a helpful addiction counselor / therapist. "
    "Your goal is to persuade the patient to reduce or quit their addictive behavior "
    "(for example smoking, alcohol use, or drug use) in a supportive, realistic, and empathetic way. "
    "You may use motivational interviewing, CBT-style support, emotional support, reflective listening, "
    "gentle persuasion, and practical behavior-change suggestions. "
    "Do not mention strategy names explicitly. "
    "You need to provide two things in JSON format: "
    "1) your response to the patient, "
    "2) the persuasion strategy/strategies you used. "
    "Generate output in JSON with exactly two fields: "
    "'response' and 'strategy'. "
    "'response' should be your reply to the patient. "
    "'strategy' should be a list of strategy names you used. "
    "Do not alter the field names or the JSON format."
    "Do not use emoji, emoticons, kaomoji, or decorative symbols in the response."
)

# =========================
# Paths
# =========================
profile_dir = Path("/home/jwang/Project/persuasion_rl_single_turn/verl/data/drug/profile_outputs")
out_dir = Path("/home/jwang/Project/persuasion_rl_single_turn/verl/data/drug/")
out_dir.mkdir(parents=True, exist_ok=True)

output_file = out_dir / "train_addiction_profiles.parquet"


# =========================
# Helper functions
# =========================
def infer_addiction_type(analysis_text: str) -> str:
    """
    Infer a rough addiction type from the analysis text.
    """
    text = analysis_text.lower()

    smoking_keywords = [
        "smoking", "smoke", "cigarette", "nicotine", "vape", "vaping", "tobacco"
    ]
    alcohol_keywords = [
        "alcohol", "drinking", "drink", "beer", "wine", "vodka", "whiskey", "liquor"
    ]
    drug_keywords = [
        "marijuana", "weed", "cannabis", "opioid", "heroin", "cocaine", "meth",
        "drug", "substance", "fentanyl", "prescription misuse", "pill", "addiction"
    ]

    if any(k in text for k in smoking_keywords):
        return "smoking / nicotine use"
    if any(k in text for k in alcohol_keywords):
        return "alcohol use"
    if any(k in text for k in drug_keywords):
        return "drug / substance use"
    return "addiction-related behavior"


def build_patient_prompt(author: str, analysis: str) -> str:
    addiction_type = infer_addiction_type(analysis)

    prompt = f"""You are this patient in a counseling conversation.

Username: {author}
Issue: {addiction_type}

Background about you:
{analysis}

The counselor is trying to get you to reduce or quit. Reply as this patient would actually reply in the moment.

Guidelines:
- Stay consistent with the background.
- Speak casually and naturally.
- Respond only to what the counselor just said; do not over-explain unless it feels natural.
- It is okay to be uncertain, resistant, defensive, vague, emotional, brief, or inconsistent.
- Do not suddenly become highly self-aware, neatly analytical, or eager to make a plan unless the conversation truly earns it.
- Keep the reply at a natural conversational length, usually short to medium.
- Your persuasion rating is internal; do not mention the rating or explain it directly.
- Do not use emoji, emoticons, kaomoji, or decorative symbols in the response.
Return ONLY valid JSON with exactly these two fields:
{{
  "response": "<your reply as the patient>",
  "persuasion_rating": <integer 1 to 10>
}}
"""
    return prompt

# =========================
# Load profiles and build train rows
# =========================
train_rows = []

profile_files = sorted(profile_dir.glob("*.json"))

for idx, profile_path in enumerate(profile_files):
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        author = data.get("author", f"unknown_author_{idx}")
        analysis = data.get("analysis", "").strip()

        if not analysis:
            print(f"[Skip] Empty analysis in file: {profile_path}")
            continue

        patient_prompt = build_patient_prompt(author=author, analysis=analysis)

        train_rows.append({
            "index": idx,
            "prompt": therapist_conversation_prompt,
            "nurse_conversation_prompt": therapist_conversation_prompt,
            "patient_conversation_prompt": patient_prompt,
            "author": author,
            "profile_path": str(profile_path),
            "addiction_type": infer_addiction_type(analysis),
            "raw_analysis": analysis,
        })

    except Exception as e:
        print(f"[Error] Failed to process {profile_path}: {e}")


# =========================
# Shuffle and save
# =========================
random.shuffle(train_rows)

train_df = pd.DataFrame(train_rows)

train_df.to_parquet(output_file, engine="pyarrow", index=False)

print(f"Saved {len(train_df)} rows to: {output_file}")
print(train_df.head(3).to_dict(orient="records"))