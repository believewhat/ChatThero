import os
import json
import re
from openai import OpenAI

# ========== CONFIG ==========
model_name = 'gpt-4o'
gpt4_client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input_json_path", type=str, required=True)
parser.add_argument("--output_jsonl_path", type=str, required=True)
args = parser.parse_args()

input_json_path = args.input_json_path
output_jsonl_path = args.output_jsonl_path



# ========== STEP 1: 标注需要修改的 assistant 索引 ==========
def build_identify_weak_turns_prompt(dialogue):
    dialogue_str = "\n".join([f"{idx}. {t['role'].capitalize()}: {t['content'].strip()}" for idx, t in enumerate(dialogue)])
    prompt = f"""
You are a clinical counseling assistant reviewing a full multi-turn conversation between a patient (user) and a therapist (assistant).

Please read the full conversation carefully. Only review the assistant's messages.

Return a JSON list of the indexes of assistant messages that should be revised. A message should be revised only if it clearly exhibits one or more of the following issues, or significantly weakens the effectiveness of the conversation:

1. Fails to respond directly to what the user just said
2. Lacks empathy or emotional understanding
3. Offers vague or generic suggestions instead of actionable next steps
4. Continues too long even after the user has clearly accepted help (i.e., should have ended)
5. Uses inappropriate or one-size-fits-all therapeutic strategies
6. Hallucinates or assumes personal details not provided by the user

Do not mark messages that are generally good. Only include those that either contain obvious flaws, or clearly miss a chance to make the conversation stronger.

Respond ONLY with a list of assistant turn indexes (e.g., [1, 3, 5]) in JSON format. Do not include any explanations or markdown.
---
### Conversation:
{dialogue_str}
---
"""


    return prompt

def get_weak_turn_indices(dialogue):
    prompt = build_identify_weak_turns_prompt(dialogue)
    response = gpt4_client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    try:
        content = response.choices[0].message.content.strip()
        # 去除 Markdown 包裹
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\n(.+?)\n```$", r"\1", content.strip(), flags=re.DOTALL)

        indices = json.loads(content)
        return indices if isinstance(indices, list) else []
    except Exception as e:
        print("⚠️ Failed to parse GPT output:", e)
        return []

# ========== STEP 2: 根据索引生成更好的回复 ==========
def build_revise_prompt(context, bad_reply):
    context_str = "\n".join([f"{x['role'].capitalize()}: {x['content'].strip()}" for x in context])
    prompt = f"""
You are a clinical counseling assistant reviewing a conversation between a user and an assistant.

Please revise the assistant's reply based on the conversation history. The original response is considered weak because it may be vague, emotionally flat, overly general, hallucinated, or misses an opportunity to advance therapy.

Please revise it according to the following guidelines:
- Respond directly and specifically to the user’s last message
- Show emotional understanding and empathy
- Offer one or two clear and concrete next steps—not an overwhelming list
- Avoid hallucinating personal facts not stated by the user (e.g., don’t assume they like drawing unless they said so)
- If the user has already accepted the plan or is ready to take action, conclude the session warmly instead of introducing more suggestions

Your revised reply should be gentle, realistic, and supportive. Avoid dumping too many strategies at once—build momentum gradually.

---
### Conversation history:
{context_str}

### Weak assistant reply:
{bad_reply.strip()}

---
### Please return ONLY the revised reply. It should be emotionally attuned, focused, and actionable. Avoid any explanation or metadata.
"""

    return prompt

def generate_revised_replies(dialogue, indices):
    results = []
    for idx in indices:
        if dialogue[idx]["role"] != "assistant":
            continue

        context = dialogue[:idx]
        bad_reply = dialogue[idx]["content"]

        prompt = build_revise_prompt(context, bad_reply)
        response = gpt4_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )

        revised = response.choices[0].message.content.strip()

        # 构造 prompt + chosen/rejected 对
        prompt_str = "\n".join([
            f"{turn['role'].capitalize()}: {turn['content'].strip()}"
            for turn in context
        ])

        results.append({
            "prompt": prompt_str,
            "chosen": revised,
            "rejected": bad_reply.strip()
        })
    return results

# ========== MAIN WORKFLOW ==========
if __name__ == '__main__':
    with open(input_json_path, 'r', encoding='utf-8') as f:
        full_dialogue = json.load(f)

    print("🔍 Step 1: Identifying weak assistant turns...")
    bad_indices = get_weak_turn_indices(full_dialogue)
    print("⚠️ Weak assistant indices:", bad_indices)

    print("✏️ Step 2: Revising responses...")
    dpo_records = generate_revised_replies(full_dialogue, bad_indices)

    print(f"💾 Saving {len(dpo_records)} DPO records to: {output_jsonl_path}")
    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)
    with open(output_jsonl_path, 'w', encoding='utf-8') as f:
        for item in dpo_records:
            json.dump(item, f, ensure_ascii=False)
            f.write("\n")
