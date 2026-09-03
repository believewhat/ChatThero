from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from openai import OpenAI

ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
SOURCE = ROOT / "work/patient_batch_50_multi_agent_longitudinal_v10_delivery_20260819/pt_40c811acce0d2b32"
TARGET = ROOT / "work/patient_batch_50_multi_agent_longitudinal_v11_outputs_20260819/_legacy_english_patch/pt_40c811acce0d2b32"

SYSTEM = """
You are a careful English clinical-dialogue rephrase editor. Rewrite the supplied visit into natural everyday English.
Keep every pair, exchange_id, controller_key, stage, visit_id, patient_id, profile_id, and difficulty exactly unchanged.
Translate the Arabic speech to English without adding facts, removing substantive facts, inventing a plan, or changing the chronology.
The Patient should sound ordinary and uncertain, never like a researcher or a defensive checklist. The Doctor owns clinical summaries.
Do not mention medication, nicotine replacement, prescription aids, or other tobacco products. If the source mentions those topics,
replace them with a brief neutral boundary such as “I have not tried anything else to help me quit.” Use only Latin-script English.
Return one JSON object with the same schema and no markdown.
"""


def rewrite(client: OpenAI, value: dict) -> dict:
    response = client.chat.completions.create(
        model="gpt-5.6-sol",
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(value, ensure_ascii=False)}],
        response_format={"type": "json_object"},
        reasoning_effort="high",
    )
    raw = json.loads(response.choices[0].message.content or "{}")
    if isinstance(raw.get("content"), dict) and "pairs" in raw["content"]:
        raw = raw["content"]
    if len(raw.get("pairs", [])) != len(value.get("pairs", [])):
        raise RuntimeError("pair count changed")
    for before, after in zip(value["pairs"], raw["pairs"], strict=True):
        for key in ("exchange_id", "controller_key", "stage"):
            if after.get(key) != before.get(key):
                raise RuntimeError(f"structure changed: {key}")
    text = " ".join(str(row.get(s, "")) for row in raw.get("pairs", []) for s in ("doctor", "patient")) + " " + str(raw.get("doctor_close", "")) + " " + str(raw.get("patient_close", ""))
    if re.search(r"[\u0600-\u06ff\u4e00-\u9fff\u0400-\u04ff]", text):
        raise RuntimeError("non-English script remains")
    return raw


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    client = OpenAI(timeout=900, max_retries=0)
    try:
        for visit_id in (4, 5, 6):
            source = json.loads((SOURCE / f"visit_{visit_id}.final.json").read_text(encoding="utf-8"))
            out = rewrite(client, source)
            (TARGET / f"visit_{visit_id}.final.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            # The existing renderer is intentionally simple; this patch only needs
            # to provide the corrected JSON for the merged package overlay.
            lines = [f"# pt_40c811acce0d2b32 — Visit {visit_id}", ""]
            for i, row in enumerate(out["pairs"], 1):
                lines += [f"## Exchange {i}", "", f"**Doctor:** {row['doctor']}", "", f"**Patient:** {row['patient']}", ""]
            lines += ["## Close", "", f"**Doctor:** {out['doctor_close']}", "", f"**Patient:** {out['patient_close']}", ""]
            (TARGET / f"visit_{visit_id}.md").write_text("\n".join(lines), encoding="utf-8")
    finally:
        client.close()
    print("pt40 English patch complete")


if __name__ == "__main__":
    main()
