from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
MAIN = HERE / "generate_visits_1_2.py"
spec = importlib.util.spec_from_file_location("longitudinal_v7_runtime", MAIN)
if spec is None or spec.loader is None:
    raise RuntimeError("could not load longitudinal runtime")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)

SYSTEM_V1 = r"""
You are GPT-5.6 Sol performing one tightly scoped correction on an otherwise finalized Visit 1. Return replacement Doctor speech for exactly exchange_id v1_e24. Do not alter Patient speech, facts, chronology, plan disposition, or any other exchange.

The Doctor must do only three things: acknowledge that locking the pack away could create another preoccupation; explicitly retire the entire locker/access-control direction, including smaller storage versions; check briefly that this mechanism-level concern was understood. The Doctor must NOT ask the Patient which cigarette, cue, plan, or treatment direction should come next and must not preview the later handoff plan.

Keep the turn warm, concise, and spoken. No medication content.
Return JSON only: {"exchange_id":"v1_e24","doctor":"..."}
""".strip()

SYSTEM_V2 = r"""
You are GPT-5.6 Sol performing two tightly scoped corrections on an otherwise finalized Visit 2. Return replacement Doctor speech for exactly v2_e01 and v2_e12. Do not alter Patient speech, facts, chronology, dispositions, or any other exchange.

- v2_e01: Begin the follow-up as a new clinical visit. Use a warm greeting and one broad open question about how things have been since the last meeting. Do not mention smoking, the work idea, demanding tasks, handoffs, implementation, or an expected outcome. The existing Patient reply will disclose the trial first.
- v2_e12: Acknowledge why the non-smoking staff space would not preserve a real private break and could force the Patient to explain themself. Explicitly retire that entire work-break/location direction rather than shrinking it. End by checking that the concern was understood. Do not mention, preview, recommend, or hint at morning coffee, dinner, another cue, or any next treatment direction.

Keep both turns warm, concise, and spoken. No medication content.
Return JSON only: {"replacements":[{"exchange_id":"v2_e01","doctor":"..."},{"exchange_id":"v2_e12","doctor":"..."}]}
""".strip()


def row_by_id(visit: dict, exchange_id: str) -> dict:
    matches = [row for row in visit["pairs"] if row.get("exchange_id") == exchange_id]
    if len(matches) != 1:
        raise RuntimeError(f"expected one row: {exchange_id}")
    return matches[0]


def main() -> int:
    key = os.environ.pop("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("secure wrapper did not supply an API key")
    from openai import OpenAI

    v1_output = runtime.V1_OUTPUT
    v2_output = runtime.V2_OUTPUT
    v1 = runtime.read_json(v1_output / "visit_1.final.json")
    v2 = runtime.read_json(v2_output / "visit_2.final.json")
    v1_raw = runtime.read_json(v1_output / "visit_1.multi_agent_raw.final.json")
    v2_raw = runtime.read_json(v2_output / "visit_2.multi_agent_raw.final.json")
    client = OpenAI(api_key=key, timeout=900, max_retries=0)
    try:
        v1_replacement = runtime.call_json(
            client, output=v1_output,
            path=v1_output / "calls" / "sol_focused_retirement_responsibility_cleanup.json",
            model=runtime.SOL, system=SYSTEM_V1,
            payload={"source_visit": v1, "target_exchange_id": "v1_e24", "all_other_content_must_remain_exact": True},
            role="sol_focused_visit1_retirement_responsibility_cleanup", effort="high",
        )
        v2_replacements = runtime.call_json(
            client, output=v2_output,
            path=v2_output / "calls" / "sol_focused_opening_and_retirement_cleanup.json",
            model=runtime.SOL, system=SYSTEM_V2,
            payload={"source_visit": v2, "target_exchange_ids": ["v2_e01", "v2_e12"], "all_other_content_must_remain_exact": True},
            role="sol_focused_visit2_opening_and_retirement_cleanup", effort="high",
        )
    finally:
        client.close()

    if v1_replacement.get("exchange_id") != "v1_e24" or not isinstance(v1_replacement.get("doctor"), str):
        raise RuntimeError("invalid Visit 1 focused replacement")
    rows = v2_replacements.get("replacements")
    if not isinstance(rows, list) or {row.get("exchange_id") for row in rows if isinstance(row, dict)} != {"v2_e01", "v2_e12"}:
        raise RuntimeError("invalid Visit 2 focused replacements")
    v1_new = copy.deepcopy(v1)
    row_by_id(v1_new, "v1_e24")["doctor"] = v1_replacement["doctor"].strip()
    v2_new = copy.deepcopy(v2)
    for replacement in rows:
        doctor = replacement.get("doctor")
        if not isinstance(doctor, str) or not doctor.strip():
            raise RuntimeError("empty Visit 2 focused replacement")
        row_by_id(v2_new, replacement["exchange_id"])["doctor"] = doctor.strip()

    v1_doctor = row_by_id(v1_new, "v1_e24")["doctor"].casefold()
    if any(term in v1_doctor for term in ("which cigarette", "which plan", "which direction", "what treatment", "what would you like")):
        raise RuntimeError("Visit 1 still asks Patient to select treatment")
    v2_open = row_by_id(v2_new, "v2_e01")["doctor"].casefold()
    if any(term in v2_open for term in ("smok", "work", "handoff", "demanding", "plan", "idea")):
        raise RuntimeError("Visit 2 opening is still leading")
    v2_retire = row_by_id(v2_new, "v2_e12")["doctor"].casefold()
    if any(term in v2_retire for term in ("morning", "coffee", "dinner", "meal", "next direction", "different option", "another option")):
        raise RuntimeError("Visit 2 retirement still previews next direction")

    v1_new = runtime.validate_final(v1_new, v1_raw, 1)
    v2_new = runtime.validate_final(v2_new, v2_raw, 2)
    runtime.write_json(v1_output / "visit_1.final.json", v1_new)
    (v1_output / "visit_1.md").write_text(runtime.render(v1_new), encoding="utf-8")
    runtime.write_json(v2_output / "visit_1.final.frozen.json", v1_new)
    runtime.write_json(v2_output / "visit_2.final.json", v2_new)
    (v2_output / "visit_2.md").write_text(runtime.render(v2_new), encoding="utf-8")

    memory1 = runtime.read_json(v1_output / "visit_1.memory.json")
    memory1["source_visit_1_final_sha256"] = runtime.sha(v1_new)
    runtime.write_json(v1_output / "visit_1.memory.json", memory1)
    runtime.write_json(v2_output / "visit_1.memory.frozen.json", memory1)
    memory2 = runtime.read_json(v2_output / "visit_2.memory.json")
    memory2["source_visit_1_memory_sha256"] = runtime.sha(memory1)
    memory2["source_visit_2_final_sha256"] = runtime.sha(v2_new)
    runtime.write_json(v2_output / "visit_2.memory.json", memory2)

    for output, visit_id, final, memory in ((v1_output, 1, v1_new, memory1), (v2_output, 2, v2_new, memory2)):
        progress = runtime.read_json(output / "generation_progress.json")
        progress["new_api_calls"] = sum(1 for _ in (output / "calls.jsonl").open(encoding="utf-8"))
        progress["final_sha256"] = runtime.sha(final)
        progress["memory_sha256"] = runtime.sha(memory)
        progress["focused_sol_cleanup_applied"] = True
        runtime.write_json(output / "generation_progress.json", progress)
    print((v1_output / "index.md").resolve())
    print((v2_output / "index.md").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
