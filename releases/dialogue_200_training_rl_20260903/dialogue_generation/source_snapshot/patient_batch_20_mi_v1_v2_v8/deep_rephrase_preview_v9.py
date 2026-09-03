from __future__ import annotations

import copy
import difflib
import importlib.util
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI


ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
HERE = Path(__file__).resolve().parent
ORIGINAL_ROOT = ROOT / "work/patient_batch_20_mi_visit1_visit2_preview_v8_20260818"
SOURCE_ROOT = ROOT / "work/patient_batch_20_rephrase_preview_v8_2_20260819"
OUTPUT_ROOT = ROOT / "work/patient_batch_5_deep_rephrase_preview_v9_20260819"

TARGETS: tuple[tuple[str, int], ...] = (
    ("pt_95e19cbf64f0305b", 2),
    ("pt_079d0a90f299ac7c", 2),
    ("pt_d463cad6d0fa364d", 2),
    ("pt_d1cd94c09f574933", 2),
    ("pt_ee3865f12209e469", 1),
)

TARGETED_INSTRUCTIONS = {
    ("pt_95e19cbf64f0305b", 2): (
        "The Patient must not say the song proved or failed to prove anything, and must not say 'those are the "
        "facts.' Have the Patient simply report that the song was used, smoking did not happen during the laundry, "
        "the hand still hurt or felt twitchy, and starting the music felt awkward. The Doctor then states what is "
        "known and what remains uncertain."
    ),
    ("pt_079d0a90f299ac7c", 2): (
        "The Patient must not call anything a clear lapse or completed try. The Patient says in ordinary language: "
        "the first time I actually smoked; the later time I thought about leaving, froze, and the moment passed. "
        "The Doctor—not the Patient—labels the cigarette a lapse and explains that the later moment shows hesitation "
        "but cannot show whether leaving would have worked. Preserve the unknown setting of the cigarette."
    ),
    ("pt_d463cad6d0fa364d", 2): (
        "Do not ask the Patient to invent the access-boundary treatment. After establishing that the urge returned "
        "on re-entering the screen setting, the Doctor recommends one selected screen segment with nicotine outside "
        "the room and explains why. The Patient responds that one segment may be acceptable but rejects controlling "
        "the whole evening. The Doctor narrows the boundary: it ends with that segment, and then the Patient decides. "
        "The Patient may later rehearse the agreed steps in ordinary words, but must not originate the polished plan."
    ),
    ("pt_d1cd94c09f574933", 2): (
        "This Visit was unchanged in v8.2. Rewrite Patient speech throughout into ordinary, varied replies while "
        "preserving every sleep/night-waking fact and result. The Patient reports what happened and what was hard; "
        "the Doctor owns comparisons, plan classification, and the treatment rationale."
    ),
    ("pt_ee3865f12209e469", 1): (
        "This Visit 1 was unchanged in v8.2. Rewrite Patient speech throughout, including assessment, ambivalence, "
        "and planning, into ordinary varied language. Keep present-focused stabilization and care coordination; no "
        "trauma narration, exposure, processing, or medication content. The Patient may state preferences and limits, "
        "but the Doctor must synthesize and explain the concrete plan."
    ),
}

PATIENT_ANALYST_PHRASES = (
    "those are the facts",
    "clear lapse",
    "completed try",
    "not a completed try",
    "proved anything",
    "causal evidence",
    "implementation failure",
    "mechanism failure",
    "partial execution",
    "the outcome shows",
    "the plan entered the sequence",
)


def load_generator() -> Any:
    spec = importlib.util.spec_from_file_location("deep_rephrase_generator", HERE / "generate_batch.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load v8 generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load_generator()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.casefold().replace("’", "'")))


def speech_change_stats(source: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for speaker in ("doctor", "patient"):
        before = [normalize_text(row[speaker]) for row in source["pairs"]]
        after = [normalize_text(row[speaker]) for row in value["pairs"]]
        exact_changed = sum(left != right for left, right in zip(before, after, strict=True))
        material_changed = sum(
            difflib.SequenceMatcher(a=left, b=right).ratio() <= 0.88
            for left, right in zip(before, after, strict=True)
        )
        stats[speaker] = {
            "turns": len(before),
            "exact_changed": exact_changed,
            "exact_changed_ratio": exact_changed / len(before),
            "material_changed": material_changed,
            "material_changed_ratio": material_changed / len(before),
        }
    return stats


def validate_deep_rephrase(
    source: dict[str, Any], value: dict[str, Any], profile: dict[str, Any], patient_id: str, visit_id: int,
) -> dict[str, Any]:
    identity = (value.get("patient_id"), value.get("profile_id"), value.get("difficulty"), value.get("visit_id"))
    expected = (patient_id, profile["profile_id"], profile["difficulty"], visit_id)
    if identity != expected:
        raise RuntimeError(f"{patient_id} v{visit_id}: identity mismatch")
    source_shape = [
        (row["exchange_id"], row["controller_key"], row["stage"])
        for row in source["pairs"]
    ]
    value_shape = [
        (row.get("exchange_id"), row.get("controller_key"), row.get("stage"))
        for row in value.get("pairs", [])
    ]
    if value_shape != source_shape:
        raise RuntimeError(f"{patient_id} v{visit_id}: structure changed")
    if visit_id == 1:
        by_key = {row["controller_key"]: row for row in value["pairs"]}
        by_key["current_amount"]["doctor"] = generator.final_current_amount_question(profile)
        by_key["current_amount"]["patient"] = profile["current_amount_answer"]
        by_key["most_reluctant"]["doctor"] = generator.most_reluctant_question(profile)
    patient_words: list[int] = []
    for row in value["pairs"]:
        for speaker in ("doctor", "patient"):
            text = row.get(speaker)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"{patient_id} v{visit_id}: empty {speaker}")
            generator.assert_clean(text, f"{patient_id} v{visit_id} {speaker}")
        if generator.util.longest_shared_run(row["doctor"], row["patient"]) >= 13:
            raise RuntimeError(f"{patient_id} v{visit_id}: Patient parroting")
        patient_words.append(len(row["patient"].split()))
    for key in ("doctor_close", "patient_close"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise RuntimeError(f"{patient_id} v{visit_id}: missing close")
        generator.assert_clean(value[key], f"{patient_id} v{visit_id} {key}")
    if sum(patient_words) / len(patient_words) > 42:
        raise RuntimeError(f"{patient_id} v{visit_id}: Patient remains too polished")
    patient_text = " ".join(
        [row["patient"] for row in value["pairs"]] + [value["patient_close"]]
    ).casefold()
    found = [phrase for phrase in PATIENT_ANALYST_PHRASES if phrase in patient_text]
    if found:
        raise RuntimeError(f"{patient_id} v{visit_id}: Patient retains analyst language {found}")
    stats = speech_change_stats(source, value)
    if stats["patient"]["exact_changed_ratio"] < 0.75:
        raise RuntimeError(
            f"{patient_id} v{visit_id}: Patient rewrite too shallow "
            f"{stats['patient']['exact_changed_ratio']:.1%}"
        )
    if stats["patient"]["material_changed_ratio"] < 0.55:
        raise RuntimeError(
            f"{patient_id} v{visit_id}: Patient material rewrite too shallow "
            f"{stats['patient']['material_changed_ratio']:.1%}"
        )
    if stats["doctor"]["exact_changed_ratio"] < 0.50:
        raise RuntimeError(
            f"{patient_id} v{visit_id}: Doctor rewrite too shallow "
            f"{stats['doctor']['exact_changed_ratio']:.1%}"
        )
    if (patient_id, visit_id) == ("pt_95e19cbf64f0305b", 2):
        if not all(term in patient_text for term in ("song", "without smoking")):
            raise RuntimeError("pt_95e Visit 2: ordinary outcome report missing")
        doctor_text = " ".join(row["doctor"] for row in value["pairs"]).casefold()
        if not any(term in doctor_text for term in ("still don't know", "still do not know", "can't tell whether", "cannot tell whether")):
            raise RuntimeError("pt_95e Visit 2: Doctor uncertainty calibration missing")
    if (patient_id, visit_id) == ("pt_079d0a90f299ac7c", 2):
        if not all(term in patient_text for term in ("actually smoked", "froze")):
            raise RuntimeError("pt_079 Visit 2: ordinary event contrast missing")
        doctor_text = " ".join(row["doctor"] for row in value["pairs"]).casefold()
        if "lapse" not in doctor_text or "hesitat" not in doctor_text:
            raise RuntimeError("pt_079 Visit 2: Doctor-owned classification missing")
    if (patient_id, visit_id) == ("pt_d463cad6d0fa364d", 2):
        by_key = {row["controller_key"]: row for row in value["pairs"]}
        recommendation_text = " ".join(
            by_key[key]["doctor"]
            for key in ("direction", "elicit_idea", "develop_idea", "provide_elicit")
        ).casefold()
        if not all(term in recommendation_text for term in ("one", "screen", "outside the room")):
            raise RuntimeError("pt_d463 Visit 2: Doctor recommendation missing")
        early_patient = (by_key["direction"]["patient"] + " " + by_key["elicit_idea"]["patient"]).casefold()
        if all(term in early_patient for term in ("screen segment", "outside the room", "until")):
            raise RuntimeError("pt_d463 Visit 2: Patient still originates the polished plan")
        if "whole evening" not in patient_text:
            raise RuntimeError("pt_d463 Visit 2: Patient boundary missing")
    return stats


def profile_for(patient_id: str, visit_id: int) -> dict[str, Any]:
    patient_root = ORIGINAL_ROOT / patient_id
    name = "mi_profile.visit1.frozen.json" if visit_id == 1 else "mi_profile.frozen.json"
    return read_json(patient_root / name)


def generate_one(key: str, patient_id: str, visit_id: int) -> dict[str, Any]:
    source_root = SOURCE_ROOT / patient_id / f"visit_{visit_id}"
    original_root = ORIGINAL_ROOT / patient_id / f"visit_{visit_id}"
    output_root = OUTPUT_ROOT / patient_id / f"visit_{visit_id}"
    calls_root = output_root / "calls"
    calls_root.mkdir(parents=True, exist_ok=True)
    source = read_json(source_root / f"visit_{visit_id}.rephrased_v8_2.json")
    raw = read_json(original_root / f"visit_{visit_id}.multi_agent_raw.final.json")
    spoken_profile = read_json(original_root / "visit_scoped_profile_projection.frozen.json")
    profile = profile_for(patient_id, visit_id)
    client = OpenAI(api_key=key, timeout=900, max_retries=0)
    try:
        response = generator.call_json(
            client,
            output=output_root,
            path=calls_root / f"sol_visit_{visit_id}.deep_rephrase_v9.json",
            model=generator.SOL,
            system=generator.DEEP_SOL_REPHRASE_SYSTEM,
            payload={
                "source_rephrase": source,
                "source_multi_agent_visit": raw,
                "visit_scoped_profile": spoken_profile,
                "patient_specific_instruction": TARGETED_INSTRUCTIONS[(patient_id, visit_id)],
                "structure": [
                    [row["exchange_id"], row["controller_key"], row["stage"]]
                    for row in source["pairs"]
                ],
            },
            role=f"sol_visit_{visit_id}_deep_role_rephrase_v9",
            effort="high",
        )
    finally:
        client.close()
    value = generator.normalize_sol_surface(generator.util.unwrap_visit(response), profile, visit_id)
    stats = validate_deep_rephrase(source, value, profile, patient_id, visit_id)
    generator.util.write_json(output_root / f"visit_{visit_id}.deep_rephrased_v9.json", value)
    generator.util.write_json(output_root / "rewrite_stats.json", stats)
    (output_root / f"visit_{visit_id}.md").write_text(generator.render(value), encoding="utf-8")
    return {
        "patient_id": patient_id,
        "visit_id": visit_id,
        "status": "complete",
        "new_api_calls": 1,
        "rewrite_stats": stats,
    }


def build_index(results: list[dict[str, Any]]) -> None:
    stale = OUTPUT_ROOT / "failures.json"
    if stale.is_file():
        stale.unlink()
    lines = ["# Deep role-rephrase v9 preview", ""]
    for result in sorted(results, key=lambda row: (row["patient_id"], row["visit_id"])):
        patient_id, visit_id = result["patient_id"], result["visit_id"]
        patient_stats = result["rewrite_stats"]["patient"]
        doctor_stats = result["rewrite_stats"]["doctor"]
        lines.extend(
            (
                f"## {patient_id} — Visit {visit_id}",
                "",
                f"- Patient exact changed: {patient_stats['exact_changed']}/{patient_stats['turns']} ({patient_stats['exact_changed_ratio']:.1%})",
                f"- Patient material changed: {patient_stats['material_changed']}/{patient_stats['turns']} ({patient_stats['material_changed_ratio']:.1%})",
                f"- Doctor exact changed: {doctor_stats['exact_changed']}/{doctor_stats['turns']} ({doctor_stats['exact_changed_ratio']:.1%})",
                f"- [Read dialogue]({patient_id}/visit_{visit_id}/visit_{visit_id}.md)",
                "",
            )
        )
    (OUTPUT_ROOT / "index.md").write_text("\n".join(lines), encoding="utf-8")
    generator.util.write_json(
        OUTPUT_ROOT / "preview_manifest.json",
        {
            "schema_version": "chatthero.mi.deep_role_rephrase.v9.preview",
            "source_root": str(SOURCE_ROOT),
            "targets": [[patient_id, visit_id] for patient_id, visit_id in TARGETS],
            "results": sorted(results, key=lambda row: (row["patient_id"], row["visit_id"])),
            "new_api_calls": len(results),
            "doctor_patient_regenerated": False,
            "profile_regenerated": False,
            "memory_regenerated": False,
        },
    )


def main() -> int:
    key = os.environ.pop("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY missing")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            executor.submit(generate_one, key, patient_id, visit_id): (patient_id, visit_id)
            for patient_id, visit_id in TARGETS
        }
        for future in as_completed(futures):
            patient_id, visit_id = futures[future]
            try:
                results.append(future.result())
                print(f"COMPLETE {patient_id} visit{visit_id}", flush=True)
            except Exception as exc:
                failures.append(
                    {
                        "patient_id": patient_id,
                        "visit_id": visit_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                print(f"FAILED {patient_id} visit{visit_id}: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        generator.util.write_json(OUTPUT_ROOT / "failures.json", {"failures": failures})
        return 4
    build_index(results)
    print((OUTPUT_ROOT / "index.md").resolve(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
