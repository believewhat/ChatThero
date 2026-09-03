from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI


ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
HERE = Path(__file__).resolve().parent
GENERATOR_PATH = HERE / "generate_batch.py"
SOURCE_ROOT = ROOT / "work/patient_batch_20_mi_visit1_visit2_preview_v8_20260818"
OUTPUT_ROOT = ROOT / "work/patient_batch_6_rephrase_preview_v8_1_20260818"

TARGETS: tuple[tuple[str, int], ...] = (
    ("pt_644a6a3ee0122894", 2),
    ("pt_079d0a90f299ac7c", 1),
    ("pt_079d0a90f299ac7c", 2),
    ("pt_1560e80a3837c907", 2),
    ("pt_d31b9507bd36f5c9", 2),
    ("pt_d463cad6d0fa364d", 2),
    ("pt_e9ad72aacc0f4bf7", 2),
)


def load_generator() -> Any:
    spec = importlib.util.spec_from_file_location("mi_v8_rephrase_runtime", GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load v8 generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def all_speech(value: dict[str, Any], speaker: str | None = None) -> str:
    chunks: list[str] = []
    for row in value["pairs"]:
        if speaker is None:
            chunks.extend((row["doctor"], row["patient"]))
        else:
            chunks.append(row[speaker])
    if speaker in (None, "doctor"):
        chunks.append(value["doctor_close"])
    if speaker in (None, "patient"):
        chunks.append(value["patient_close"])
    return " ".join(chunks).casefold()


def planning_speech(value: dict[str, Any]) -> str:
    return " ".join(
        row["doctor"] + " " + row["patient"]
        for row in value["pairs"]
        if row["stage"] in {"planning", "joint_choice"}
    ).casefold()


def require_any(text: str, options: tuple[str, ...], label: str) -> None:
    if not any(option in text for option in options):
        raise RuntimeError(f"{label}: required meaning missing: {options}")


def forbid_any(text: str, options: tuple[str, ...], label: str) -> None:
    found = [option for option in options if option in text]
    if found:
        raise RuntimeError(f"{label}: forbidden regression: {found}")


def validate_critique_logic(value: dict[str, Any], patient_id: str, visit_id: int) -> None:
    whole = all_speech(value)
    doctor = all_speech(value, "doctor")
    plan = planning_speech(value)
    label = f"{patient_id} v{visit_id}"
    if (patient_id, visit_id) == ("pt_644a6a3ee0122894", 2):
        forbid_any(
            doctor,
            (
                "putting the vape on the shelf made reaching less immediate",
                "you finished the cleanup without vaping even though you skipped the pause",
            ),
            label,
        )
        require_any(doctor, ("picked it up and vaped", "did vape", "you vaped"), label)
        require_any(doctor, ("farther away", "farther from you"), label)
        require_any(
            doctor,
            (
                "doesn't prove", "doesn’t prove", "does not prove", "can't be sure",
                "can’t be sure", "cannot be sure", "doesn't tell us for sure",
                "doesn’t tell us for sure",
            ),
            label,
        )
    elif (patient_id, visit_id) == ("pt_079d0a90f299ac7c", 1):
        forbid_any(doctor, ("since that lapse", "after that lapse"), label)
        require_any(doctor, ("closest you came", "closest call", "most tempted"), label)
    elif (patient_id, visit_id) == ("pt_079d0a90f299ac7c", 2):
        require_any(
            doctor,
            (
                "don't know where", "do not know where", "setting is unclear",
                "can't place the setting", "cannot place the setting", "unknown setting",
                "don't remember the setting", "do not remember the setting",
                "setting you can't recall", "setting you cannot recall", "setting you can’t recall",
            ),
            label,
        )
        require_any(
            doctor,
            (
                "separate", "different event", "different moment", "while this later",
                "the later social", "that later social", "in the later social",
            ),
            label,
        )
        forbid_any(doctor, ("in both moments, the agreed step", "both moments show that the agreed step"), label)
    elif (patient_id, visit_id) == ("pt_1560e80a3837c907", 2):
        require_any(
            doctor,
            (
                "did it twice", "carried it out twice", "followed the step twice",
                "put away one item twice", "in both recent moments", "in both getting-home",
                "both times you", "both reported getting-home",
            ),
            label,
        )
        selected_plan = " ".join(
            row["doctor"] + " " + row["patient"]
            for row in value["pairs"]
            if row["stage"] == "joint_choice"
        ).casefold()
        selected_plan += " " + value["doctor_close"].casefold() + " " + value["patient_close"].casefold()
        forbid_any(
            selected_plan,
            ("i'll fold one", "i will fold one", "try folding one", "the plan is to fold one"),
            label,
        )
        require_any(plan, ("zipped", "closed in", "keep the cigarettes away", "keep the pack away"), label)
        require_any(plan, ("clothes are put away", "finished putting the clothes away", "putting clothes away"), label)
    elif (patient_id, visit_id) == ("pt_d31b9507bd36f5c9", 2):
        require_any(doctor, ("read the headline", "began reading", "started reading"), label)
        require_any(doctor, ("still lit", "still smoked", "lit the cigarette"), label)
        forbid_any(doctor, ("neither episode tested", "these moments can't show whether the full experiment"), label)
        require_any(plan, ("closed in", "stays in the pack", "keep the cigarettes closed", "keep the pack closed"), label)
        require_any(plan, ("past the shop-front", "beyond the shop-front"), label)
    elif (patient_id, visit_id) == ("pt_d463cad6d0fa364d", 2):
        require_any(doctor, ("went back to the screen", "returned to the screen", "same screen setting"), label)
        require_any(plan, ("outside the room", "in another room", "leave the nicotine outside"), label)
        require_any(plan, ("one screen segment", "one selected segment", "one part of the screen period"), label)
        forbid_any(plan, ("main test is the window and audio before the screen",), label)
    elif (patient_id, visit_id) == ("pt_e9ad72aacc0f4bf7", 2):
        require_any(doctor, ("poor fit", "didn't fit", "did not fit", "too much setup", "extra setup"), label)
        selected_plan = " ".join(
            row["doctor"] + " " + row["patient"]
            for row in value["pairs"]
            if row["stage"] == "joint_choice"
        ).casefold()
        selected_plan += " " + value["doctor_close"].casefold() + " " + value["patient_close"].casefold()
        forbid_any(
            selected_plan,
            ("pick up the puzzle", "do one clue", "set the puzzle out", "prepare the puzzle"),
            label,
        )
        require_any(plan, ("keep the towel", "towel in", "wipe one surface", "put away three", "keep moving"), label)
    else:
        raise RuntimeError(f"unregistered critique target: {label}")
    if "manufactured cigarette" in whole:
        raise RuntimeError(f"{label}: unnatural product wording")


def source_profile(patient_root: Path, visit_id: int) -> dict[str, Any]:
    name = "mi_profile.visit1.frozen.json" if visit_id == 1 else "mi_profile.frozen.json"
    return read_json(patient_root / name)


def generate_one(generator: Any, key: str, patient_id: str, visit_id: int) -> dict[str, Any]:
    source_patient = SOURCE_ROOT / patient_id
    source_visit_root = source_patient / f"visit_{visit_id}"
    output_visit_root = OUTPUT_ROOT / patient_id / f"visit_{visit_id}"
    calls_root = output_visit_root / "calls"
    calls_root.mkdir(parents=True, exist_ok=True)
    rejected = read_json(source_visit_root / f"visit_{visit_id}.final.json")
    raw = read_json(source_visit_root / f"visit_{visit_id}.multi_agent_raw.final.json")
    profile = source_profile(source_patient, visit_id)
    spoken_profile = read_json(source_visit_root / "visit_scoped_profile_projection.frozen.json")
    instruction = generator.SOL_CORRECTION_INSTRUCTIONS[(patient_id, visit_id)]
    client = OpenAI(api_key=key, timeout=900, max_retries=0)
    try:
        response = generator.call_json(
            client,
            output=output_visit_root,
            path=calls_root / f"sol_visit_{visit_id}.critique_v8_1.json",
            model=generator.SOL,
            system=generator.SOL_CORRECTION_SYSTEM,
            payload={
                "rejected_rephrase": rejected,
                "source_multi_agent_visit": raw,
                "visit_scoped_profile": spoken_profile,
                "correction_instruction": instruction,
                "structure": [
                    [row["exchange_id"], row["controller_key"], row["stage"]]
                    for row in rejected["pairs"]
                ],
            },
            role=f"sol_visit_{visit_id}_critique_rephrase_v8_1",
            effort="high",
        )
    finally:
        client.close()
    value = generator.normalize_sol_surface(generator.util.unwrap_visit(response), profile, visit_id)
    keys = tuple(row["controller_key"] for row in rejected["pairs"])
    value = generator.validate_final(value, copy.deepcopy(rejected), profile, visit_id, keys)
    validate_critique_logic(value, patient_id, visit_id)
    generator.util.write_json(output_visit_root / f"visit_{visit_id}.rephrased_v8_1.json", value)
    (output_visit_root / f"visit_{visit_id}.md").write_text(generator.render(value), encoding="utf-8")
    return {
        "patient_id": patient_id,
        "visit_id": visit_id,
        "status": "complete",
        "source": str(source_visit_root / f"visit_{visit_id}.final.json"),
        "new_api_calls": 1,
        "agent": "gpt-5.6-sol rephrase only",
        "doctor_patient_regenerated": False,
        "memory_regenerated": False,
    }


def copy_unchanged_context(generator: Any, patient_id: str, visit_id: int) -> None:
    source = SOURCE_ROOT / patient_id / f"visit_{visit_id}" / f"visit_{visit_id}.final.json"
    value = read_json(source)
    destination = OUTPUT_ROOT / patient_id / f"visit_{visit_id}"
    destination.mkdir(parents=True, exist_ok=True)
    generator.util.write_json(destination / f"visit_{visit_id}.context_unchanged.json", value)
    (destination / f"visit_{visit_id}.md").write_text(generator.render(value), encoding="utf-8")


def build_indexes(generator: Any, results: list[dict[str, Any]]) -> None:
    stale_failures = OUTPUT_ROOT / "failures.json"
    if stale_failures.is_file():
        stale_failures.unlink()
    affected = {(patient_id, visit_id) for patient_id, visit_id in TARGETS}
    patient_ids = sorted({patient_id for patient_id, _ in TARGETS})
    for patient_id in patient_ids:
        for visit_id in (1, 2):
            if (patient_id, visit_id) not in affected:
                copy_unchanged_context(generator, patient_id, visit_id)
        lines = [f"# {patient_id}", ""]
        for visit_id in (1, 2):
            label = "rephrased" if (patient_id, visit_id) in affected else "unchanged context"
            lines.append(f"- [Visit {visit_id}](visit_{visit_id}/visit_{visit_id}.md) — {label}")
        (OUTPUT_ROOT / patient_id / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    root_lines = [
        "# Rephrase-only critique preview v8.1",
        "",
        "Only the listed affected visits were sent to GPT-5.6 Sol. Doctor/Patient generation, profiles, and memories were not regenerated.",
        "",
    ]
    for patient_id in patient_ids:
        visits = ", ".join(
            f"Visit {visit_id}" for pid, visit_id in TARGETS if pid == patient_id
        )
        root_lines.extend((f"- [{patient_id}]({patient_id}/index.md) — revised {visits}",))
    (OUTPUT_ROOT / "index.md").write_text("\n".join(root_lines) + "\n", encoding="utf-8")
    generator.util.write_json(
        OUTPUT_ROOT / "preview_manifest.json",
        {
            "schema_version": "chatthero.mi.rephrase_only_preview.v8_1",
            "source_root": str(SOURCE_ROOT),
            "output_root": str(OUTPUT_ROOT),
            "targets": [[patient_id, visit_id] for patient_id, visit_id in TARGETS],
            "results": sorted(results, key=lambda row: (row["patient_id"], row["visit_id"])),
            "new_api_calls": len(results),
            "models": ["gpt-5.6-sol"],
            "doctor_patient_regenerated": False,
            "profile_regenerated": False,
            "memory_regenerated": False,
            "formal_longitudinal_delivery": False,
        },
    )


def main() -> int:
    key = os.environ.pop("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY missing")
    if not SOURCE_ROOT.is_dir():
        raise RuntimeError(f"source root missing: {SOURCE_ROOT}")
    generator = load_generator()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(generate_one, generator, key, patient_id, visit_id): (patient_id, visit_id)
            for patient_id, visit_id in TARGETS
        }
        for future in as_completed(futures):
            patient_id, visit_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"COMPLETE {patient_id} visit{visit_id}", flush=True)
            except Exception as exc:
                failures.append(
                    {
                        "patient_id": patient_id,
                        "visit_id": str(visit_id),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                print(f"FAILED {patient_id} visit{visit_id}: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        generator.util.write_json(OUTPUT_ROOT / "failures.json", {"failures": failures})
        return 4
    build_indexes(generator, results)
    print((OUTPUT_ROOT / "index.md").resolve(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
