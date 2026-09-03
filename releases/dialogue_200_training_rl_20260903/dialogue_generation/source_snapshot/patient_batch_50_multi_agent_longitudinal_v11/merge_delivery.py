from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(r"F:\Codex\2026-08-03\new-chat")
FIRST = ROOT / "work/patient_batch_50_multi_agent_longitudinal_v10_delivery_20260819"
SECOND = ROOT / "work/patient_batch_50_multi_agent_longitudinal_v11_outputs_20260819"
TARGET = ROOT / "work/patient_batch_100_multi_agent_longitudinal_delivery_20260819_final2"
ZIP_BASE = ROOT / "work/patient_batch_100_multi_agent_longitudinal_delivery_20260819_final2"
LEGACY_OVERLAY = ROOT / "work/patient_batch_50_multi_agent_longitudinal_v11_outputs_20260819/_legacy_english_patch/pt_40c811acce0d2b32"


def sha256_tree(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix().encode()
        h.update(rel + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest().upper()


def visit_count(patient_root: Path) -> int:
    return len(list(patient_root.glob("visit_*.final.json")))


def write_patient_index(patient_root: Path, patient_id: str, difficulty: str, count: int) -> None:
    lines = [f"# {patient_id}", "", f"Difficulty: `{difficulty}`  ", f"Visits: `{count}`", ""]
    for visit_id in range(1, count + 1):
        final = patient_root / f"visit_{visit_id}.final.json"
        value = json.loads(final.read_text(encoding="utf-8"))
        lines.append(
            f"- [Visit {visit_id}](visit_{visit_id}.md) — {len(value.get('pairs', []))} exchanges "
            f"([JSON](visit_{visit_id}.final.json))"
        )
    (patient_root / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if TARGET.exists():
        raise SystemExit(f"target already exists: {TARGET}")
    if not FIRST.is_dir() or not SECOND.is_dir():
        raise SystemExit("source delivery/output missing")
    TARGET.mkdir(parents=True)
    first_ids: list[str] = []
    second_ids: list[str] = []
    difficulties: dict[str, str] = {}

    for src in sorted(p for p in FIRST.iterdir() if p.is_dir()):
        dst = TARGET / src.name
        shutil.copytree(src, dst)
        first_ids.append(src.name)
        idx = (src / "index.md").read_text(encoding="utf-8")
        difficulties[src.name] = next((line.split("`")[1] for line in idx.splitlines() if line.startswith("Difficulty:")), "unknown")

    # Correct the three legacy Arabic visits in the first delivery without
    # rewriting any other first-batch artifact.
    if LEGACY_OVERLAY.is_dir() and (TARGET / "pt_40c811acce0d2b32").is_dir():
        for path in LEGACY_OVERLAY.iterdir():
            if path.name.startswith("visit_") and path.suffix in {".json", ".md"}:
                shutil.copy2(path, TARGET / "pt_40c811acce0d2b32" / path.name)

    for src in sorted(p for p in SECOND.iterdir() if p.is_dir() and p.name.startswith("pt_")):
        dst = TARGET / src.name
        dst.mkdir()
        visit_dirs = sorted(src.glob("visit_*"), key=lambda p: int(p.name.split("_")[1]))
        for visit_dir in visit_dirs:
            visit_id = int(visit_dir.name.split("_")[1])
            final = visit_dir / f"visit_{visit_id}.deep_v10.final.json"
            md = visit_dir / f"visit_{visit_id}.md"
            if not final.is_file() or not md.is_file():
                raise SystemExit(f"missing final/markdown: {src.name} visit {visit_id}")
            shutil.copy2(final, dst / f"visit_{visit_id}.final.json")
            shutil.copy2(md, dst / f"visit_{visit_id}.md")
        profile = json.loads((src / "mi_profile.frozen.json").read_text(encoding="utf-8"))
        difficulties[src.name] = str(profile.get("difficulty", "unknown"))
        second_ids.append(src.name)
        write_patient_index(dst, src.name, difficulties[src.name], len(visit_dirs))

    for patient_id in first_ids:
        p = TARGET / patient_id
        # Existing first-batch indexes are already delivery-safe; leave content byte-identical.
        if not (p / "index.md").is_file():
            write_patient_index(p, patient_id, difficulties[patient_id], visit_count(p))

    all_ids = first_ids + second_ids
    root_lines = [
        "# Patient Batch 100 — Longitudinal Visit Delivery",
        "",
        "This package combines the frozen first 50-person delivery with a second 50-person English-locked rephrase expansion.",
        "The second batch is rephrase-only from its archived Visit 1–6 source; it does not claim newly generated clinical facts.",
        "",
        f"Patients: `{len(all_ids)}`  ",
        f"First batch: `{len(first_ids)}`  ",
        f"Second batch: `{len(second_ids)}`",
        "",
    ]
    for patient_id in all_ids:
        root_lines.append(f"- [{patient_id}]({patient_id}/index.md) — `{difficulties[patient_id]}`")
    (TARGET / "index.md").write_text("\n".join(root_lines) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "chatthero.patient_batch100.delivery.v1",
        "patient_count": len(all_ids),
        "first_batch_patient_count": len(first_ids),
        "second_batch_patient_count": len(second_ids),
        "first_batch_source": FIRST.name,
        "second_batch_source": SECOND.name,
        "patients": [{"patient_id": pid, "difficulty": difficulties[pid], "visit_count": visit_count(TARGET / pid)} for pid in all_ids],
    }
    (TARGET / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tree = sha256_tree(TARGET)
    (TARGET / "manifest.json").write_text(json.dumps({**manifest, "artifact_tree_sha256": tree}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.make_archive(str(ZIP_BASE), "zip", root_dir=TARGET.parent, base_dir=TARGET.name)
    print(json.dumps({"target": str(TARGET), "patients": len(all_ids), "visits": sum(visit_count(TARGET / pid) for pid in all_ids), "tree_sha256": sha256_tree(TARGET), "zip": str(ZIP_BASE.with_suffix('.zip'))}))


if __name__ == "__main__":
    main()
