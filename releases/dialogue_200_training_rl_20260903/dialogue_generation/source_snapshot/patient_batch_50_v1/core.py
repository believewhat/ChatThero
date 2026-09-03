from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


LUNA_MODEL = "gpt-5.6-luna"
SOL_MODEL = "gpt-5.6-sol"
REASONING_EFFORT = "high"

CODE_LOCK_SCHEMA = "chatthero.patient_batch_50.code_lock.v1"
AUTHORITY_SCHEMA = "chatthero.patient_batch.patient_authority.v1"
ASSESSMENT_SCHEMA = "chatthero.patient_batch.assessment.v1"
COMPLETE_SCHEMA = "chatthero.patient_batch.luna_complete.v1"
MEMORY_SCHEMA = "chatthero.patient_batch.longitudinal_memory.v1"
FINAL_ARTIFACT_SCHEMA = "chatthero.patient_batch.final_artifact.v1"
MEMORY_ARTIFACT_SCHEMA = "chatthero.patient_batch.memory_artifact.v1"
COMMIT_SCHEMA = "chatthero.patient_batch.commit.v1"
CHAIN_SCHEMA = "chatthero.patient_batch.patient_chain.v1"

REQUIRED_LOCK_PATHS = {
    "core.py",
    "patient_runner.py",
    "scheduler.py",
    "run_batch_secure.ps1",
    "README.md",
    "test_batch.py",
    "patient_manifest.placeholder.json",
    "frozen_inputs/source_prompt_registry.json",
    "frozen_inputs/treatment_library.snapshot.json",
    "frozen_inputs/followup_skills.json",
    "frozen_inputs/visit1_clinical_skills.json",
    "diversity_audit.py",
    "test_diversity.py",
    "README.diversity_audit.md",
}


class PipelineError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha_json(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest().upper()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read JSON {path}: {exc}") from exc


def write_new(path: Path, value: Any) -> None:
    if path.exists():
        raise PipelineError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_text_new(path: Path, value: str) -> None:
    if path.exists():
        raise PipelineError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8", newline="\n")


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def iter_object_rows(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        return [row for row in value.values() if isinstance(row, dict)]
    return []


def unsigned(value: dict[str, Any], signature_key: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key != signature_key}


def verify_code_lock(root: Path, lock_path: Path) -> dict[str, Any]:
    lock = read_json(lock_path)
    if not isinstance(lock, dict) or lock.get("schema_version") != CODE_LOCK_SCHEMA:
        raise PipelineError("code lock schema mismatch")
    rows = lock.get("files")
    if not isinstance(rows, list) or not rows:
        raise PipelineError("code lock file list is missing")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise PipelineError("code lock row is malformed")
        relative = row.get("path")
        if not isinstance(relative, str) or not relative or relative in seen:
            raise PipelineError("code lock path is invalid or duplicated")
        seen.add(relative)
        target = (root / relative).resolve()
        if (
            not target.is_file()
            or target.stat().st_size != row.get("bytes")
            or sha_file(target) != str(row.get("sha256", "")).upper()
        ):
            raise PipelineError(f"code lock mismatch: {relative}")
    if not REQUIRED_LOCK_PATHS.issubset(seen):
        raise PipelineError(f"code lock omits required files: {sorted(REQUIRED_LOCK_PATHS - seen)}")
    return lock


def verify_file_is_code_locked(root: Path, lock: dict[str, Any], target: Path) -> None:
    resolved = target.resolve()
    for row in lock.get("files", []):
        if not isinstance(row, dict):
            continue
        relative = row.get("path")
        if isinstance(relative, str) and (root / relative).resolve() == resolved:
            if (
                resolved.is_file()
                and resolved.stat().st_size == row.get("bytes")
                and sha_file(resolved) == str(row.get("sha256", "")).upper()
            ):
                return
            break
    raise PipelineError(f"input is not covered by the active code lock: {resolved}")


def workspace_path(workspace_root: Path, raw: Any) -> Path:
    if not isinstance(raw, str) or not raw or Path(raw).is_absolute():
        raise PipelineError("input path must be non-empty and workspace-relative")
    workspace = workspace_root.resolve()
    target = (workspace / raw).resolve()
    try:
        target.relative_to(workspace)
    except ValueError as exc:
        raise PipelineError("input path escapes workspace") from exc
    return target


def verify_file_binding(workspace_root: Path, binding: Any) -> Path:
    if not isinstance(binding, dict) or set(binding) != {"path", "bytes", "sha256"}:
        raise PipelineError("file binding must contain path, bytes, and sha256")
    path = workspace_path(workspace_root, binding["path"])
    if (
        not path.is_file()
        or path.stat().st_size != binding["bytes"]
        or sha_file(path) != str(binding["sha256"]).upper()
    ):
        raise PipelineError(f"bound input identity mismatch: {path}")
    return path


def validate_authority(value: Any, *, patient_id: str, profile_id: str, target_visits: int) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != AUTHORITY_SCHEMA:
        raise PipelineError("patient authority schema mismatch")
    if value.get("patient_id") != patient_id or value.get("profile_id") != profile_id:
        raise PipelineError("patient authority identity mismatch")
    visits = value.get("visits")
    if not isinstance(visits, dict):
        raise PipelineError("patient authority visits must be an object")
    for visit_id in range(1, target_visits + 1):
        row = visits.get(str(visit_id))
        if not isinstance(row, dict) or row.get("visit_id") != visit_id:
            raise PipelineError(f"patient authority omits Visit {visit_id}")
    return value


def call_roles(target_visits: int) -> tuple[str, ...]:
    roles: list[str] = []
    for visit_id in range(1, target_visits + 1):
        roles.extend(
            [
                f"luna_assessment_v{visit_id}",
                f"luna_complete_v{visit_id}",
                f"sol_whole_visit_rephrase_v{visit_id}",
                f"luna_postfinal_memory_v{visit_id}",
            ]
        )
    return tuple(roles)


def call_log_rows(output: Path) -> list[dict[str, Any]]:
    path = output / "calls.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("row is not an object")
                rows.append(value)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise PipelineError(f"call log is unreadable: {exc}") from exc
    return rows


def append_call_row(output: Path, row: dict[str, Any]) -> None:
    path = output / "calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(row) + "\n")


def call_model(
    client: Any,
    *,
    output: Path,
    target_visits: int,
    expected_sequence: int,
    role: str,
    model: str,
    system: str,
    payload: dict[str, Any],
    parent_hashes: dict[str, Any],
) -> dict[str, Any]:
    rows = call_log_rows(output)
    sequence = len(rows) + 1
    roles = call_roles(target_visits)
    if sequence != expected_sequence or expected_sequence > len(roles) or role != roles[expected_sequence - 1]:
        raise PipelineError("model call order mismatch")
    expected_model = SOL_MODEL if role.startswith("sol_") else LUNA_MODEL
    if model != expected_model:
        raise PipelineError("model/role mismatch")
    started = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": canonical(payload)}],
        response_format={"type": "json_object"},
        reasoning_effort=REASONING_EFFORT,
    )
    raw = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    base = {
        "sequence": sequence,
        "role": role,
        "model": model,
        "reasoning_effort": REASONING_EFFORT,
        "request_sha256": sha_json({"system": system, "payload": payload}),
        "parent_hashes": parent_hashes,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "elapsed_seconds": round(time.time() - started, 3),
        "call_origin": "new_api_call",
    }
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        append_call_row(output, {**base, "response_sha256": sha_text(raw), "response_json_status": "invalid", "error": str(exc)})
        raise PipelineError(f"{role} returned unreadable JSON: {exc}") from exc
    if not isinstance(value, dict):
        append_call_row(output, {**base, "response_sha256": sha_json(value), "response_json_status": "non_object"})
        raise PipelineError(f"{role} returned non-object JSON")
    append_call_row(output, {**base, "response_sha256": sha_json(value), "response_json_status": "valid_object"})
    write_new(output / f"call_{sequence:03d}_{role}.json", value)
    return value


def validate_assessment(
    value: Any,
    *,
    patient_id: str,
    profile_id: str,
    visit_id: int,
    prior_final_content_sha256: str | None,
    prior_memory_content_sha256: str | None,
) -> list[str]:
    if not isinstance(value, dict):
        return ["assessment must be a JSON object"]
    errors: list[str] = []
    if value.get("schema_version") != ASSESSMENT_SCHEMA:
        errors.append("assessment schema mismatch")
    if value.get("patient_id") != patient_id or value.get("profile_id") != profile_id or value.get("visit_id") != visit_id:
        errors.append("assessment patient/profile/visit mismatch")
    if value.get("source_prior_final_sha256") != prior_final_content_sha256:
        errors.append("assessment prior-final hash mismatch")
    if value.get("source_memory_sha256") != prior_memory_content_sha256:
        errors.append("assessment prior-memory hash mismatch")
    return errors


def validate_complete(value: Any, *, patient_id: str, profile_id: str, visit_id: int) -> list[str]:
    if not isinstance(value, dict):
        return ["Luna complete must be a JSON object"]
    if (
        value.get("schema_version") != COMPLETE_SCHEMA
        or value.get("patient_id") != patient_id
        or value.get("profile_id") != profile_id
        or value.get("visit_id") != visit_id
    ):
        return ["Luna complete identity mismatch"]
    return []


def validate_sol(value: Any, *, patient_id: str, profile_id: str, visit_id: int) -> list[str]:
    if not isinstance(value, dict):
        return ["Sol response must be a JSON object"]
    if value.get("patient_id") != patient_id or value.get("profile_id") != profile_id or value.get("visit_id") != visit_id:
        return ["Sol identity mismatch"]
    return []


def validate_memory(
    value: Any,
    *,
    patient_id: str,
    profile_id: str,
    through_visit_id: int,
    source_final: dict[str, Any],
    parent_memory: dict[str, Any] | None,
) -> list[str]:
    if not isinstance(value, dict):
        return ["memory must be a JSON object"]
    errors: list[str] = []
    if value.get("schema_version") != MEMORY_SCHEMA:
        errors.append("memory schema mismatch")
    if (
        value.get("patient_id") != patient_id
        or value.get("profile_id") != profile_id
        or value.get("through_visit_id") != through_visit_id
    ):
        errors.append("memory patient/profile/visit mismatch")
    if value.get("source_final") != source_final:
        errors.append("memory source-final identity mismatch")
    if value.get("parent_memory") != parent_memory:
        errors.append("memory parent identity mismatch")
    return errors


def render_markdown(value: dict[str, Any]) -> str:
    lines = [f"# Visit {value.get('visit_id', '')}", ""]
    for index, pair in enumerate(iter_object_rows(value.get("pairs")), 1):
        lines.extend(
            [
                f"## Exchange {index}", "",
                f"**Doctor:** {pair.get('doctor', '')}", "",
                f"**Patient:** {pair.get('patient', '')}", "",
            ]
        )
    close = value.get("doctor_close")
    if isinstance(close, str):
        lines.extend(["## Close", "", f"**Doctor:** {close}", ""])
    return "\n".join(lines)


def final_identity(patient_id: str, profile_id: str, visit_id: int, content: dict[str, Any], commit_sha256: str) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "content_sha256": sha_json(content),
        "commit_sha256": commit_sha256,
    }


def memory_identity(patient_id: str, profile_id: str, visit_id: int, content: dict[str, Any], commit_sha256: str) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "profile_id": profile_id,
        "through_visit_id": visit_id,
        "content_sha256": sha_json(content),
        "commit_sha256": commit_sha256,
    }


def freeze_final(
    *,
    output: Path,
    patient_id: str,
    profile_id: str,
    visit_id: int,
    final: dict[str, Any],
    prior_final: dict[str, Any] | None,
    prior_memory: dict[str, Any] | None,
    assessment: dict[str, Any],
    luna_complete: dict[str, Any],
    sol_response: dict[str, Any],
    shared_hashes: dict[str, str],
    call_indices: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    unsigned_artifact = {
        "schema_version": FINAL_ARTIFACT_SCHEMA,
        "kind": "final_dialogue",
        "status": "frozen",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "prior_final": prior_final,
        "prior_memory": prior_memory,
        "assessment_sha256": sha_json(assessment),
        "luna_complete_sha256": sha_json(luna_complete),
        "sol_response_sha256": sha_json(sol_response),
        "shared_hashes": shared_hashes,
        "call_indices": call_indices,
        "content": final,
    }
    artifact = {**unsigned_artifact, "artifact_sha256": sha_json(unsigned_artifact)}
    artifact_path = output / f"visit_{visit_id}.sol_final.frozen.json"
    write_new(artifact_path, artifact)
    write_new(output / f"visit_{visit_id}.sol_final.json", final)
    write_text_new(output / f"visit_{visit_id}.sol_final.md", render_markdown(final))
    unsigned_commit = {
        "schema_version": COMMIT_SCHEMA,
        "kind": "final_dialogue",
        "status": "frozen",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "prior_final": prior_final,
        "prior_memory": prior_memory,
        "assessment_sha256": sha_json(assessment),
        "luna_complete_sha256": sha_json(luna_complete),
        "sol_response_sha256": sha_json(sol_response),
        "artifact_filename": artifact_path.name,
        "artifact_file_sha256": sha_file(artifact_path),
        "artifact_content_sha256": artifact["artifact_sha256"],
        "final_content_sha256": sha_json(final),
        "shared_hashes": shared_hashes,
        "call_indices": call_indices,
    }
    commit = {**unsigned_commit, "commit_sha256": sha_json(unsigned_commit)}
    write_new(output / f"visit_{visit_id}.sol_final.commit.json", commit)
    return artifact, commit


def freeze_memory(
    *,
    output: Path,
    patient_id: str,
    profile_id: str,
    visit_id: int,
    memory: dict[str, Any],
    source_final: dict[str, Any],
    parent_memory: dict[str, Any] | None,
    shared_hashes: dict[str, str],
    call_index: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    errors = validate_memory(
        memory,
        patient_id=patient_id,
        profile_id=profile_id,
        through_visit_id=visit_id,
        source_final=source_final,
        parent_memory=parent_memory,
    )
    if errors:
        raise PipelineError(f"cannot freeze memory: {errors}")
    write_new(output / f"visit_{visit_id}.memory.json", memory)
    unsigned_artifact = {
        "schema_version": MEMORY_ARTIFACT_SCHEMA,
        "kind": "cumulative_memory",
        "status": "frozen",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "through_visit_id": visit_id,
        "source_final": source_final,
        "parent_memory": parent_memory,
        "shared_hashes": shared_hashes,
        "call_index": call_index,
        "content": memory,
    }
    artifact = {**unsigned_artifact, "artifact_sha256": sha_json(unsigned_artifact)}
    artifact_path = output / f"visit_{visit_id}.memory.frozen.json"
    write_new(artifact_path, artifact)
    unsigned_commit = {
        "schema_version": COMMIT_SCHEMA,
        "kind": "cumulative_memory",
        "status": "frozen",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "visit_id": visit_id,
        "source_final": source_final,
        "parent_memory": parent_memory,
        "artifact_filename": artifact_path.name,
        "artifact_file_sha256": sha_file(artifact_path),
        "artifact_content_sha256": artifact["artifact_sha256"],
        "memory_content_sha256": sha_json(memory),
        "shared_hashes": shared_hashes,
        "call_index": call_index,
    }
    commit = {**unsigned_commit, "commit_sha256": sha_json(unsigned_commit)}
    write_new(output / f"visit_{visit_id}.memory.commit.json", commit)
    return artifact, commit


def load_completed_visit(
    output: Path,
    *,
    patient_id: str,
    profile_id: str,
    visit_id: int,
) -> tuple[dict[str, Any], tuple[dict[str, Any], dict[str, Any]], dict[str, Any], tuple[dict[str, Any], dict[str, Any]]]:
    final = read_json(output / f"visit_{visit_id}.sol_final.json")
    final_artifact = read_json(output / f"visit_{visit_id}.sol_final.frozen.json")
    final_commit = read_json(output / f"visit_{visit_id}.sol_final.commit.json")
    memory = read_json(output / f"visit_{visit_id}.memory.json")
    memory_artifact = read_json(output / f"visit_{visit_id}.memory.frozen.json")
    memory_commit = read_json(output / f"visit_{visit_id}.memory.commit.json")
    if (
        not isinstance(final, dict)
        or final.get("patient_id") != patient_id
        or final.get("profile_id") != profile_id
        or final.get("visit_id") != visit_id
        or final_artifact.get("schema_version") != FINAL_ARTIFACT_SCHEMA
        or final_artifact.get("patient_id") != patient_id
        or final_artifact.get("profile_id") != profile_id
        or final_artifact.get("visit_id") != visit_id
        or final_artifact.get("content") != final
        or final_commit.get("schema_version") != COMMIT_SCHEMA
        or final_commit.get("kind") != "final_dialogue"
        or final_commit.get("patient_id") != patient_id
        or final_commit.get("profile_id") != profile_id
        or final_commit.get("visit_id") != visit_id
        or final_artifact.get("artifact_sha256") != sha_json(unsigned(final_artifact, "artifact_sha256"))
        or final_commit.get("commit_sha256") != sha_json(unsigned(final_commit, "commit_sha256"))
        or final_commit.get("artifact_file_sha256") != sha_file(output / f"visit_{visit_id}.sol_final.frozen.json")
        or final_commit.get("final_content_sha256") != sha_json(final)
    ):
        raise PipelineError(f"Visit {visit_id} final checkpoint mismatch")
    source_final = final_identity(patient_id, profile_id, visit_id, final, final_commit["commit_sha256"])
    parent_memory = memory.get("parent_memory") if isinstance(memory, dict) else None
    errors = validate_memory(
        memory,
        patient_id=patient_id,
        profile_id=profile_id,
        through_visit_id=visit_id,
        source_final=source_final,
        parent_memory=parent_memory,
    )
    if (
        errors
        or memory_artifact.get("schema_version") != MEMORY_ARTIFACT_SCHEMA
        or memory_artifact.get("patient_id") != patient_id
        or memory_artifact.get("profile_id") != profile_id
        or memory_artifact.get("through_visit_id") != visit_id
        or memory_artifact.get("content") != memory
        or memory_commit.get("schema_version") != COMMIT_SCHEMA
        or memory_commit.get("kind") != "cumulative_memory"
        or memory_commit.get("patient_id") != patient_id
        or memory_commit.get("profile_id") != profile_id
        or memory_commit.get("visit_id") != visit_id
        or memory_commit.get("source_final") != source_final
        or memory_artifact.get("source_final") != source_final
        or memory_artifact.get("artifact_sha256") != sha_json(unsigned(memory_artifact, "artifact_sha256"))
        or memory_commit.get("commit_sha256") != sha_json(unsigned(memory_commit, "commit_sha256"))
        or memory_commit.get("artifact_file_sha256") != sha_file(output / f"visit_{visit_id}.memory.frozen.json")
        or memory_commit.get("memory_content_sha256") != sha_json(memory)
    ):
        raise PipelineError(f"Visit {visit_id} memory checkpoint mismatch")
    return final, (final_artifact, final_commit), memory, (memory_artifact, memory_commit)


def write_patient_chain(
    *,
    output: Path,
    patient_id: str,
    profile_id: str,
    target_visits: int,
    difficulty: str,
    authority_sha256: str,
    shared_hashes: dict[str, str],
) -> dict[str, Any]:
    rows = call_log_rows(output)
    expected = call_roles(target_visits)
    if tuple(row.get("role") for row in rows) != expected or len(rows) != target_visits * 4:
        raise PipelineError("patient call chain is incomplete")
    links: list[dict[str, Any]] = []
    for visit_id in range(1, target_visits + 1):
        final_commit = read_json(output / f"visit_{visit_id}.sol_final.commit.json")
        memory_commit = read_json(output / f"visit_{visit_id}.memory.commit.json")
        links.extend(
            [
                {"kind": "final", "visit_id": visit_id, "commit_sha256": final_commit["commit_sha256"]},
                {"kind": "memory", "visit_id": visit_id, "commit_sha256": memory_commit["commit_sha256"]},
            ]
        )
    unsigned_manifest = {
        "schema_version": CHAIN_SCHEMA,
        "status": "complete",
        "patient_id": patient_id,
        "profile_id": profile_id,
        "difficulty": difficulty,
        "target_visits": target_visits,
        "expected_model_calls": target_visits * 4,
        "authority_sha256": authority_sha256,
        "links": links,
        "calls": [
            {
                "sequence": row["sequence"],
                "role": row["role"],
                "model": row["model"],
                "request_sha256": row["request_sha256"],
                "response_sha256": row["response_sha256"],
            }
            for row in rows
        ],
        "shared_hashes": shared_hashes,
    }
    manifest = {**unsigned_manifest, "chain_sha256": sha_json(unsigned_manifest)}
    path = output / "patient_chain_manifest.json"
    if path.exists():
        existing = read_json(path)
        if existing != manifest:
            raise PipelineError("existing patient chain manifest differs")
        return existing
    write_new(path, manifest)
    return manifest


def make_client(api_key: str, timeout: float) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise PipelineError("openai package is unavailable") from exc
    return OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
