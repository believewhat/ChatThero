"""Read-only, post-hoc diversity audit for a completed patient batch.

The generator and scheduler do not import this module.  It reads only the batch
manifest plus frozen final-dialogue and cumulative-memory artifacts, then writes
descriptive JSON and Markdown reports.  Missing or incomplete patients are
reported; they are never repaired, retried, or used to block generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


REPORT_SCHEMA = "chatthero.patient_batch.diversity_report.v1"
FINAL_PATTERN = re.compile(r"visit_(\d+)\.sol_final\.frozen\.json$")
MEMORY_PATTERN = re.compile(r"visit_(\d+)\.memory\.frozen\.json$")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*|[\u3400-\u9fff]")
SPACE_PATTERN = re.compile(r"\s+")
NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")

PATIENT_LIST_KEYS = (
    "patients",
    "profiles",
    "patient_rows",
    "patient_manifests",
    "cohort",
    "items",
    "entries",
)
PATIENT_ID_KEYS = ("patient_id", "batch_patient_id", "case_id")
PROFILE_ID_KEYS = ("profile_id", "source_profile_id")
TARGET_VISIT_KEYS = ("target_visits", "visit_count", "num_visits", "planned_visit_count")
DIFFICULTY_KEYS = ("difficulty", "difficulty_level")

AXIS_ALIASES = {
    "readiness": "readiness",
    "readiness_level": "readiness",
    "readiness_stage": "readiness",
    "motivation": "readiness",
    "motivation_level": "readiness",
    "change_stage": "readiness",
    "stage_of_change": "readiness",
    "dependence": "dependence",
    "dependence_level": "dependence",
    "nicotine_dependence": "dependence",
    "nicotine_dependence_level": "dependence",
    "barrier": "barriers",
    "barriers": "barriers",
    "primary_barrier": "barriers",
    "cessation_barriers": "barriers",
    "resistance": "resistance",
    "resistance_style": "resistance",
    "resistance_type": "resistance",
    "communication_style": "communication_style",
    "patient_style": "communication_style",
    "prior_quit": "prior_quit_history",
    "prior_quit_attempt": "prior_quit_history",
    "prior_quit_history": "prior_quit_history",
    "quit_history": "prior_quit_history",
    "relapse_risk": "relapse_risk",
    "relapse_pattern": "relapse_risk",
    "support": "social_support",
    "social_support": "social_support",
    "support_level": "social_support",
    "work_context": "work_context",
    "living_context": "living_context",
    "living_situation": "living_context",
    "age_band": "age_band",
    "gender": "gender",
    "baseline_energy": "baseline_energy",
    "energy_baseline": "baseline_energy",
    "baseline_engagement": "baseline_engagement",
    "engagement_baseline": "baseline_engagement",
    "trajectory_type": "trajectory_type",
    "medication_attitude": "medication_attitude",
}
AXIS_CONTAINER_KEYS = {
    "axes",
    "profile_axes",
    "diversity_axes",
    "source_profile_axes",
    "profile_dimensions",
    "patient_features",
}
IGNORED_AXIS_KEYS = {
    "patient_id",
    "profile_id",
    "id",
    "path",
    "sha256",
    "bytes",
    "seed",
    "schema_version",
    "source",
    "source_path",
    "target_visits",
    "visit_count",
    "difficulty",
}

HESITATION_MARKERS = (
    "i don't know",
    "i do not know",
    "not sure",
    "maybe",
    "perhaps",
    "i guess",
    "hard to say",
    "can't tell",
    "cannot tell",
    "uncertain",
    "kind of",
    "sort of",
    "记不清",
    "不知道",
    "不确定",
    "说不清",
    "也许",
    "可能",
    "好像",
    "大概",
)
CORRECTION_MARKERS = (
    "actually",
    "to be clear",
    "not exactly",
    "that's not",
    "that is not",
    "i mean",
    "please don't say",
    "please do not say",
    "don't count that",
    "do not count that",
    "don't credit",
    "do not credit",
    "其实",
    "不是这样",
    "更准确",
    "准确地说",
    "别把",
    "不要说成",
    "不算",
)
OBJECTION_MARKERS = (
    "i don't want",
    "i do not want",
    "i won't",
    "i will not",
    "doesn't fit",
    "does not fit",
    "too much",
    "burdensome",
    "not acceptable",
    "rather not",
    "i reject",
    "我不想",
    "我不要",
    "不适合",
    "太麻烦",
    "负担",
    "不能接受",
    "不愿意",
)
LIMITED_ACCEPTANCE_MARKERS = (
    "only if",
    "with those limits",
    "with that limit",
    "as long as",
    "i could consider",
    "i can consider",
    "i can accept",
    "for now",
    "just once",
    "暂时",
    "只限",
    "只能",
    "前提是",
    "可以试一次",
    "可以考虑",
)
LOW_ENERGY_MARKERS = (
    "tired",
    "exhausted",
    "drained",
    "low energy",
    "no energy",
    "worn out",
    "fatigued",
    "太累",
    "疲惫",
    "没精力",
    "没有精力",
    "乏力",
)

MECHANISM_LEXICON: Mapping[str, tuple[str, ...]] = {
    "habit_or_routine": ("habit", "routine", "automatic", "sequence", "learned cue", "习惯", "自动"),
    "stimulus_or_access": ("access", "within reach", "immediate reach", "pack", "location", "place", "环境", "触手可及"),
    "urge_tolerance": ("urge", "craving", "ride out", "tolerat", "wave", "烟瘾", "渴求"),
    "emotion_regulation": ("emotion", "stress", "mood", "calm", "distress", "情绪", "压力"),
    "motivation_or_ambivalence": ("motivat", "ambival", "benefit and cost", "reason", "values", "direction", "动机", "矛盾"),
    "social_support": ("support", "partner", "friend", "family", "coworker", "ask someone", "支持", "家人", "朋友"),
    "problem_solving": ("problem solv", "barrier", "obstacle", "contingency", "if-then", "障碍", "问题解决"),
    "lapse_recovery": ("lapse", "relapse", "restart", "another cigarette", "same day", "复吸", "失误"),
    "behavioral_activation_or_reward": ("pleasant", "reward", "mastery", "activity", "enjoy", "奖励", "愉快活动"),
    "cognitive_reappraisal": ("thought", "belief", "evidence", "reframe", "meaning", "想法", "信念"),
    "mindful_awareness": ("mindful", "notice", "observe", "attention", "觉察", "观察"),
}

ACTIVITY_LEXICON: Mapping[str, tuple[str, ...]] = {
    "change_location": ("alternate place", "different place", "leave the usual", "move to", "换个地方", "离开"),
    "change_cigarette_access": ("move the pack", "beyond immediate reach", "change access", "close it", "香烟放远", "烟盒"),
    "hands_busy_activity": ("hands-busy", "fold", "dishes", "organizing", "手上做", "折叠", "洗碗"),
    "brief_delay_or_timer": ("minute", "delay", "wait", "timer", "分钟", "延迟", "等一等"),
    "conversation_or_support": ("conversation", "call", "text", "tell", "ask someone", "谈话", "打电话", "发消息"),
    "written_or_digital_note": ("write", "log", "record", "note", "phone", "写下", "记录"),
    "walking_or_movement": ("walk", "stretch", "exercise", "movement", "散步", "走动", "伸展"),
    "breathing_or_grounding": ("breath", "grounding", "five senses", "呼吸", "落地"),
    "urge_observation": ("observe the urge", "notice the urge", "urge wave", "觉察烟瘾", "观察冲动"),
    "implementation_intention": ("if-then", "when .* then", "cue", "fallback", "如果.*就"),
    "reward_or_pleasant_activity": ("reward", "pleasant", "enjoy", "treat", "奖励", "喜欢的活动"),
}

SETTING_LEXICON: Mapping[str, tuple[str, ...]] = {
    "home_morning": ("morning", "breakfast", "morning drink", "早晨", "早餐"),
    "home_evening": ("evening", "late evening", "at home", "晚上", "家里"),
    "meal_transition": ("after eating", "after food", "after meal", "饭后", "吃完"),
    "work": ("work", "shift", "break room", "office", "工作", "办公室"),
    "driving_or_travel": ("driv", "car", "commute", "travel", "开车", "通勤", "旅行"),
    "social": ("social", "party", "friend", "coworker", "聚会", "朋友", "同事"),
    "alcohol_related": ("alcohol", "drink at a bar", "beer", "wine", "酒", "酒吧"),
    "outdoors_or_public": ("outside", "outdoors", "public", "park", "户外", "公共"),
}

ENERGY_SCALE = {
    "very_low": 0.0,
    "depleted": 0.0,
    "exhausted": 0.0,
    "low": 1.0,
    "reduced": 1.0,
    "tired": 1.0,
    "variable": 1.5,
    "moderate": 2.0,
    "usual": 2.0,
    "steady": 2.0,
    "very_high": 4.0,
    "high": 3.0,
    "energized": 3.0,
    "guarded": 0.0,
    "hesitant": 1.0,
    "mixed": 2.0,
    "engaged": 3.0,
    "highly_engaged": 4.0,
    "很低": 0.0,
    "低": 1.0,
    "波动": 1.5,
    "中等": 2.0,
    "高": 3.0,
}


@dataclass(frozen=True)
class PatientSpec:
    patient_id: str
    profile_id: str
    difficulty: str
    target_visits: int
    raw: dict[str, Any]
    assignment_source: str = "manifest_row"
    controlled_random_component: float | None = None
    composite_difficulty_score: float | None = None


@dataclass(frozen=True)
class FrozenArtifact:
    patient_id: str
    profile_id: str
    visit_id: int
    path: Path
    content: dict[str, Any]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _first_nested(value: Any, keys: Sequence[str], *, max_depth: int = 3) -> Any:
    wanted = {key.lower() for key in keys}

    def visit(node: Any, depth: int) -> Any:
        if not isinstance(node, dict) or depth > max_depth:
            return None
        for key, item in node.items():
            if str(key).lower() in wanted and item is not None:
                return item
        for item in node.values():
            if isinstance(item, dict):
                found = visit(item, depth + 1)
                if found is not None:
                    return found
        return None

    return visit(value, 0)


def _looks_like_patient_row(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    keys = {str(key).lower() for key in row}
    return bool(keys.intersection(PATIENT_ID_KEYS + PROFILE_ID_KEYS)) and bool(
        keys.intersection(TARGET_VISIT_KEYS + DIFFICULTY_KEYS) or "visits" in keys
    )


def manifest_patient_rows(manifest: Any) -> list[dict[str, Any]]:
    if isinstance(manifest, list):
        return [dict(row) for row in manifest if isinstance(row, dict)]
    if not isinstance(manifest, dict):
        return []
    for key in PATIENT_LIST_KEYS:
        value = manifest.get(key)
        if isinstance(value, list):
            rows = [dict(row) for row in value if isinstance(row, dict)]
            if rows:
                return rows
        if isinstance(value, dict):
            rows: list[dict[str, Any]] = []
            for identity, row in value.items():
                if isinstance(row, dict):
                    copied = dict(row)
                    if not _first_nested(copied, PATIENT_ID_KEYS, max_depth=1):
                        copied["patient_id"] = str(identity)
                    rows.append(copied)
            if rows:
                return rows
    direct = [dict(row) for row in manifest.values() if _looks_like_patient_row(row)]
    if direct:
        return direct
    return [dict(manifest)] if _looks_like_patient_row(manifest) else []


def _unit_interval(seed: str, namespace: str) -> float:
    """Mirror the documented batch assignment hash without importing runtime code."""
    digest = hashlib.sha256(f"{seed}|{namespace}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _derived_assignment(manifest: Any, row: dict[str, Any], patient_id: str) -> dict[str, Any] | None:
    if not isinstance(manifest, dict):
        return None
    control = manifest.get("difficulty_control")
    seed = manifest.get("seed")
    features = row.get("profile_features")
    if not isinstance(control, dict) or not isinstance(seed, str) or not isinstance(features, dict):
        return None
    score = features.get("difficulty_score")
    required = (
        control.get("profile_weight"),
        control.get("random_weight"),
        control.get("easy_max"),
        control.get("medium_max"),
        control.get("hard_visit6_probability"),
    )
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in required):
        return None
    random_component = _unit_interval(seed, f"difficulty|{patient_id}")
    composite = float(control["profile_weight"]) * float(score) + float(control["random_weight"]) * random_component
    override = row.get("difficulty_override")
    if override in {"easy", "medium", "hard"}:
        difficulty = str(override)
    else:
        difficulty = (
            "easy"
            if composite < float(control["easy_max"])
            else "medium"
            if composite < float(control["medium_max"])
            else "hard"
        )
    visit_draw = None
    if difficulty == "easy":
        target_visits = 3
    elif difficulty == "medium":
        target_visits = 4
    else:
        visit_draw = _unit_interval(seed, f"hard_visits|{patient_id}")
        target_visits = 6 if visit_draw < float(control["hard_visit6_probability"]) else 5
    return {
        "difficulty": difficulty,
        "target_visits": target_visits,
        "controlled_random_component": random_component,
        "composite_difficulty_score": composite,
        "hard_visit_draw": visit_draw,
    }


def parse_manifest(path: Path) -> tuple[Any, list[PatientSpec], list[str]]:
    manifest = _json(path)
    rows = manifest_patient_rows(manifest)
    warnings: list[str] = []
    specs: list[PatientSpec] = []
    seen: Counter[str] = Counter()
    derived_count = 0
    for index, row in enumerate(rows, 1):
        patient_raw = _first_nested(row, PATIENT_ID_KEYS)
        profile_raw = _first_nested(row, PROFILE_ID_KEYS)
        patient_id = str(patient_raw or profile_raw or f"manifest_row_{index:03d}")
        profile_id = str(profile_raw or patient_raw or patient_id)
        explicit_difficulty = _first_nested(row, DIFFICULTY_KEYS)
        difficulty = str(explicit_difficulty or "unknown").strip().lower()
        target_visits = _as_int(_first_nested(row, TARGET_VISIT_KEYS))
        if target_visits is None:
            visits = _first_nested(row, ("visits", "visit_plan", "visit_trajectory"))
            if isinstance(visits, (dict, list)):
                target_visits = len(visits)
        derived = _derived_assignment(manifest, row, patient_id)
        assignment_source = "manifest_row"
        if difficulty not in {"easy", "medium", "hard"} and derived:
            difficulty = derived["difficulty"]
            assignment_source = "deterministic_manifest_control"
        if target_visits is None and derived:
            target_visits = derived["target_visits"]
            assignment_source = "deterministic_manifest_control"
        if assignment_source == "deterministic_manifest_control":
            derived_count += 1
        if target_visits is None:
            target_visits = {"easy": 3, "medium": 4, "hard": 5}.get(difficulty, 0)
            warnings.append(f"{patient_id}: target_visits inferred as {target_visits} from difficulty")
        seen[patient_id] += 1
        specs.append(
            PatientSpec(
                patient_id,
                profile_id,
                difficulty,
                target_visits,
                row,
                assignment_source,
                derived.get("controlled_random_component") if derived else None,
                derived.get("composite_difficulty_score") if derived else None,
            )
        )
    duplicates = sorted(key for key, count in seen.items() if count > 1)
    if duplicates:
        warnings.append(f"duplicate patient_id values in manifest: {duplicates}")
    if not specs:
        warnings.append("manifest contains no recognizable patient rows")
    if derived_count:
        warnings.append(
            f"difficulty/visit assignment independently reproduced from frozen manifest controls for {derived_count} patients"
        )
    return manifest, specs, warnings


def _artifact_identity(value: dict[str, Any], path: Path, visit_id: int) -> tuple[str, str]:
    content = value.get("content") if isinstance(value.get("content"), dict) else value
    patient_id = str(value.get("patient_id") or content.get("patient_id") or path.parent.name)
    profile_id = str(value.get("profile_id") or content.get("profile_id") or patient_id)
    return patient_id, profile_id


def discover_frozen_artifacts(
    output_dir: Path,
) -> tuple[dict[tuple[str, int], FrozenArtifact], dict[tuple[str, int], FrozenArtifact], list[dict[str, str]]]:
    finals: dict[tuple[str, int], FrozenArtifact] = {}
    memories: dict[tuple[str, int], FrozenArtifact] = {}
    issues: list[dict[str, str]] = []
    for kind, pattern, glob_pattern, destination in (
        ("final", FINAL_PATTERN, "visit_*.sol_final.frozen.json", finals),
        ("memory", MEMORY_PATTERN, "visit_*.memory.frozen.json", memories),
    ):
        for path in sorted(output_dir.rglob(glob_pattern)):
            match = pattern.search(path.name)
            if not match:
                continue
            visit_id = int(match.group(1))
            try:
                value = _json(path)
                if not isinstance(value, dict):
                    raise ValueError("artifact root is not an object")
                if value.get("status") != "frozen":
                    raise ValueError(f"artifact status is {value.get('status')!r}, not frozen")
                content = value.get("content")
                if not isinstance(content, dict):
                    raise ValueError("artifact has no object content")
                declared_visit = _as_int(value.get("visit_id"))
                if declared_visit is None:
                    declared_visit = _as_int(value.get("through_visit_id"))
                if declared_visit is None:
                    declared_visit = _as_int(content.get("visit_id"))
                if declared_visit is None:
                    declared_visit = _as_int(content.get("through_visit_id"))
                if declared_visit != visit_id:
                    raise ValueError(
                        f"artifact Visit identity {declared_visit!r} does not match filename Visit {visit_id}"
                    )
                patient_id, profile_id = _artifact_identity(value, path, visit_id)
                artifact = FrozenArtifact(patient_id, profile_id, visit_id, path, content)
                key = (patient_id, visit_id)
                if key in destination:
                    issues.append(
                        {
                            "kind": kind,
                            "path": str(path),
                            "problem": f"duplicate frozen artifact for {patient_id} Visit {visit_id}",
                        }
                    )
                    continue
                destination[key] = artifact
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                issues.append({"kind": kind, "path": str(path), "problem": str(exc)})
    return finals, memories, issues


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _normalized_text(text: str) -> str:
    lowered = NUMBER_PATTERN.sub("<n>", text.lower().replace("’", "'").replace("“", '"').replace("”", '"'))
    return SPACE_PATTERN.sub(" ", lowered).strip()


def _marker_hit(text: str, markers: Sequence[str]) -> bool:
    lowered = _normalized_text(text)
    return any(marker in lowered for marker in markers)


def _safe_rate(numerator: int | float, denominator: int | float) -> float | None:
    return round(float(numerator) / float(denominator), 6) if denominator else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return round(ordered[lower], 6)
    weight = index - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 6)


def numeric_summary(values: Sequence[int | float]) -> dict[str, Any]:
    cleaned = [float(value) for value in values]
    if not cleaned:
        return {"n": 0, "mean": None, "median": None, "stdev": None, "min": None, "max": None, "p90": None}
    return {
        "n": len(cleaned),
        "mean": round(statistics.fmean(cleaned), 6),
        "median": round(statistics.median(cleaned), 6),
        "stdev": round(statistics.pstdev(cleaned), 6),
        "min": round(min(cleaned), 6),
        "max": round(max(cleaned), 6),
        "p90": _percentile(cleaned, 0.9),
    }


def distribution_summary(counter: Counter[str]) -> dict[str, Any]:
    total = sum(counter.values())
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    if total:
        entropy = -sum((count / total) * math.log2(count / total) for _, count in ordered)
    else:
        entropy = 0.0
    unique = len(ordered)
    normalized_entropy = entropy / math.log2(unique) if unique > 1 else (0.0 if unique == 1 else None)
    return {
        "total_observations": total,
        "unique_values": unique,
        "counts": {key: value for key, value in ordered},
        "top_1_share": round(ordered[0][1] / total, 6) if total else None,
        "shannon_entropy_bits": round(entropy, 6),
        "normalized_entropy": round(normalized_entropy, 6) if normalized_entropy is not None else None,
    }


def _scalar_values(value: Any) -> list[str]:
    if isinstance(value, (str, int, float, bool)) and not isinstance(value, type(None)):
        text = str(value).strip()
        return [text] if text else []
    if isinstance(value, list):
        result: list[str] = []
        for item in value:
            result.extend(_scalar_values(item))
        return result
    return []


def _flatten_axis_container(value: Any, prefix: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key).strip().lower()
            path = f"{prefix}.{key_text}" if prefix else key_text
            if key_text in IGNORED_AXIS_KEYS or key_text.endswith("sha256"):
                continue
            if isinstance(item, dict):
                yield from _flatten_axis_container(item, path)
            else:
                for scalar in _scalar_values(item):
                    if len(scalar) <= 160:
                        yield path, scalar


def extract_profile_axes(spec: PatientSpec) -> dict[str, list[str]]:
    result: defaultdict[str, list[str]] = defaultdict(list)
    raw = spec.raw
    for key, value in raw.items():
        lowered = str(key).lower()
        if lowered in AXIS_CONTAINER_KEYS:
            for path, scalar in _flatten_axis_container(value):
                leaf = path.rsplit(".", 1)[-1]
                result[AXIS_ALIASES.get(leaf, leaf)].append(scalar)
        elif lowered in AXIS_ALIASES:
            result[AXIS_ALIASES[lowered]].extend(_scalar_values(value))
    for parent_key in ("profile", "source_profile", "patient_profile"):
        parent = raw.get(parent_key)
        if isinstance(parent, dict):
            for path, scalar in _flatten_axis_container(parent):
                leaf = path.rsplit(".", 1)[-1]
                if leaf in AXIS_ALIASES:
                    result[AXIS_ALIASES[leaf]].append(scalar)
    return {key: sorted(set(values)) for key, values in result.items() if values}


def extract_axis_provenance(spec: PatientSpec) -> dict[str, list[str]]:
    raw = spec.raw.get("axis_provenance")
    if not isinstance(raw, dict):
        return {}
    result: defaultdict[str, list[str]] = defaultdict(list)
    for key, value in raw.items():
        lowered = str(key).lower()
        axis = AXIS_ALIASES.get(lowered, lowered)
        result[axis].extend(_scalar_values(value))
    return {key: sorted(set(values)) for key, values in result.items() if values}


def profile_axis_report(specs: Sequence[PatientSpec]) -> dict[str, Any]:
    counters: defaultdict[str, Counter[str]] = defaultdict(Counter)
    provenance_counters: defaultdict[str, Counter[str]] = defaultdict(Counter)
    patient_coverage: Counter[str] = Counter()
    for spec in specs:
        axes = extract_profile_axes(spec)
        provenance = extract_axis_provenance(spec)
        for axis, values in axes.items():
            patient_coverage[axis] += 1
            counters[axis].update(_normalized_text(value) for value in values)
            provenance_counters[axis].update(_normalized_text(value) for value in provenance.get(axis, []))
    return {
        axis: {
            "patients_observed": patient_coverage[axis],
            "patient_coverage_rate": _safe_rate(patient_coverage[axis], len(specs)),
            "provenance": distribution_summary(provenance_counters[axis]),
            **distribution_summary(counter),
        }
        for axis, counter in sorted(counters.items())
    }


def _visit_rows(raw: dict[str, Any]) -> dict[int, Any]:
    candidates: list[Any] = []
    for key in (
        "visits",
        "visit_plan",
        "visit_trajectory",
        "visit_state_trajectory",
        "trajectory",
        "planned_visits",
    ):
        value = _first_nested(raw, (key,), max_depth=2)
        if value is not None:
            candidates.append(value)
    result: dict[int, Any] = {}
    for candidate in candidates:
        if isinstance(candidate, dict):
            for key, value in candidate.items():
                visit_id = _as_int(key)
                if visit_id is None and isinstance(value, dict):
                    visit_id = _as_int(_first_nested(value, ("visit_id",), max_depth=1))
                if visit_id is not None:
                    result.setdefault(visit_id, value)
        elif isinstance(candidate, list):
            for index, value in enumerate(candidate, 1):
                visit_id = _as_int(_first_nested(value, ("visit_id",), max_depth=1)) if isinstance(value, dict) else None
                result.setdefault(visit_id or index, value)
    for key in ("energy_trajectory", "patient_energy_trajectory", "engagement_trajectory"):
        value = _first_nested(raw, (key,), max_depth=2)
        if isinstance(value, list):
            label = "engagement" if "engagement" in key else "energy"
            for index, item in enumerate(value, 1):
                if isinstance(result.get(index), dict):
                    result[index] = {**result[index], label: item}
                elif index not in result:
                    result[index] = {label: item}
    return result


def _find_labeled_scalars(value: Any, labels: Sequence[str]) -> list[str]:
    wanted = {label.lower() for label in labels}
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, item in node.items():
                if str(key).lower() in wanted:
                    found.extend(_scalar_values(item))
                if isinstance(item, (dict, list)):
                    walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return found


def _normalize_level(value: str) -> str:
    text = _normalized_text(value).replace(" ", "_")
    if text in ENERGY_SCALE:
        return text
    for label in sorted(ENERGY_SCALE, key=len, reverse=True):
        if label in text:
            return label
    return text[:80]


def _trajectory_shape(levels: Sequence[str]) -> str:
    numbers = [ENERGY_SCALE.get(_normalize_level(level)) for level in levels]
    if len(numbers) < 2 or any(value is None for value in numbers):
        return "insufficient_or_unmapped"
    numeric = [float(value) for value in numbers if value is not None]
    differences = [right - left for left, right in zip(numeric, numeric[1:])]
    nonzero = [value for value in differences if abs(value) > 1e-9]
    if not nonzero:
        return "stable"
    signs = {1 if value > 0 else -1 for value in nonzero}
    if signs == {1}:
        return "improving"
    if signs == {-1}:
        return "declining"
    return "oscillating"


def structured_energy_engagement_report(
    specs: Sequence[PatientSpec], memories: Mapping[tuple[str, int], FrozenArtifact]
) -> dict[str, Any]:
    energy_levels: Counter[str] = Counter()
    engagement_levels: Counter[str] = Counter()
    baseline_energy: Counter[str] = Counter()
    baseline_engagement: Counter[str] = Counter()
    energy_shapes: Counter[str] = Counter()
    engagement_shapes: Counter[str] = Counter()
    patient_rows: list[dict[str, Any]] = []
    for spec in specs:
        manifest_visits = _visit_rows(spec.raw)
        energy: list[str] = []
        engagement: list[str] = []
        per_visit: list[dict[str, Any]] = []
        for visit_id in range(1, spec.target_visits + 1):
            source = manifest_visits.get(visit_id)
            energy_values = _find_labeled_scalars(
                source,
                ("energy_label", "energy", "patient_energy", "energy_level", "presenting_energy"),
            ) if source is not None else []
            engagement_values = _find_labeled_scalars(
                source,
                ("engagement_label", "engagement", "patient_engagement", "engagement_level", "participation"),
            ) if source is not None else []
            memory = memories.get((spec.patient_id, visit_id))
            if not energy_values and memory:
                energy_values = _find_labeled_scalars(
                    memory.content,
                    ("energy_label", "energy", "patient_energy", "energy_level", "presenting_energy"),
                )
            if not engagement_values and memory:
                engagement_values = _find_labeled_scalars(
                    memory.content,
                    ("engagement_label", "engagement", "patient_engagement", "engagement_level", "participation"),
                )
            energy_value = _normalize_level(energy_values[0]) if energy_values else None
            engagement_value = _normalize_level(engagement_values[0]) if engagement_values else None
            if energy_value:
                energy.append(energy_value)
                energy_levels[energy_value] += 1
            if engagement_value:
                engagement.append(engagement_value)
                engagement_levels[engagement_value] += 1
            per_visit.append({"visit_id": visit_id, "energy": energy_value, "engagement": engagement_value})
        raw_baseline_energy = _first_nested(spec.raw, ("baseline_energy", "energy_baseline"))
        raw_baseline_engagement = _first_nested(spec.raw, ("baseline_engagement", "engagement_baseline"))
        if isinstance(raw_baseline_energy, dict):
            raw_baseline_energy = next(
                (raw_baseline_energy[key] for key in ("label", "energy_label", "score") if key in raw_baseline_energy),
                None,
            )
        if isinstance(raw_baseline_engagement, dict):
            raw_baseline_engagement = next(
                (
                    raw_baseline_engagement[key]
                    for key in ("label", "engagement_label", "score")
                    if key in raw_baseline_engagement
                ),
                None,
            )
        baseline_energy_value = (
            _normalize_level(str(raw_baseline_energy))
            if raw_baseline_energy is not None
            else (energy[0] if energy else None)
        )
        baseline_engagement_value = (
            _normalize_level(str(raw_baseline_engagement))
            if raw_baseline_engagement is not None
            else (engagement[0] if engagement else None)
        )
        if baseline_energy_value:
            baseline_energy[baseline_energy_value] += 1
        if baseline_engagement_value:
            baseline_engagement[baseline_engagement_value] += 1
        energy_shape = _trajectory_shape(energy)
        engagement_shape = _trajectory_shape(engagement)
        energy_shapes[energy_shape] += 1
        engagement_shapes[engagement_shape] += 1
        patient_rows.append(
            {
                "patient_id": spec.patient_id,
                "baseline_energy": baseline_energy_value,
                "baseline_engagement": baseline_engagement_value,
                "energy_shape": energy_shape,
                "engagement_shape": engagement_shape,
                "visits": per_visit,
            }
        )
    total_expected_visits = sum(spec.target_visits for spec in specs)
    return {
        "source_precedence": "manifest visit fields, then frozen memory fields",
        "baseline_energy": distribution_summary(baseline_energy),
        "baseline_engagement": distribution_summary(baseline_engagement),
        "visit_energy": {
            "coverage_rate": _safe_rate(sum(energy_levels.values()), total_expected_visits),
            **distribution_summary(energy_levels),
        },
        "visit_engagement": {
            "coverage_rate": _safe_rate(sum(engagement_levels.values()), total_expected_visits),
            **distribution_summary(engagement_levels),
        },
        "energy_trajectory_shapes": distribution_summary(energy_shapes),
        "engagement_trajectory_shapes": distribution_summary(engagement_shapes),
        "patients": patient_rows,
    }


def _pairs(content: dict[str, Any]) -> list[dict[str, str]]:
    raw = content.get("pairs")
    values: Iterable[Any]
    if isinstance(raw, list):
        values = raw
    elif isinstance(raw, dict):
        values = raw.values()
    else:
        values = []
    result: list[dict[str, str]] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        doctor = item.get("doctor")
        patient = item.get("patient")
        result.append(
            {
                "doctor": doctor if isinstance(doctor, str) else "",
                "patient": patient if isinstance(patient, str) else "",
            }
        )
    return result


def dialogue_metrics(finals: Mapping[tuple[str, int], FrozenArtifact]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    doctor_lengths: list[int] = []
    patient_lengths: list[int] = []
    hesitation = correction = objection = limited = low_energy = empty_patient = 0
    patient_turns = 0
    visit_rows: list[dict[str, Any]] = []
    per_patient_words: defaultdict[str, list[int]] = defaultdict(list)
    for key in sorted(finals):
        artifact = finals[key]
        local_doctor: list[int] = []
        local_patient: list[int] = []
        local_counts = Counter()
        for pair in _pairs(artifact.content):
            doctor_count = len(_tokens(pair["doctor"]))
            patient_count = len(_tokens(pair["patient"]))
            local_doctor.append(doctor_count)
            local_patient.append(patient_count)
            doctor_lengths.append(doctor_count)
            patient_lengths.append(patient_count)
            per_patient_words[artifact.patient_id].append(patient_count)
            patient_turns += 1
            if not pair["patient"].strip():
                empty_patient += 1
                local_counts["empty_patient"] += 1
            for name, markers in (
                ("hesitation", HESITATION_MARKERS),
                ("correction", CORRECTION_MARKERS),
                ("objection", OBJECTION_MARKERS),
                ("limited_acceptance", LIMITED_ACCEPTANCE_MARKERS),
                ("low_energy", LOW_ENERGY_MARKERS),
            ):
                if _marker_hit(pair["patient"], markers):
                    local_counts[name] += 1
        hesitation += local_counts["hesitation"]
        correction += local_counts["correction"]
        objection += local_counts["objection"]
        limited += local_counts["limited_acceptance"]
        low_energy += local_counts["low_energy"]
        visit_rows.append(
            {
                "patient_id": artifact.patient_id,
                "visit_id": artifact.visit_id,
                "exchange_count": len(local_patient),
                "doctor_words": numeric_summary(local_doctor),
                "patient_words": numeric_summary(local_patient),
                "hesitation_rate": _safe_rate(local_counts["hesitation"], len(local_patient)),
                "correction_rate": _safe_rate(local_counts["correction"], len(local_patient)),
                "objection_rate": _safe_rate(local_counts["objection"], len(local_patient)),
                "limited_acceptance_rate": _safe_rate(local_counts["limited_acceptance"], len(local_patient)),
                "low_energy_marker_rate": _safe_rate(local_counts["low_energy"], len(local_patient)),
                "empty_patient_turns": local_counts["empty_patient"],
            }
        )
    patient_medians = [statistics.median(values) for values in per_patient_words.values() if values]
    return (
        {
            "completed_visit_count": len(finals),
            "patient_turn_count": patient_turns,
            "doctor_response_words": numeric_summary(doctor_lengths),
            "patient_response_words": numeric_summary(patient_lengths),
            "per_patient_median_response_words": numeric_summary(patient_medians),
            "hesitation_turns": hesitation,
            "hesitation_rate": _safe_rate(hesitation, patient_turns),
            "correction_turns": correction,
            "correction_rate": _safe_rate(correction, patient_turns),
            "objection_turns": objection,
            "objection_rate": _safe_rate(objection, patient_turns),
            "limited_acceptance_turns": limited,
            "limited_acceptance_rate": _safe_rate(limited, patient_turns),
            "low_energy_marker_turns": low_energy,
            "low_energy_marker_rate": _safe_rate(low_energy, patient_turns),
            "empty_patient_turns": empty_patient,
            "empty_patient_turn_rate": _safe_rate(empty_patient, patient_turns),
        },
        visit_rows,
    )


def _find_plan_lists(value: Any) -> list[list[dict[str, Any]]]:
    found: list[list[dict[str, Any]]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, item in node.items():
                if str(key).lower() in {"plans", "treatment_plans", "clinical_plans"} and isinstance(item, (list, dict)):
                    if isinstance(item, list):
                        rows = [dict(row) for row in item if isinstance(row, dict)]
                    else:
                        rows = []
                        for identity, row in item.items():
                            if isinstance(row, dict):
                                copied = dict(row)
                                copied.setdefault("plan_id", str(identity))
                                rows.append(copied)
                    if rows:
                        found.append(rows)
                elif isinstance(item, (dict, list)):
                    walk(item)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    walk(item)

    walk(value)
    return found


def _text_blob(value: Any) -> str:
    pieces: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            pieces.append(node)
        elif isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return " ".join(pieces)


def _lexicon_tags(text: str, lexicon: Mapping[str, Sequence[str]]) -> set[str]:
    lowered = _normalized_text(text)
    tags: set[str] = set()
    for tag, markers in lexicon.items():
        for marker in markers:
            if ".*" in marker:
                if re.search(marker, lowered):
                    tags.add(tag)
                    break
            elif marker in lowered:
                tags.add(tag)
                break
    return tags


def _first_scalar(row: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = row.get(key)
        scalars = _scalar_values(value)
        if scalars:
            return scalars[0]
    return None


def treatment_report(
    specs: Sequence[PatientSpec], memories: Mapping[tuple[str, int], FrozenArtifact]
) -> dict[str, Any]:
    categories: Counter[str] = Counter()
    mechanism_tags: Counter[str] = Counter()
    activity_tags: Counter[str] = Counter()
    setting_tags: Counter[str] = Counter()
    current_statuses: Counter[str] = Counter()
    version_statuses: Counter[str] = Counter()
    outcome_statuses: Counter[str] = Counter()
    activity_signatures: Counter[str] = Counter()
    category_sets: Counter[str] = Counter()
    patients_with_plans = 0
    total_plans = 0
    per_patient: list[dict[str, Any]] = []
    for spec in specs:
        completed = [key for key in memories if key[0] == spec.patient_id]
        latest = memories[max(completed, key=lambda key: key[1])] if completed else None
        plan_rows: list[dict[str, Any]] = []
        if latest:
            lists = _find_plan_lists(latest.content)
            if lists:
                plan_rows = lists[0]
        seen_plan_keys: set[str] = set()
        patient_categories: set[str] = set()
        patient_plan_count = 0
        for index, plan in enumerate(plan_rows, 1):
            plan_key = _first_scalar(plan, ("plan_id", "treatment_plan_id", "id")) or f"plan_{index}"
            if plan_key in seen_plan_keys:
                continue
            seen_plan_keys.add(plan_key)
            patient_plan_count += 1
            total_plans += 1
            category = _first_scalar(plan, ("category_id", "treatment_category", "category", "modality"))
            if category:
                normalized_category = _normalized_text(category)
                categories[normalized_category] += 1
                patient_categories.add(normalized_category)
            current_status = _first_scalar(plan, ("current_clinical_status", "plan_status", "current_status", "status"))
            if current_status:
                current_statuses[_normalized_text(current_status)] += 1
            text = _text_blob(plan)
            local_mechanisms = _lexicon_tags(text, MECHANISM_LEXICON)
            local_activities = _lexicon_tags(text, ACTIVITY_LEXICON)
            local_settings = _lexicon_tags(text, SETTING_LEXICON)
            mechanism_tags.update(local_mechanisms)
            activity_tags.update(local_activities)
            setting_tags.update(local_settings)
            versions = plan.get("versions")
            if isinstance(versions, (list, dict)):
                version_rows = versions if isinstance(versions, list) else versions.values()
                for version in version_rows:
                    if not isinstance(version, dict):
                        continue
                    decision_status = _first_scalar(version, ("decision_status", "plan_status", "status"))
                    if decision_status:
                        version_statuses[_normalized_text(decision_status)] += 1
                    agreed = version.get("exact_agreed_plan")
                    if isinstance(agreed, dict):
                        steps = agreed.get("ordered_steps")
                        materials = agreed.get("materials")
                        activity_text = _normalized_text(_text_blob({"steps": steps, "materials": materials}))
                        if activity_text:
                            signature = hashlib.sha256(activity_text.encode("utf-8")).hexdigest()[:16]
                            activity_signatures[signature] += 1
                    outcomes = version.get("outcomes")
                    if isinstance(outcomes, (list, dict)):
                        outcome_rows = outcomes if isinstance(outcomes, list) else outcomes.values()
                        for outcome in outcome_rows:
                            if isinstance(outcome, dict):
                                status = _first_scalar(outcome, ("status_after_review", "outcome_status", "status"))
                                if status:
                                    outcome_statuses[_normalized_text(status)] += 1
        if patient_plan_count:
            patients_with_plans += 1
        set_label = " + ".join(sorted(patient_categories)) if patient_categories else "<no_structured_category>"
        category_sets[set_label] += 1
        per_patient.append(
            {
                "patient_id": spec.patient_id,
                "latest_memory_visit": latest.visit_id if latest else None,
                "plan_count": patient_plan_count,
                "category_set": sorted(patient_categories),
            }
        )
    signature_total = sum(activity_signatures.values())
    return {
        "snapshot_rule": "latest completed frozen cumulative memory per manifest patient",
        "patients_with_structured_plans": patients_with_plans,
        "patient_plan_coverage_rate": _safe_rate(patients_with_plans, len(specs)),
        "total_distinct_plans_in_latest_snapshots": total_plans,
        "categories": distribution_summary(categories),
        "patient_category_sets": distribution_summary(category_sets),
        "mechanism_tags": distribution_summary(mechanism_tags),
        "activity_tags": distribution_summary(activity_tags),
        "setting_tags": distribution_summary(setting_tags),
        "current_plan_status": distribution_summary(current_statuses),
        "version_decision_status": distribution_summary(version_statuses),
        "reviewed_outcome_status": distribution_summary(outcome_statuses),
        "activity_signatures": {
            "total_versions_with_activity": signature_total,
            "unique_signatures": len(activity_signatures),
            "unique_rate": _safe_rate(len(activity_signatures), signature_total),
            "most_reused_count": max(activity_signatures.values(), default=0),
            "most_reused_share": _safe_rate(max(activity_signatures.values(), default=0), signature_total),
        },
        "patients": per_patient,
    }


def _smoking_text_and_count(content: dict[str, Any]) -> tuple[str, float | None]:
    candidates: list[Any] = []
    for key in ("current_smoking_state", "smoking_state", "current_smoking_status", "interval_smoking"):
        value = _first_nested(content, (key,), max_depth=5)
        if value is not None:
            candidates.append(value)
    count: float | None = None
    for value in candidates:
        number = _first_nested(value, ("interval_cigarettes", "cigarette_count", "cigarettes"), max_depth=3) if isinstance(value, dict) else None
        if isinstance(number, (int, float)) and not isinstance(number, bool):
            count = float(number)
            break
    return _normalized_text(_text_blob(candidates)), count


def classify_smoking_state(memory: FrozenArtifact | None, final: FrozenArtifact | None) -> str:
    text = ""
    count: float | None = None
    if memory:
        text, count = _smoking_text_and_count(memory.content)
    if not text and final:
        text = _normalized_text(" ".join(pair["patient"] for pair in _pairs(final.content)))
    if not text and count is None:
        return "missing"
    return_matches = list(
        re.finditer(r"return(?:ed)? to (?:the )?(?:old|former|regular|usual) pattern", text)
    )
    positive_return = any(
        not re.search(r"(?:not|no|without|hasn't|has not|didn't|did not)(?:\s+\w+){0,3}\s*$", text[max(0, match.start() - 45) : match.start()])
        for match in return_matches
    )
    if positive_return or "full relapse" in text or "regular smoking resumed" in text:
        return "relapse_regular_pattern"
    if count is not None:
        if count == 0:
            return "abstinent"
        if count > 0:
            if "still smoking" in text or "ongoing smoking" in text or "continues to smoke" in text:
                return "ongoing_smoking"
            return "lapse_without_full_relapse"
    if "lapse" in text or "smoked one" in text or "smoked two" in text or "smoked three" in text:
        return "lapse_without_full_relapse"
    if any(marker in text for marker in ("ongoing smoking", "still smoking", "continues to smoke", "daily smoking")):
        return "ongoing_smoking"
    if any(marker in text for marker in ("abstinent", "smoke-free", "smoke free", "no cigarette", "has not smoked", "haven't smoked")):
        return "abstinent"
    return "mixed_or_unclear"


def smoking_trajectory_report(
    specs: Sequence[PatientSpec],
    finals: Mapping[tuple[str, int], FrozenArtifact],
    memories: Mapping[tuple[str, int], FrozenArtifact],
) -> dict[str, Any]:
    states: Counter[str] = Counter()
    trajectories: Counter[str] = Counter()
    per_patient: list[dict[str, Any]] = []
    for spec in specs:
        visit_states: list[str] = []
        for visit_id in range(1, spec.target_visits + 1):
            state = classify_smoking_state(memories.get((spec.patient_id, visit_id)), finals.get((spec.patient_id, visit_id)))
            visit_states.append(state)
            states[state] += 1
        signature = " -> ".join(visit_states)
        trajectories[signature] += 1
        per_patient.append({"patient_id": spec.patient_id, "states": visit_states, "trajectory": signature})
    return {
        "visit_states": distribution_summary(states),
        "patient_trajectory_signatures": distribution_summary(trajectories),
        "patients": per_patient,
    }


def _transcript_text(artifact: FrozenArtifact) -> str:
    segments: list[str] = []
    for pair in _pairs(artifact.content):
        segments.extend((f"doctor {pair['doctor']}", f"patient {pair['patient']}"))
    close = artifact.content.get("doctor_close")
    if isinstance(close, str):
        segments.append(f"doctor {close}")
    return _normalized_text(" ".join(segments))


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = _tokens(text)
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)}


def _jaccard(left: set[Any], right: set[Any]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _cross_patient_repetitions(rows: Sequence[tuple[str, str]], *, minimum_tokens: int = 4, limit: int = 30) -> list[dict[str, Any]]:
    patients: defaultdict[str, set[str]] = defaultdict(set)
    total: Counter[str] = Counter()
    display: dict[str, str] = {}
    for patient_id, text in rows:
        normalized = _normalized_text(text)
        if len(_tokens(normalized)) < minimum_tokens:
            continue
        patients[normalized].add(patient_id)
        total[normalized] += 1
        display.setdefault(normalized, text.strip())
    repeated = [key for key, patient_ids in patients.items() if len(patient_ids) >= 2]
    repeated.sort(key=lambda key: (-len(patients[key]), -total[key], key))
    return [
        {
            "text": display[key][:500],
            "patient_count": len(patients[key]),
            "occurrence_count": total[key],
        }
        for key in repeated[:limit]
    ]


def _looks_like_question(text: str) -> bool:
    if "?" in text or "？" in text:
        return True
    tokens = _tokens(text)
    return bool(tokens) and tokens[0] in {
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "do",
        "does",
        "did",
        "is",
        "are",
        "was",
        "were",
        "can",
        "could",
        "would",
        "will",
        "have",
        "has",
    }


def language_similarity_report(
    finals: Mapping[tuple[str, int], FrozenArtifact], *, shingle_n: int, threshold: float
) -> dict[str, Any]:
    documents: list[tuple[FrozenArtifact, str, set[tuple[str, ...]]]] = []
    doctor_turns: list[tuple[str, str]] = []
    doctor_questions: list[tuple[str, str]] = []
    doctor_openings: list[tuple[str, str]] = []
    patient_responses: list[tuple[str, str]] = []
    patient_openings: list[tuple[str, str]] = []
    exact_hashes: defaultdict[str, list[FrozenArtifact]] = defaultdict(list)
    for key in sorted(finals):
        artifact = finals[key]
        text = _transcript_text(artifact)
        documents.append((artifact, text, _shingles(text, shingle_n)))
        exact_hashes[hashlib.sha256(text.encode("utf-8")).hexdigest()].append(artifact)
        for pair in _pairs(artifact.content):
            doctor = pair["doctor"].strip()
            patient = pair["patient"].strip()
            if doctor:
                doctor_turns.append((artifact.patient_id, doctor))
                if _looks_like_question(doctor):
                    doctor_questions.append((artifact.patient_id, doctor))
                opening = " ".join(_tokens(doctor)[:6])
                if opening:
                    doctor_openings.append((artifact.patient_id, opening))
            if patient:
                patient_responses.append((artifact.patient_id, patient))
                opening = " ".join(_tokens(patient)[:6])
                if opening:
                    patient_openings.append((artifact.patient_id, opening))
    similarities: list[float] = []
    near_pairs: list[dict[str, Any]] = []
    for left_index, (left, _, left_shingles) in enumerate(documents):
        for right, _, right_shingles in documents[left_index + 1 :]:
            if left.patient_id == right.patient_id:
                continue
            score = _jaccard(left_shingles, right_shingles)
            similarities.append(score)
            if score >= threshold:
                near_pairs.append(
                    {
                        "left": {"patient_id": left.patient_id, "visit_id": left.visit_id},
                        "right": {"patient_id": right.patient_id, "visit_id": right.visit_id},
                        "jaccard": round(score, 6),
                    }
                )
    near_pairs.sort(key=lambda row: (-row["jaccard"], row["left"]["patient_id"], row["right"]["patient_id"]))
    exact_groups = []
    for digest, artifacts in exact_hashes.items():
        patient_ids = {artifact.patient_id for artifact in artifacts}
        if len(patient_ids) >= 2:
            exact_groups.append(
                {
                    "sha256": digest,
                    "documents": [
                        {"patient_id": artifact.patient_id, "visit_id": artifact.visit_id} for artifact in artifacts
                    ],
                }
            )
    return {
        "method": {
            "scope": "cross-patient completed frozen final visits only",
            "normalization": "lowercase, normalized whitespace and numbers",
            "tokenization": "alphanumeric words plus individual CJK characters",
            "shingle_n": shingle_n,
            "near_duplicate_threshold": threshold,
        },
        "document_count": len(documents),
        "comparison_count": len(similarities),
        "jaccard": {
            **numeric_summary(similarities),
            "p95": _percentile(similarities, 0.95),
        },
        "near_duplicate_pair_count": len(near_pairs),
        "near_duplicate_pair_rate": _safe_rate(len(near_pairs), len(similarities)),
        "near_duplicate_pairs": near_pairs[:50],
        "cross_patient_exact_duplicate_transcripts": exact_groups,
        "repeated_doctor_turns": _cross_patient_repetitions(doctor_turns),
        "repeated_doctor_questions": _cross_patient_repetitions(doctor_questions),
        "repeated_doctor_six_token_openings": _cross_patient_repetitions(doctor_openings),
        "repeated_patient_responses": _cross_patient_repetitions(patient_responses),
        "repeated_patient_six_token_openings": _cross_patient_repetitions(patient_openings),
    }


def completion_report(
    specs: Sequence[PatientSpec],
    finals: Mapping[tuple[str, int], FrozenArtifact],
    memories: Mapping[tuple[str, int], FrozenArtifact],
    artifact_issues: Sequence[dict[str, str]],
) -> dict[str, Any]:
    expected_ids = {spec.patient_id for spec in specs}
    patient_rows: list[dict[str, Any]] = []
    expected_final_count = sum(max(0, spec.target_visits) for spec in specs)
    completed_pairs = 0
    for spec in specs:
        expected_visits = list(range(1, spec.target_visits + 1))
        final_visits = sorted(visit for patient, visit in finals if patient == spec.patient_id)
        memory_visits = sorted(visit for patient, visit in memories if patient == spec.patient_id)
        paired = sorted(set(final_visits) & set(memory_visits))
        completed_pairs += sum(visit in paired for visit in expected_visits)
        patient_rows.append(
            {
                "patient_id": spec.patient_id,
                "expected_visits": expected_visits,
                "frozen_final_visits": final_visits,
                "frozen_memory_visits": memory_visits,
                "paired_complete_visits": paired,
                "missing_finals": sorted(set(expected_visits) - set(final_visits)),
                "missing_memories": sorted(set(expected_visits) - set(memory_visits)),
                "complete": final_visits == expected_visits and memory_visits == expected_visits,
            }
        )
    unexpected = sorted({patient for patient, _ in set(finals) | set(memories)} - expected_ids)
    return {
        "manifest_patient_count": len(specs),
        "expected_visit_count": expected_final_count,
        "frozen_final_count": len(finals),
        "frozen_memory_count": len(memories),
        "paired_expected_visit_count": completed_pairs,
        "paired_completion_rate": _safe_rate(completed_pairs, expected_final_count),
        "fully_complete_patient_count": sum(row["complete"] for row in patient_rows),
        "fully_complete_patient_rate": _safe_rate(sum(row["complete"] for row in patient_rows), len(specs)),
        "unexpected_output_patient_ids": unexpected,
        "artifact_read_issues": list(artifact_issues),
        "patients": patient_rows,
    }


def visit_distribution_report(specs: Sequence[PatientSpec]) -> dict[str, Any]:
    difficulty = Counter(spec.difficulty for spec in specs)
    counts = Counter(str(spec.target_visits) for spec in specs)
    sources = Counter(spec.assignment_source for spec in specs)
    canonical = {str(value): counts.get(str(value), 0) for value in (3, 4, 5, 6)}
    other = sum(count for key, count in counts.items() if key not in canonical)
    canonical["other"] = other
    return {
        "difficulty": distribution_summary(difficulty),
        "target_visit_count": {
            **distribution_summary(counts),
            "counts_3_4_5_6_other": canonical,
        },
        "assignment_source": distribution_summary(sources),
        "total_expected_visits": sum(spec.target_visits for spec in specs),
        "patients": [
            {
                "patient_id": spec.patient_id,
                "difficulty": spec.difficulty,
                "target_visits": spec.target_visits,
                "assignment_source": spec.assignment_source,
                "controlled_random_component": (
                    round(spec.controlled_random_component, 12)
                    if spec.controlled_random_component is not None
                    else None
                ),
                "composite_difficulty_score": (
                    round(spec.composite_difficulty_score, 12)
                    if spec.composite_difficulty_score is not None
                    else None
                ),
            }
            for spec in specs
        ],
    }


def build_report(manifest_path: Path, output_dir: Path, *, shingle_n: int = 5, threshold: float = 0.78) -> dict[str, Any]:
    _, specs, manifest_warnings = parse_manifest(manifest_path)
    finals, memories, artifact_issues = discover_frozen_artifacts(output_dir)
    response_summary, response_by_visit = dialogue_metrics(finals)
    return {
        "schema_version": REPORT_SCHEMA,
        "audit_mode": "post_hoc_descriptive_only",
        "runtime_gate": False,
        "inputs": {
            "manifest": str(manifest_path.resolve()),
            "batch_output_dir": str(output_dir.resolve()),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest().upper(),
        },
        "manifest_warnings": manifest_warnings,
        "completion": completion_report(specs, finals, memories, artifact_issues),
        "visit_distribution": visit_distribution_report(specs),
        "profile_axes": profile_axis_report(specs),
        "energy_and_engagement": structured_energy_engagement_report(specs, memories),
        "treatment_diversity": treatment_report(specs, memories),
        "smoking_trajectory": smoking_trajectory_report(specs, finals, memories),
        "dialogue_behavior": {"aggregate": response_summary, "visits": response_by_visit},
        "language_similarity": language_similarity_report(finals, shingle_n=shingle_n, threshold=threshold),
        "interpretation_limits": [
            "This report is descriptive and is never imported or consulted by the generation runtime.",
            "Lexical markers and inferred mechanism/activity/setting tags are proxies, not clinical judgments.",
            "Structured treatment statistics use only the latest completed cumulative memory for each patient to avoid recounting cumulative plans at every visit.",
            "N-gram Jaccard detects lexical reuse; it does not measure semantic or clinical equivalence.",
            "Energy and engagement coverage depends on explicit structured fields; transcript low-energy wording is reported separately.",
        ],
    }


def _count_table(section: Mapping[str, Any], maximum: int = 12) -> str:
    counts = section.get("counts")
    if not isinstance(counts, dict) or not counts:
        return "_No structured observations._"
    rows = ["| Value | Count |", "|---|---:|"]
    for key, value in list(counts.items())[:maximum]:
        rows.append(f"| {str(key).replace('|', '\\|')} | {value} |")
    if len(counts) > maximum:
        rows.append(f"| _… {len(counts) - maximum} more values_ | |")
    return "\n".join(rows)


def render_markdown(report: Mapping[str, Any]) -> str:
    completion = report["completion"]
    visits = report["visit_distribution"]
    energy = report["energy_and_engagement"]
    treatment = report["treatment_diversity"]
    trajectory = report["smoking_trajectory"]
    dialogue = report["dialogue_behavior"]["aggregate"]
    language = report["language_similarity"]
    lines = [
        "# Patient-batch diversity audit",
        "",
        "> Post-hoc descriptive report only. It is not a generation gate and does not repair or retry outputs.",
        "",
        "## Completion",
        "",
        f"- Manifest patients: {completion['manifest_patient_count']}",
        f"- Expected visits: {completion['expected_visit_count']}",
        f"- Frozen finals / memories: {completion['frozen_final_count']} / {completion['frozen_memory_count']}",
        f"- Paired completion rate: {completion['paired_completion_rate']}",
        f"- Fully complete patients: {completion['fully_complete_patient_count']} ({completion['fully_complete_patient_rate']})",
        f"- Artifact read issues: {len(completion['artifact_read_issues'])}",
        "",
        "## Difficulty and visit counts",
        "",
        "### Difficulty",
        "",
        _count_table(visits["difficulty"]),
        "",
        "### Planned 3/4/5/6 visits",
        "",
        _count_table(visits["target_visit_count"]),
        "",
        "## Profile axes",
        "",
    ]
    if report["profile_axes"]:
        lines.extend(["| Axis | Patient coverage | Unique values | Top-1 share | Entropy |", "|---|---:|---:|---:|---:|"])
        for axis, row in report["profile_axes"].items():
            lines.append(
                f"| {axis} | {row['patient_coverage_rate']} | {row['unique_values']} | {row['top_1_share']} | {row['normalized_entropy']} |"
            )
    else:
        lines.append("_No explicit profile-axis fields were recognized in the manifest._")
    lines.extend(
        [
            "",
            "## Patient energy and engagement",
            "",
            f"- Baseline-energy structured coverage: {energy['baseline_energy']['total_observations']}/{completion['manifest_patient_count']}",
            f"- Per-visit energy coverage: {energy['visit_energy']['coverage_rate']}",
            f"- Per-visit engagement coverage: {energy['visit_engagement']['coverage_rate']}",
            "",
            "### Energy trajectory shapes",
            "",
            _count_table(energy["energy_trajectory_shapes"]),
            "",
            "## Treatment diversity",
            "",
            f"- Patients with structured plans: {treatment['patients_with_structured_plans']} ({treatment['patient_plan_coverage_rate']})",
            f"- Distinct plans in latest snapshots: {treatment['total_distinct_plans_in_latest_snapshots']}",
            f"- Activity-signature unique rate: {treatment['activity_signatures']['unique_rate']}",
            "",
            "### Treatment categories",
            "",
            _count_table(treatment["categories"]),
            "",
            "### Mechanism tags",
            "",
            _count_table(treatment["mechanism_tags"]),
            "",
            "### Activity tags",
            "",
            _count_table(treatment["activity_tags"]),
            "",
            "### Setting tags",
            "",
            _count_table(treatment["setting_tags"]),
            "",
            "### Current plan status",
            "",
            _count_table(treatment["current_plan_status"]),
            "",
            "## Smoking trajectories",
            "",
            "### Visit states",
            "",
            _count_table(trajectory["visit_states"]),
            "",
            "### Patient trajectory signatures",
            "",
            _count_table(trajectory["patient_trajectory_signatures"]),
            "",
            "## Dialogue behavior",
            "",
            f"- Doctor response words (median): {dialogue['doctor_response_words']['median']}",
            f"- Patient response words (median): {dialogue['patient_response_words']['median']}",
            f"- Hesitation / correction / objection / limited acceptance rates: {dialogue['hesitation_rate']} / {dialogue['correction_rate']} / {dialogue['objection_rate']} / {dialogue['limited_acceptance_rate']}",
            f"- Low-energy marker rate: {dialogue['low_energy_marker_rate']}",
            f"- Empty Patient turns: {dialogue['empty_patient_turns']}",
            "",
            "## Cross-patient language reuse",
            "",
            f"- Visit documents / cross-patient comparisons: {language['document_count']} / {language['comparison_count']}",
            f"- Near-duplicate threshold: {language['method']['near_duplicate_threshold']}",
            f"- Near-duplicate pairs: {language['near_duplicate_pair_count']} ({language['near_duplicate_pair_rate']})",
            f"- Maximum / p95 Jaccard: {language['jaccard']['max']} / {language['jaccard']['p95']}",
            f"- Exact duplicate transcript groups: {len(language['cross_patient_exact_duplicate_transcripts'])}",
            f"- Repeated Doctor turns / questions / Patient responses: {len(language['repeated_doctor_turns'])} / {len(language['repeated_doctor_questions'])} / {len(language['repeated_patient_responses'])}",
            "",
            "## Interpretation limits",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["interpretation_limits"])
    lines.append("")
    return "\n".join(lines)


def write_reports(report: Mapping[str, Any], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "diversity_report.json"
    markdown_path = report_dir / "diversity_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    markdown_path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return json_path, markdown_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Batch manifest JSON")
    parser.add_argument("--output-dir", type=Path, required=True, help="Batch output directory to scan recursively")
    parser.add_argument("--report-dir", type=Path, help="Report destination; defaults to --output-dir")
    parser.add_argument("--shingle-n", type=int, default=5, help="Token n for transcript Jaccard (default: 5)")
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.78)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.shingle_n < 1:
        raise SystemExit("--shingle-n must be at least 1")
    if not 0.0 <= args.near_duplicate_threshold <= 1.0:
        raise SystemExit("--near-duplicate-threshold must be between 0 and 1")
    report = build_report(
        args.manifest,
        args.output_dir,
        shingle_n=args.shingle_n,
        threshold=args.near_duplicate_threshold,
    )
    json_path, markdown_path = write_reports(report, args.report_dir or args.output_dir)
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
