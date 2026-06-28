from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from contracts.schemas import AggregationResult


def _load_jsonl_rows(jsonl_path: str | Path) -> Iterable[Dict[str, Any]]:
    path = Path(jsonl_path)
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def aggregate_jsonl(jsonl_path: str | Path) -> AggregationResult:
    element_frequency: Counter[str] = Counter()
    pair_cooccurrence: Counter[str] = Counter()

    source_kind_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    overall_type_counts: Counter[str] = Counter()
    column_type_counts: Counter[str] = Counter()

    agnostic_setting_counts: Counter[str] = Counter()

    for row in _load_jsonl_rows(jsonl_path):
        elements = row.get("normalized_elements") or []
        pairs = row.get("cooccurrence_pairs") or []
        dataset_profiles = row.get("dataset_profiles") or []

        unit_set = {str(el.get("unit_id")) for el in elements if isinstance(el, dict) and el.get("unit_id")}
        for unit_id in unit_set:
            element_frequency[unit_id] += 1

        pair_set = set()
        for pair in pairs:
            if not isinstance(pair, dict):
                continue
            a = str(pair.get("element_a") or "")
            b = str(pair.get("element_b") or "")
            if not a or not b:
                continue
            key = "||".join(sorted([a, b]))
            pair_set.add(key)
        for key in pair_set:
            pair_cooccurrence[key] += 1

        for element in elements:
            if not isinstance(element, dict):
                continue
            if element.get("dataset_dependency") != "agnostic":
                continue
            unit_id = str(element.get("unit_id") or "")
            settings = element.get("settings")
            if not unit_id or not isinstance(settings, dict):
                continue
            for key, value in settings.items():
                if not _scalar(value):
                    continue
                setting_key = json.dumps(
                    {
                        "unit_id": unit_id,
                        "setting_key": key,
                        "setting_value": value,
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                    default=str,
                )
                agnostic_setting_counts[setting_key] += 1

        for profile in dataset_profiles:
            if not isinstance(profile, dict):
                continue
            source_kind = profile.get("source_kind")
            if isinstance(source_kind, str):
                source_kind_counts[source_kind] += 1
            fmt = profile.get("format")
            if isinstance(fmt, str):
                format_counts[fmt] += 1
            overall_type = profile.get("overall_type")
            if isinstance(overall_type, str):
                overall_type_counts[overall_type] += 1

            for col in profile.get("columns") or []:
                if not isinstance(col, dict):
                    continue
                inferred = col.get("inferred_type")
                if isinstance(inferred, str):
                    column_type_counts[inferred] += 1

    top_agnostic_settings = []
    for key, count in agnostic_setting_counts.most_common(300):
        payload = json.loads(key)
        payload["count"] = count
        top_agnostic_settings.append(payload)

    summary = {
        "source_kind_counts": dict(source_kind_counts),
        "format_counts": dict(format_counts),
        "overall_type_counts": dict(overall_type_counts),
        "column_type_counts": dict(column_type_counts),
    }

    return AggregationResult(
        element_frequency=dict(element_frequency),
        pair_cooccurrence=dict(pair_cooccurrence),
        dataset_profile_summary=summary,
        top_agnostic_settings=top_agnostic_settings,
    )


def write_aggregation_outputs(aggregation: AggregationResult, output_dir: str | Path) -> Dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "element_frequency": out_dir / "element_frequency.json",
        "pair_cooccurrence": out_dir / "pair_cooccurrence.json",
        "dataset_profile_summary": out_dir / "dataset_profile_summary.json",
        "top_agnostic_settings": out_dir / "top_agnostic_settings.json",
    }

    paths["element_frequency"].write_text(
        json.dumps(aggregation.element_frequency, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    paths["pair_cooccurrence"].write_text(
        json.dumps(aggregation.pair_cooccurrence, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    paths["dataset_profile_summary"].write_text(
        json.dumps(aggregation.dataset_profile_summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    paths["top_agnostic_settings"].write_text(
        json.dumps(aggregation.top_agnostic_settings, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    return {key: str(path.resolve()) for key, path in paths.items()}
