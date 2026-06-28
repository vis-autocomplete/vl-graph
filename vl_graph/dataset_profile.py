from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from dateutil import parser as dtparser

from contracts.schemas import DatasetColumnProfile, DatasetProfile
from vl_graph.spec_traversal import iter_nodes


NUMERIC_THRESHOLD = 0.9
TEMPORAL_THRESHOLD = 0.7
BOOL_THRESHOLD = 0.95
TEXT_MIN_NON_NULL = 50
TEXT_MIN_DISTINCT = 100
TEXT_MIN_UNIQUE_RATIO = 0.60


def _safe_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)


def _ensure_cache_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS url_profile_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _cache_key(url: str, format_hint: Optional[str], max_download_bytes: int, sample_rows: int) -> str:
    raw = f"{url}|{format_hint}|{max_download_bytes}|{sample_rows}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(db_path: Path, key: str) -> Optional[Dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM url_profile_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row:
        return None
    return json.loads(row[0])


def _cache_set(db_path: Path, key: str, payload: Dict[str, Any]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO url_profile_cache(cache_key, payload_json, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                created_at = excluded.created_at
            """,
            (key, _safe_json_dumps(payload), datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()


def _guess_format(url: Optional[str], format_hint: Optional[str], content_type: Optional[str], payload: bytes) -> str:
    if isinstance(format_hint, str) and format_hint:
        return format_hint.lower().strip()

    ctype = (content_type or "").lower()
    if "csv" in ctype:
        return "csv"
    if "tsv" in ctype or "tab-separated" in ctype:
        return "tsv"
    if "json" in ctype:
        return "json"
    if "geo+json" in ctype:
        return "geojson"

    if url:
        parsed = urlparse(url)
        suffix = Path(parsed.path).suffix.lower().strip(".")
        if suffix in {"csv", "tsv", "json", "geojson", "topojson"}:
            return suffix

    stripped = payload.lstrip()
    if stripped.startswith(b"{") or stripped.startswith(b"["):
        return "json"

    return "unknown"


def _try_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    if isinstance(value, str):
        stripped = value.strip().replace(",", "")
        if stripped == "":
            return None
        try:
            val = float(stripped)
        except ValueError:
            return None
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    return None


def _try_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"true", "t", "yes", "y", "1"}:
            return True
        if s in {"false", "f", "no", "n", "0"}:
            return False
    return None


def _try_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        return dtparser.parse(raw)
    except Exception:
        return None


def _is_nullish(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "na", "n/a", "null", "none", "nan"}:
        return True
    return False


def _normalize_for_distinct(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return _safe_json_dumps(value)
    return str(value)


def _dedup_sample_values(values: List[Any], limit: int = 5) -> List[Any]:
    out: List[Any] = []
    seen: set[str] = set()
    for value in values:
        key = _normalize_for_distinct(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
        if len(out) >= limit:
            break
    return out


def _infer_column_profile(name: str, values: List[Any], total_rows: int) -> DatasetColumnProfile:
    non_null = [v for v in values if not _is_nullish(v)]
    non_null_ratio = (len(non_null) / total_rows) if total_rows else None

    if not non_null:
        return DatasetColumnProfile(
            name=name,
            inferred_type="unknown",
            non_null_ratio=non_null_ratio,
            distinct_estimate=0,
            sample_values=[],
        )

    float_values = [v for v in (_try_float(x) for x in non_null) if v is not None]
    bool_values = [v for v in (_try_bool(x) for x in non_null) if v is not None]
    temporal_values = [v for v in (_try_datetime(x) for x in non_null) if v is not None]
    object_values = [v for v in non_null if isinstance(v, (dict, list))]

    float_ratio = len(float_values) / len(non_null)
    bool_ratio = len(bool_values) / len(non_null)
    temporal_ratio = len(temporal_values) / len(non_null)

    distinct_estimate = len({_normalize_for_distinct(v) for v in non_null})
    sample_values = _dedup_sample_values(non_null, limit=5)

    inferred_type = "string"
    numeric_stats: Optional[Dict[str, float]] = None
    temporal_stats: Optional[Dict[str, str]] = None

    if object_values:
        inferred_type = "object"
    elif bool_ratio >= BOOL_THRESHOLD:
        inferred_type = "boolean"
    elif float_ratio >= NUMERIC_THRESHOLD:
        inferred_type = "numeric"
        numeric_stats = {
            "min": min(float_values),
            "max": max(float_values),
            "mean": mean(float_values),
        }
    elif temporal_ratio >= TEMPORAL_THRESHOLD:
        inferred_type = "temporal"
        temporal_sorted = sorted(temporal_values)
        temporal_stats = {
            "min": temporal_sorted[0].isoformat(),
            "max": temporal_sorted[-1].isoformat(),
        }
    else:
        unique_ratio = distinct_estimate / max(1, len(non_null))
        if distinct_estimate <= 50 and unique_ratio <= 0.4:
            inferred_type = "categorical"
        elif len(non_null) >= TEXT_MIN_NON_NULL and (
            distinct_estimate >= TEXT_MIN_DISTINCT or unique_ratio >= TEXT_MIN_UNIQUE_RATIO
        ):
            inferred_type = "text"
        else:
            inferred_type = "string"

    return DatasetColumnProfile(
        name=name,
        inferred_type=inferred_type,
        non_null_ratio=non_null_ratio,
        distinct_estimate=distinct_estimate,
        sample_values=sample_values,
        numeric_stats=numeric_stats,
        temporal_stats=temporal_stats,
    )


def _classify_overall_type(columns: List[DatasetColumnProfile], metadata: Dict[str, Any]) -> str:
    format_name = str(metadata.get("format") or "").lower()
    if format_name in {"geojson", "topojson"}:
        return "geospatial"

    column_names = {col.name.lower() for col in columns}
    column_types = Counter(col.inferred_type for col in columns)

    if {"source", "target"}.issubset(column_names) or {"from", "to"}.issubset(column_names):
        return "network"
    if any(name in column_names for name in {"parent", "child", "parent_id", "children"}):
        return "hierarchical"
    if any(name in column_names for name in {"lat", "latitude", "lon", "lng", "longitude", "geometry"}):
        return "geospatial"
    if column_types.get("temporal", 0) >= 1 and column_types.get("numeric", 0) >= 1:
        return "time-series"
    if columns:
        return "tabular"
    return "unknown"


def _profile_rows(rows: List[Dict[str, Any]], metadata: Optional[Dict[str, Any]] = None) -> Tuple[List[DatasetColumnProfile], Dict[str, Any]]:
    metadata = dict(metadata or {})
    if not rows:
        metadata["row_count_estimate"] = 0
        metadata["column_count_estimate"] = 0
        metadata["overall_type"] = "unknown"
        return [], metadata

    all_columns: List[str] = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                all_columns.append(key)

    column_profiles: List[DatasetColumnProfile] = []
    for column in all_columns:
        values = [row.get(column) for row in rows if isinstance(row, dict)]
        column_profiles.append(_infer_column_profile(column, values, total_rows=len(rows)))

    metadata["row_count_estimate"] = len(rows)
    metadata["column_count_estimate"] = len(all_columns)
    metadata["overall_type"] = _classify_overall_type(column_profiles, metadata)
    return column_profiles, metadata


def _rows_from_json_obj(data: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    metadata: Dict[str, Any] = {}

    if isinstance(data, list):
        dict_rows = [row for row in data if isinstance(row, dict)]
        if dict_rows:
            return dict_rows, metadata
        return [{"value": row} for row in data], metadata

    if not isinstance(data, dict):
        return [{"value": data}], metadata

    if data.get("type") == "Topology":
        metadata["format"] = "topojson"
        metadata["topology_objects"] = list((data.get("objects") or {}).keys())
        return [], metadata

    if data.get("type") == "FeatureCollection" and isinstance(data.get("features"), list):
        metadata["format"] = "geojson"
        features = data.get("features", [])
        rows: List[Dict[str, Any]] = []
        for feature in features:
            if not isinstance(feature, dict):
                continue
            props = feature.get("properties")
            row = dict(props) if isinstance(props, dict) else {}
            geometry = feature.get("geometry")
            if isinstance(geometry, dict):
                row["geometry_type"] = geometry.get("type")
            rows.append(row)
        return rows, metadata

    if isinstance(data.get("values"), list):
        return _rows_from_json_obj(data.get("values"))
    if isinstance(data.get("data"), list):
        return _rows_from_json_obj(data.get("data"))

    return [data], metadata


def _parse_url_data(
    url: str,
    format_hint: Optional[str],
    timeout_sec: int,
    max_download_bytes: int,
    sample_rows: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    response = requests.get(url, timeout=timeout_sec, stream=True)
    response.raise_for_status()

    chunks: List[bytes] = []
    total = 0
    truncated = False
    for chunk in response.iter_content(chunk_size=65536):
        if not chunk:
            continue
        chunks.append(chunk)
        total += len(chunk)
        if total > max_download_bytes:
            truncated = True
            break

    payload = b"".join(chunks)
    if truncated:
        payload = payload[:max_download_bytes]

    content_type = response.headers.get("Content-Type", "")
    fmt = _guess_format(url, format_hint, content_type, payload)

    metadata: Dict[str, Any] = {
        "format": fmt,
        "content_type": content_type,
        "bytes_read": len(payload),
        "truncated": truncated,
    }

    if fmt in {"csv", "tsv"}:
        text = payload.decode("utf-8", errors="replace")
        delimiter = "\t" if fmt == "tsv" else ","
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        rows: List[Dict[str, Any]] = []
        for idx, row in enumerate(reader):
            if idx >= sample_rows:
                break
            rows.append(dict(row))
        metadata["sample_rows"] = min(len(rows), sample_rows)
        return rows, metadata

    if fmt in {"json", "geojson", "topojson"}:
        text = payload.decode("utf-8", errors="replace")
        data = json.loads(text)
        rows, json_meta = _rows_from_json_obj(data)
        metadata.update(json_meta)
        if rows and len(rows) > sample_rows:
            rows = rows[:sample_rows]
            metadata["sample_rows"] = sample_rows
        return rows, metadata

    # unknown payload type, store a simple preview row
    preview = payload[:500].decode("utf-8", errors="replace")
    return [{"raw_preview": preview}], metadata


def _build_profile(
    source_path: str,
    source_kind: str,
    dataset_name: Optional[str] = None,
    url: Optional[str] = None,
    status: str = "ok",
    error: Optional[str] = None,
    fmt: Optional[str] = None,
    rows: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> DatasetProfile:
    rows = rows or []
    metadata = dict(metadata or {})

    columns, profile_meta = _profile_rows(rows, metadata=metadata)
    overall_type = profile_meta.get("overall_type", "unknown")

    profile = DatasetProfile(
        source_path=source_path,
        source_kind=source_kind,  # type: ignore[arg-type]
        dataset_name=dataset_name,
        url=url,
        status=status,  # type: ignore[arg-type]
        error=error,
        format=fmt or profile_meta.get("format"),
        row_count_estimate=profile_meta.get("row_count_estimate"),
        column_count_estimate=profile_meta.get("column_count_estimate"),
        overall_type=overall_type,  # type: ignore[arg-type]
        columns=columns,
        metadata=profile_meta,
    )
    return profile


def profile_spec_datasets(
    spec: Dict[str, Any],
    cache_db_path: str | Path,
    timeout_sec: int = 8,
    max_download_bytes: int = 25_000_000,
    sample_rows: int = 5000,
) -> List[DatasetProfile]:
    cache_db = Path(cache_db_path)
    _ensure_cache_table(cache_db)

    profiles: List[DatasetProfile] = []
    seen_dataset_refs: set[str] = set()

    top_datasets = spec.get("datasets", {}) if isinstance(spec.get("datasets"), dict) else {}

    for path, node in iter_nodes(spec):
        if not isinstance(node, dict):
            continue
        data_obj = node.get("data")
        if not isinstance(data_obj, dict):
            continue

        source_path = f"{path}/data"

        if "url" in data_obj and isinstance(data_obj.get("url"), str):
            url = data_obj.get("url")
            format_hint = None
            if isinstance(data_obj.get("format"), dict):
                raw_fmt = data_obj["format"].get("type")
                format_hint = str(raw_fmt) if raw_fmt else None

            key = _cache_key(url=url, format_hint=format_hint, max_download_bytes=max_download_bytes, sample_rows=sample_rows)
            cached = _cache_get(cache_db, key)
            if cached:
                profiles.append(DatasetProfile.model_validate(cached))
                continue

            try:
                rows, meta = _parse_url_data(
                    url=url,
                    format_hint=format_hint,
                    timeout_sec=timeout_sec,
                    max_download_bytes=max_download_bytes,
                    sample_rows=sample_rows,
                )
                profile = _build_profile(
                    source_path=source_path,
                    source_kind="url",
                    url=url,
                    status="ok",
                    fmt=meta.get("format"),
                    rows=rows,
                    metadata=meta,
                )
            except Exception as exc:
                profile = _build_profile(
                    source_path=source_path,
                    source_kind="url",
                    url=url,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    rows=[],
                    metadata={"format": format_hint},
                )

            _cache_set(cache_db, key, json.loads(profile.model_dump_json()))
            profiles.append(profile)
            continue

        if "values" in data_obj and isinstance(data_obj.get("values"), list):
            values = data_obj.get("values", [])
            rows = [row for row in values if isinstance(row, dict)]
            if not rows:
                rows = [{"value": row} for row in values]
            profiles.append(
                _build_profile(
                    source_path=source_path,
                    source_kind="values",
                    status="ok",
                    rows=rows,
                    metadata={"format": "inline_values"},
                )
            )
            continue

        if "name" in data_obj and isinstance(data_obj.get("name"), str):
            dataset_name = data_obj.get("name")
            seen_dataset_refs.add(dataset_name)
            dataset_values = top_datasets.get(dataset_name)
            if isinstance(dataset_values, list):
                rows = [row for row in dataset_values if isinstance(row, dict)]
                if not rows:
                    rows = [{"value": row} for row in dataset_values]
                profiles.append(
                    _build_profile(
                        source_path=source_path,
                        source_kind="name",
                        dataset_name=dataset_name,
                        status="ok",
                        rows=rows,
                        metadata={"format": "datasets_reference", "resolved_from_top_level_datasets": True},
                    )
                )
            else:
                profiles.append(
                    _build_profile(
                        source_path=source_path,
                        source_kind="name",
                        dataset_name=dataset_name,
                        status="unresolved",
                        error="data.name not found in top-level datasets",
                        rows=[],
                        metadata={"resolved_from_top_level_datasets": False},
                    )
                )
            continue

        profiles.append(
            _build_profile(
                source_path=source_path,
                source_kind="none",
                status="unresolved",
                error="data object has no url/values/name",
                rows=[],
                metadata={},
            )
        )

    for dataset_name, dataset_values in top_datasets.items():
        if dataset_name in seen_dataset_refs:
            continue
        if isinstance(dataset_values, list):
            rows = [row for row in dataset_values if isinstance(row, dict)]
            if not rows:
                rows = [{"value": row} for row in dataset_values]
            profiles.append(
                _build_profile(
                    source_path=f"$/datasets/{dataset_name}",
                    source_kind="datasets",
                    dataset_name=dataset_name,
                    status="ok",
                    rows=rows,
                    metadata={"format": "top_level_datasets"},
                )
            )
        else:
            profiles.append(
                _build_profile(
                    source_path=f"$/datasets/{dataset_name}",
                    source_kind="datasets",
                    dataset_name=dataset_name,
                    status="failed",
                    error="Unsupported top-level dataset payload type",
                    rows=[],
                    metadata={"format": "top_level_datasets"},
                )
            )

    return profiles
