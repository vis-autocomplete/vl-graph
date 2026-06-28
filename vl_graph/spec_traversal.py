from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from contracts.schemas import DeterministicSignal
from vl_graph.transform_reclassify import reclassify_transform_step


COMPOSITION_KEYS = {"layer", "hconcat", "vconcat", "concat", "facet", "repeat", "spec", "row", "column"}
KNOWN_TRANSFORM_KEYS = {
    "aggregate",
    "joinaggregate",
    "window",
    "density",
    "regression",
    "loess",
    "stack",
    "filter",
    "calculate",
    "fold",
    "flatten",
    "lookup",
    "bin",
    "timeUnit",
    "impute",
    "pivot",
    "extent",
    "identifier",
    "quantile",
    "sample",
}
POSITION_CHANNELS = {
    "x",
    "y",
    "x2",
    "y2",
    "theta",
    "theta2",
    "radius",
    "radius2",
    "longitude",
    "longitude2",
    "latitude",
    "latitude2",
    "row",
    "column",
    "facet",
}
AXIS_ENCODING_CHANNELS = {
    "x",
    "y",
    "x2",
    "y2",
    "theta",
    "theta2",
    "radius",
    "radius2",
    "longitude",
    "longitude2",
    "latitude",
    "latitude2",
}
AXIS_CONFIG_TARGETS = {
    "axisx": "x",
    "axisy": "y",
}
MARK_CONFIG_TARGETS = {
    "arc",
    "area",
    "bar",
    "boxplot",
    "circle",
    "errorband",
    "errorbar",
    "geoshape",
    "image",
    "line",
    "point",
    "rect",
    "rule",
    "square",
    "text",
    "tick",
    "trail",
}


def load_chart_spec(chart_path: str | Path) -> Dict[str, Any]:
    path = Path(chart_path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def stable_chart_id(chart_path: str | Path) -> str:
    path = Path(chart_path)
    stem = path.stem
    if stem.endswith(".vl"):
        stem = stem[: -len(".vl")]
    if stem:
        return stem
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]


def spec_hash(spec: Dict[str, Any]) -> str:
    encoded = json.dumps(spec, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def iter_nodes(node: Any, path: str = "$") -> Iterable[Tuple[str, Any]]:
    yield path, node
    if isinstance(node, dict):
        for key, value in node.items():
            child_path = f"{path}/{key}"
            yield from iter_nodes(value, child_path)
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            child_path = f"{path}/{idx}"
            yield from iter_nodes(value, child_path)


def _infer_transform_op(transform_obj: Dict[str, Any]) -> str:
    for key in KNOWN_TRANSFORM_KEYS:
        if key in transform_obj:
            return key
    for key in transform_obj:
        if key not in {"as", "from", "fields", "field", "expr", "param", "value", "values", "groupby", "sort"}:
            return key
    return "unknown"


def _safe_preview(value: Any, max_items: int = 5) -> Any:
    if isinstance(value, list):
        return value[:max_items]
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for idx, (key, val) in enumerate(value.items()):
            if idx >= max_items:
                break
            out[key] = val
        return out
    return value


def _normalize_token(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _axis_config_target(key: Any) -> str | None:
    compact = "".join(ch for ch in str(key).strip().lower() if ch.isalnum())
    return AXIS_CONFIG_TARGETS.get(compact)


def _guide_props(
    props: Dict[str, Any],
    *,
    kind: str,
    target: str,
    source: str,
    scope: str,
) -> Dict[str, Any]:
    out = dict(props)
    out["__guide_kind"] = kind
    out["__target"] = target
    out["__source"] = source
    out["__scope"] = scope
    return out


def _style_props(
    props: Dict[str, Any],
    *,
    family: str,
    target: str,
    source: str,
    scope: str,
) -> Dict[str, Any]:
    out = dict(props)
    out["__style_family"] = family
    out["__target"] = target
    out["__source"] = source
    out["__scope"] = scope
    return out


def _is_view_level_title_path(path: str) -> bool:
    if "/encoding/" in path:
        return False
    if "/config" in path:
        return False
    if path.endswith("/axis") or "/axis/" in path:
        return False
    if path.endswith("/legend") or "/legend/" in path:
        return False
    if path.endswith("/facet/row") or path.endswith("/facet/column"):
        return False
    return True


def extract_spec_summary(spec: Dict[str, Any]) -> Dict[str, Any]:
    mark_types: Counter[str] = Counter()
    encoding_channels: Counter[str] = Counter()
    transform_ops: Counter[str] = Counter()
    composition: Counter[str] = Counter()
    data_source_kinds: Counter[str] = Counter()

    for path, node in iter_nodes(spec):
        if isinstance(node, dict):
            if "mark" in node:
                mark = node.get("mark")
                if isinstance(mark, str):
                    mark_types[mark] += 1
                elif isinstance(mark, dict):
                    mark_type = str(mark.get("type", "unknown"))
                    mark_types[mark_type] += 1
            if "encoding" in node and isinstance(node["encoding"], dict):
                for channel in node["encoding"]:
                    encoding_channels[channel] += 1
            if "transform" in node and isinstance(node["transform"], list):
                for transform in node["transform"]:
                    if isinstance(transform, dict):
                        op, _ = reclassify_transform_step(transform)
                        if op:
                            transform_ops[op] += 1
            for key in COMPOSITION_KEYS:
                if key in node:
                    composition[key] += 1
            if "data" in node and isinstance(node["data"], dict):
                data_obj = node["data"]
                if "url" in data_obj:
                    data_source_kinds["url"] += 1
                elif "values" in data_obj:
                    data_source_kinds["values"] += 1
                elif "name" in data_obj:
                    data_source_kinds["name"] += 1
                else:
                    data_source_kinds["other"] += 1

    summary = {
        "schema": spec.get("$schema"),
        "spec_hash": spec_hash(spec),
        "mark_types": dict(mark_types),
        "encoding_channels": dict(encoding_channels),
        "transform_ops": dict(transform_ops),
        "composition": dict(composition),
        "data_source_kinds": dict(data_source_kinds),
        "has_params": isinstance(spec.get("params"), list),
    }
    return summary


def extract_deterministic_signals(spec: Dict[str, Any], inline_preview_rows: int = 10) -> List[DeterministicSignal]:
    signals: List[DeterministicSignal] = []

    top_datasets = spec.get("datasets", {}) if isinstance(spec.get("datasets"), dict) else {}
    if top_datasets:
        for dataset_name, values in top_datasets.items():
            preview = []
            if isinstance(values, list):
                preview = values[:inline_preview_rows]
            signals.append(
                DeterministicSignal(
                    category="data",
                    name="datasets",
                    path=f"$/datasets/{dataset_name}",
                    properties={
                        "source_kind": "datasets",
                        "dataset_name": dataset_name,
                        "rows": len(values) if isinstance(values, list) else None,
                        "preview": _safe_preview(preview, max_items=inline_preview_rows),
                    },
                )
            )

    for path, node in iter_nodes(spec):
        if not isinstance(node, dict):
            continue

        if "data" in node and isinstance(node["data"], dict):
            data_obj = node["data"]
            data_path = f"{path}/data"
            source_kind = "unknown"
            if "url" in data_obj:
                source_kind = "url"
            elif "values" in data_obj:
                source_kind = "values"
            elif "name" in data_obj:
                source_kind = "name"

            preview = None
            if source_kind == "values" and isinstance(data_obj.get("values"), list):
                preview = data_obj["values"][:inline_preview_rows]

            signals.append(
                DeterministicSignal(
                    category="data",
                    name="data_source",
                    path=data_path,
                    properties={
                        "source_kind": source_kind,
                        "url": data_obj.get("url"),
                        "name": data_obj.get("name"),
                        "format": data_obj.get("format"),
                        "preview": _safe_preview(preview, max_items=inline_preview_rows) if preview is not None else None,
                    },
                )
            )

        if "transform" in node and isinstance(node["transform"], list):
            for idx, transform in enumerate(node["transform"]):
                if not isinstance(transform, dict):
                    continue
                op, normalized_transform = reclassify_transform_step(transform)
                if not op or not isinstance(normalized_transform, dict):
                    continue
                signals.append(
                    DeterministicSignal(
                        category="transform",
                        name=op,
                        path=f"{path}/transform/{idx}",
                        properties=normalized_transform,
                    )
                )

        if "mark" in node and "/config" not in path:
            mark = node["mark"]
            mark_type = None
            mark_settings: Dict[str, Any] = {}
            if isinstance(mark, str):
                mark_type = mark
            elif isinstance(mark, dict):
                mark_type = str(mark.get("type", "unknown"))
                mark_settings = dict(mark)
            if mark_type:
                signals.append(
                    DeterministicSignal(
                        category="mark",
                        name=mark_type,
                        path=f"{path}/mark",
                        properties=mark_settings,
                    )
                )

        if "encoding" in node and isinstance(node["encoding"], dict):
            for channel, channel_def in node["encoding"].items():
                channel_token = _normalize_token(channel)
                if not isinstance(channel_def, (dict, list)):
                    continue
                if isinstance(channel_def, dict):
                    properties = dict(channel_def)
                    signals.append(
                        DeterministicSignal(
                            category="encoding",
                            name=channel,
                            path=f"{path}/encoding/{channel}",
                            properties=properties,
                        )
                    )
                    if "scale" in channel_def:
                        scale_props = (
                            dict(channel_def.get("scale"))
                            if isinstance(channel_def.get("scale"), dict)
                            else {"value": channel_def.get("scale")}
                        )
                        scale_props = _style_props(
                            scale_props,
                            family="scale",
                            target=channel_token,
                            source="encoding_scale",
                            scope="encoding",
                        )
                        signals.append(
                            DeterministicSignal(
                                category="scale",
                                name=channel,
                                path=f"{path}/encoding/{channel}/scale",
                                properties=scale_props,
                            )
                        )
                    if "axis" in channel_def:
                        axis_props = channel_def.get("axis")
                        if isinstance(axis_props, dict):
                            properties = dict(axis_props)
                        else:
                            properties = {"value": axis_props}
                        axis_props = _guide_props(
                            properties,
                            kind="axis",
                            target=channel_token,
                            source="encoding_axis",
                            scope="encoding",
                        )
                        signals.append(
                            DeterministicSignal(
                                category="guide",
                                name=f"axis.{channel}",
                                path=f"{path}/encoding/{channel}/axis",
                                properties=axis_props,
                            )
                        )
                    if "legend" in channel_def:
                        legend_props = channel_def.get("legend")
                        if isinstance(legend_props, dict):
                            properties = dict(legend_props)
                        else:
                            properties = {"value": legend_props}
                        legend_props = _guide_props(
                            properties,
                            kind="legend",
                            target=channel_token,
                            source="encoding_legend",
                            scope="encoding",
                        )
                        signals.append(
                            DeterministicSignal(
                                category="guide",
                                name=f"legend.{channel}",
                                path=f"{path}/encoding/{channel}/legend",
                                properties=legend_props,
                            )
                        )
                    if "title" in channel_def:
                        title_value = channel_def.get("title")
                        if channel_token in AXIS_ENCODING_CHANNELS:
                            title_props = _guide_props(
                                {"title": title_value},
                                kind="axis",
                                target=channel_token,
                                source="encoding_channel_title",
                                scope="encoding",
                            )
                            signals.append(
                                DeterministicSignal(
                                    category="guide",
                                    name=f"axis.{channel}",
                                    path=f"{path}/encoding/{channel}/title",
                                    properties=title_props,
                                )
                            )
                        elif channel_token in {"row", "column", "facet"}:
                            anno_props = _guide_props(
                                {"title": title_value},
                                kind="annotation",
                                target=channel_token,
                                source="encoding_facet_title",
                                scope="encoding",
                            )
                            signals.append(
                                DeterministicSignal(
                                    category="guide",
                                    name=f"annotation.{channel_token}_title",
                                    path=f"{path}/encoding/{channel}/title",
                                    properties=anno_props,
                                )
                            )
                        else:
                            title_props = _guide_props(
                                {"title": title_value},
                                kind="legend",
                                target=channel_token,
                                source="encoding_channel_title",
                                scope="encoding",
                            )
                            signals.append(
                                DeterministicSignal(
                                    category="guide",
                                    name=f"legend.{channel}",
                                    path=f"{path}/encoding/{channel}/title",
                                    properties=title_props,
                                )
                            )
                else:
                    signals.append(
                        DeterministicSignal(
                            category="encoding",
                            name=channel,
                            path=f"{path}/encoding/{channel}",
                            properties={"array_length": len(channel_def)},
                        )
                    )

        for key in COMPOSITION_KEYS:
            if key in node:
                val = node.get(key)
                props: Dict[str, Any] = {}
                if isinstance(val, list):
                    props["count"] = len(val)
                elif isinstance(val, dict):
                    props["keys"] = list(val.keys())
                elif val is not None:
                    props["value"] = val
                signals.append(
                    DeterministicSignal(
                        category="composition",
                        name=key,
                        path=f"{path}/{key}",
                        properties=props,
                    )
                )

        if "projection" in node:
            proj = node["projection"]
            if isinstance(proj, dict):
                props = dict(proj)
                name = str(proj.get("type", "projection"))
            else:
                props = {"value": proj}
                name = "projection"
            props = _style_props(
                props,
                family="coord",
                target=_normalize_token(name),
                source="projection",
                scope="spec",
            )
            signals.append(
                DeterministicSignal(
                    category="coord",
                    name=name,
                    path=f"{path}/projection",
                    properties=props,
                )
            )

        if "config" in node and isinstance(node.get("config"), dict):
            config = node["config"]
            config_path = f"{path}/config"

            for raw_key, raw_value in config.items():
                cfg_path = f"{config_path}/{raw_key}"
                if isinstance(raw_value, dict):
                    cfg_props: Dict[str, Any] = dict(raw_value)
                else:
                    cfg_props = {"value": raw_value}

                axis_target = _axis_config_target(raw_key)
                key_token = _normalize_token(raw_key)

                if axis_target is not None:
                    axis_props = _guide_props(
                        cfg_props,
                        kind="axis",
                        target=axis_target,
                        source=f"config_{key_token}",
                        scope="config",
                    )
                    signals.append(
                        DeterministicSignal(
                            category="guide",
                            name=f"axis.{axis_target}",
                            path=cfg_path,
                            properties=axis_props,
                        )
                    )
                    continue

                if key_token == "title":
                    title_props = _guide_props(
                        cfg_props,
                        kind="title_config",
                        target="default",
                        source="config_title",
                        scope="config",
                    )
                    signals.append(
                        DeterministicSignal(
                            category="guide",
                            name="title.config",
                            path=cfg_path,
                            properties=title_props,
                        )
                    )
                    continue

                if key_token in MARK_CONFIG_TARGETS:
                    mark_props = _style_props(
                        cfg_props,
                        family="mark",
                        target=key_token,
                        source=f"config_mark_{key_token}",
                        scope="config",
                    )
                    signals.append(
                        DeterministicSignal(
                            category="style",
                            name=f"mark.{key_token}",
                            path=cfg_path,
                            properties=mark_props,
                        )
                    )
                    continue

                if key_token == "style":
                    if not isinstance(raw_value, dict):
                        continue
                    for style_name, style_value in raw_value.items():
                        style_path = f"{cfg_path}/{style_name}"
                        if isinstance(style_value, dict):
                            style_cfg = dict(style_value)
                        else:
                            style_cfg = {"value": style_value}
                        style_props = _style_props(
                            style_cfg,
                            family="style",
                            target=_normalize_token(style_name).replace("-", "_"),
                            source="config_style",
                            scope="config",
                        )
                        signals.append(
                            DeterministicSignal(
                                category="style",
                                name=f"style.{style_name}",
                                path=style_path,
                                properties=style_props,
                            )
                        )
                    continue

                if key_token == "view":
                    coord_props = _style_props(
                        cfg_props,
                        family="coord",
                        target="view",
                        source="config_view",
                        scope="config",
                    )
                    signals.append(
                        DeterministicSignal(
                            category="coord",
                            name="view",
                            path=cfg_path,
                            properties=coord_props,
                        )
                    )
                    continue

                if key_token in {"legend", "scale", "range", "mark"}:
                    # Concrete-only authoring policy: skip broad config-level defaults.
                    continue

        if "title" in node and _is_view_level_title_path(path):
            title_obj = node.get("title")
            if isinstance(title_obj, dict):
                title_props = dict(title_obj)
            else:
                title_props = {"text": title_obj}
            title_props = _guide_props(
                title_props,
                kind="title",
                target="chart",
                source="view_title",
                scope="spec",
            )
            signals.append(
                DeterministicSignal(
                    category="guide",
                    name="title",
                    path=f"{path}/title",
                    properties=title_props,
                )
            )

        if "description" in node and _is_view_level_title_path(path):
            description_obj = node.get("description")
            if isinstance(description_obj, str) and description_obj.strip():
                description_props = _guide_props(
                    {"description": description_obj},
                    kind="title",
                    target="chart",
                    source="view_description",
                    scope="spec",
                )
                signals.append(
                    DeterministicSignal(
                        category="guide",
                        name="title",
                        path=f"{path}/description",
                        properties=description_props,
                    )
                )

    return signals


def compact_spec_for_prompt(spec: Dict[str, Any], max_inline_rows: int = 20) -> Dict[str, Any]:
    """Create a prompt-friendly spec snapshot.

    Large inline values are reduced to previews while preserving structure.
    """

    def _compact(node: Any, path: str = "$") -> Any:
        if isinstance(node, dict):
            out: Dict[str, Any] = {}
            for key, value in node.items():
                child_path = f"{path}/{key}"
                if key == "datasets" and isinstance(value, dict):
                    dataset_preview: Dict[str, Any] = {}
                    for dataset_name, dataset_values in value.items():
                        if isinstance(dataset_values, list):
                            dataset_preview[dataset_name] = {
                                "rows": len(dataset_values),
                                "preview": dataset_values[:max_inline_rows],
                                "truncated": len(dataset_values) > max_inline_rows,
                            }
                        else:
                            dataset_preview[dataset_name] = {"value": _safe_preview(dataset_values)}
                    out[key] = dataset_preview
                    continue
                if key == "data" and isinstance(value, dict) and "values" in value and isinstance(value.get("values"), list):
                    data_out = dict(value)
                    values = value.get("values", [])
                    data_out["values"] = values[:max_inline_rows]
                    data_out["values_truncated"] = len(values) > max_inline_rows
                    data_out["values_total_rows"] = len(values)
                    out[key] = data_out
                    continue
                out[key] = _compact(value, child_path)
            return out
        if isinstance(node, list):
            return [_compact(v, f"{path}/{idx}") for idx, v in enumerate(node)]
        return node

    return _compact(spec)


def summarize_signals(signals: List[DeterministicSignal]) -> Dict[str, Any]:
    by_category: Dict[str, Counter[str]] = defaultdict(Counter)
    for signal in signals:
        by_category[signal.category][signal.name] += 1
    return {category: dict(counter) for category, counter in by_category.items()}
