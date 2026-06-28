from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Set, Tuple

import yaml

from contracts import load_taxonomy
from contracts.schemas import DatasetDependency, DeterministicSignal, NormalizedElement


DATA_REFERENCE_KEYS = {
    "field",
    "fields",
    "expr",
    "aggregate",
    "bin",
    "timeUnit",
    "lookup",
    "from",
    "groupby",
    "joinaggregate",
    "window",
    "density",
    "regression",
    "loess",
    "pivot",
    "impute",
    "flatten",
    "sample",
    "sort",
}
DEFAULT_STYLE_PROPERTY_DENYLIST = {
    "occurrences",
    "array_length",
    "value",
    "values",
    "mixed_values",
    "values_present",
    "values_observed",
    "source",
    "target",
    "scope",
    "kind",
    "family",
    "chart_id",
}


@dataclass
class _ElementAccumulator:
    element: NormalizedElement


def load_taxonomy_config(path: str | Path | None = None) -> Dict[str, Any]:
    if path is None:
        return load_taxonomy()
    config_path = Path(path)
    if not config_path.exists():
        return load_taxonomy()
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _analyze_dependency(value: Any) -> DatasetDependency:
    has_data_ref = False
    has_constant = False

    def walk(node: Any, parent_key: str | None = None) -> None:
        nonlocal has_data_ref, has_constant
        if isinstance(node, dict):
            if not node:
                has_constant = True
            for key, child in node.items():
                if key in DATA_REFERENCE_KEYS:
                    has_data_ref = True
                walk(child, key)
            return
        if isinstance(node, list):
            if not node:
                has_constant = True
            for child in node:
                walk(child, parent_key)
            return
        if isinstance(node, str):
            if "datum." in node or "parent." in node:
                has_data_ref = True
            else:
                has_constant = True
            return
        if node is None:
            return
        has_constant = True

    walk(value)
    if has_data_ref and has_constant:
        return "mixed"
    if has_data_ref:
        return "dependent"
    return "agnostic"


def _merge_dependency(current: DatasetDependency, incoming: DatasetDependency) -> DatasetDependency:
    if current == incoming:
        return current
    return "mixed"


def _insert_element(
    accum: Dict[str, _ElementAccumulator],
    *,
    unit_id: str,
    gog_statement: str,
    gog_subclass: str,
    dependency: DatasetDependency,
    path: str,
    settings: Dict[str, Any],
    confidence: float,
) -> None:
    existing = accum.get(unit_id)
    if existing is None:
        accum[unit_id] = _ElementAccumulator(
            element=NormalizedElement(
                unit_id=unit_id,
                gog_statement=gog_statement,  # type: ignore[arg-type]
                gog_subclass=gog_subclass,
                dataset_dependency=dependency,
                settings=dict(settings),
                evidence_paths=[path],
                confidence=confidence,
            )
        )
        return

    merged = existing.element
    merged.dataset_dependency = _merge_dependency(merged.dataset_dependency, dependency)
    if path not in merged.evidence_paths:
        merged.evidence_paths.append(path)
    merged.settings.setdefault("occurrences", 1)
    merged.settings["occurrences"] = int(merged.settings["occurrences"]) + 1
    merged.confidence = min(1.0, max(merged.confidence, confidence))


def _adapter_cfg(taxonomy: Mapping[str, Any]) -> Mapping[str, Any]:
    adapter = taxonomy.get("adapter")
    if isinstance(adapter, dict):
        vega_lite = adapter.get("vega_lite")
        if isinstance(vega_lite, dict):
            return vega_lite
    return {}


def _mapping_cfg(taxonomy: Mapping[str, Any]) -> Mapping[str, Any]:
    mapping = _adapter_cfg(taxonomy).get("mapping")
    if isinstance(mapping, dict):
        return mapping
    return {}


def _authoring_encode_cfg(taxonomy: Mapping[str, Any]) -> Mapping[str, Any]:
    authoring = taxonomy.get("authoring_taxonomy")
    if not isinstance(authoring, dict):
        return {}
    encode = authoring.get("encode")
    if isinstance(encode, dict):
        return encode
    return {}


def _authoring_mark_cfg(taxonomy: Mapping[str, Any]) -> Mapping[str, Any]:
    authoring = taxonomy.get("authoring_taxonomy")
    if not isinstance(authoring, dict):
        return {}
    mark = authoring.get("mark")
    if isinstance(mark, dict):
        return mark
    return {}


def _authoring_style_cfg(taxonomy: Mapping[str, Any]) -> Mapping[str, Any]:
    authoring = taxonomy.get("authoring_taxonomy")
    if not isinstance(authoring, dict):
        return {}
    style = authoring.get("style")
    if isinstance(style, dict):
        return style
    return {}


def _safe_format(template: str, **values: Any) -> str:
    try:
        return template.format(**values)
    except Exception:
        return template


def _normalize_token(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _normalize_property_token(value: Any) -> str:
    token = str(value).strip()
    if not token:
        return ""
    token = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", token)
    token = token.replace(".", "_").replace("-", "_").replace(" ", "_")
    token = re.sub(r"[^a-zA-Z0-9_]+", "_", token)
    token = re.sub(r"_+", "_", token).strip("_").lower()
    return token


def _strip_internal_props(props: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(key): value for key, value in props.items() if not str(key).startswith("__")}


def _style_property_denylist(taxonomy: Mapping[str, Any]) -> Set[str]:
    style_cfg = _authoring_style_cfg(taxonomy)
    configured = style_cfg.get("property_denylist")
    if not isinstance(configured, list):
        return set(DEFAULT_STYLE_PROPERTY_DENYLIST)
    denylist = {_normalize_property_token(item) for item in configured if _normalize_property_token(item)}
    if not denylist:
        return set(DEFAULT_STYLE_PROPERTY_DENYLIST)
    return denylist


def _style_unknown_property_token(taxonomy: Mapping[str, Any]) -> str:
    style_cfg = _authoring_style_cfg(taxonomy)
    token = _normalize_property_token(style_cfg.get("unknown_property_token", "unknown"))
    if token:
        return token
    return "unknown"


def _style_property_payloads(props: Mapping[str, Any], taxonomy: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    denylist = _style_property_denylist(taxonomy)
    payloads: Dict[str, Dict[str, Any]] = {}
    for raw_key, raw_value in props.items():
        prop = _normalize_property_token(raw_key)
        if not prop or prop in denylist:
            continue
        bucket = payloads.setdefault(
            prop,
            {
                "property": prop,
                "source_keys": [],
                "values": [],
            },
        )
        key_text = str(raw_key)
        if key_text not in bucket["source_keys"]:
            bucket["source_keys"].append(key_text)
        bucket["values"].append(raw_value)
    return payloads


def _insert_property_units(
    accum: Dict[str, _ElementAccumulator],
    *,
    props: Mapping[str, Any],
    taxonomy: Mapping[str, Any],
    template: str,
    target: str,
    gog_statement: str,
    gog_subclass: str,
    path: str,
    confidence: float,
) -> None:
    payloads = _style_property_payloads(props, taxonomy)
    if not payloads:
        unknown_prop = _style_unknown_property_token(taxonomy)
        payloads[unknown_prop] = {
            "property": unknown_prop,
            "source_keys": [],
            "values": [],
            "fallback_reason": "no_semantic_style_property",
        }
    for prop, payload in sorted(payloads.items()):
        unit_id = _safe_format(
            template,
            target=target,
            channel=target,
            name=target,
            key=target,
            style_name=target,
            property=prop,
        )
        dependency = _analyze_dependency(payload["values"])
        _insert_element(
            accum,
            unit_id=unit_id,
            gog_statement=gog_statement,
            gog_subclass=gog_subclass,
            dependency=dependency,
            path=f"{path}/{prop}",
            settings=dict(payload),
            confidence=confidence,
        )


def _mark_context_key(path: str) -> str:
    if path.endswith("/mark"):
        return path[: -len("/mark")]
    return path


def _transform_context_key(path: str) -> str:
    marker = "/transform/"
    if marker in path:
        return path.split(marker, 1)[0]
    if path.endswith("/transform"):
        return path[: -len("/transform")]
    return path


def _collect_transforms_by_context(signals: List[DeterministicSignal]) -> Dict[str, Set[str]]:
    transforms_by_context: Dict[str, Set[str]] = {}
    for signal in signals:
        if signal.category != "transform":
            continue
        context = _transform_context_key(signal.path)
        op = _normalize_token(signal.name)
        if not op:
            continue
        transforms_by_context.setdefault(context, set()).add(op)
    return transforms_by_context


def _resolve_mark_type(
    *,
    raw_mark_type: str,
    context_transforms: Set[str],
    mark_cfg: Mapping[str, Any],
) -> Tuple[str | None, str | None]:
    raw = _normalize_token(raw_mark_type)
    mark_type_map = mark_cfg.get("mark_type_map") if isinstance(mark_cfg.get("mark_type_map"), dict) else {}
    allowed_types = {
        _normalize_token(item)
        for item in (mark_cfg.get("allowed_types") or [])
        if _normalize_token(item)
    }

    resolved = _normalize_token(mark_type_map.get(raw, raw))

    derived_rule: str | None = None

    if not allowed_types:
        allowed_types = {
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

    if resolved not in allowed_types:
        return None, None

    return resolved, derived_rule


def map_signals_to_elements(signals: Iterable[DeterministicSignal], taxonomy: Dict[str, Any]) -> List[NormalizedElement]:
    signal_list = list(signals)
    accum: Dict[str, _ElementAccumulator] = {}

    mapping_cfg = _mapping_cfg(taxonomy)
    encode_cfg = _authoring_encode_cfg(taxonomy)
    mark_policy_cfg = _authoring_mark_cfg(taxonomy)

    position_channels = set(str(channel).lower() for channel in (encode_cfg.get("position_channels") or []))
    facet_channels = set(str(channel).lower() for channel in (encode_cfg.get("facet_channels") or []))
    inline_transform_keys = set(str(key) for key in (encode_cfg.get("inline_transform_keys") or []))

    adapter = _adapter_cfg(taxonomy)
    composition_cfg = adapter.get("composition") if isinstance(adapter.get("composition"), dict) else {}
    coord_comp_keys = set(str(key).lower() for key in (composition_cfg.get("coord_keys") or []))
    evidence_comp_keys = set(str(key).lower() for key in (composition_cfg.get("evidence_only_keys") or []))

    guide_cfg = adapter.get("guides") if isinstance(adapter.get("guides"), dict) else {}
    axis_prefix = str(guide_cfg.get("axis_signal_prefix", "axis.")).lower()
    legend_prefix = str(guide_cfg.get("legend_signal_prefix", "legend.")).lower()
    title_name = str(guide_cfg.get("title_signal_name", "title")).lower()
    style_signal_cfg = mapping_cfg.get("style_signal") if isinstance(mapping_cfg.get("style_signal"), dict) else {}

    transform_signal_cfg = mapping_cfg.get("transform_signal") if isinstance(mapping_cfg.get("transform_signal"), dict) else {}
    transform_template = str(transform_signal_cfg.get("template", "transform.apply.{op}"))
    transform_statement = str(transform_signal_cfg.get("gog_statement", "TRANS"))
    transforms_by_context = _collect_transforms_by_context(signal_list)

    for signal in signal_list:
        category = signal.category
        name = signal.name
        path = signal.path
        props = signal.properties or {}

        if category == "data":
            data_cfg = mapping_cfg.get("data_signal") if isinstance(mapping_cfg.get("data_signal"), dict) else {}
            source_map = data_cfg.get("source_kind_to_unit") if isinstance(data_cfg.get("source_kind_to_unit"), dict) else {}
            source_kind = str(props.get("source_kind") or "unknown").lower()
            unit_id = str(source_map.get(source_kind) or source_map.get("unknown") or f"data.source.{source_kind}")
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=str(data_cfg.get("gog_statement", "DATA")),
                gog_subclass="source",
                dependency="dependent",
                path=path,
                settings={"source_kind": source_kind},
                confidence=0.99,
            )
            continue

        if category == "transform":
            op = name.lower()
            if op == "calculate":
                # Defensive guard: calculate should already be reclassified or dropped upstream.
                continue
            unit_id = _safe_format(transform_template, op=op)
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=transform_statement,
                gog_subclass=op,
                dependency="dependent",
                path=path,
                settings={"op": op},
                confidence=0.98,
            )
            continue

        if category == "scale":
            scale_cfg = mapping_cfg.get("scale_signal") if isinstance(mapping_cfg.get("scale_signal"), dict) else {}
            clean_props = _strip_internal_props(props)
            target = _normalize_token(props.get("__target") or name) or _normalize_token(name)
            unit_id = _safe_format(
                str(scale_cfg.get("template", "scale.configure.{channel}")),
                channel=target,
                target=target,
            )
            dependency = _analyze_dependency(clean_props)
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=str(scale_cfg.get("gog_statement", "SCALE")),
                gog_subclass=target,
                dependency=dependency,
                path=path,
                settings=clean_props,
                confidence=0.95,
            )
            emit_property_units = bool(scale_cfg.get("emit_property_units", True))
            if emit_property_units:
                _insert_property_units(
                    accum,
                    props=clean_props,
                    taxonomy=taxonomy,
                    template=str(scale_cfg.get("property_template", "scale.configure.{target}.{property}")),
                    target=target,
                    gog_statement=str(scale_cfg.get("gog_statement", "SCALE")),
                    gog_subclass="scale_property",
                    path=path,
                    confidence=0.94,
                )
            continue

        if category == "coord":
            coord_cfg = mapping_cfg.get("coord_signal") if isinstance(mapping_cfg.get("coord_signal"), dict) else {}
            clean_props = _strip_internal_props(props)
            coord_name = _normalize_token(props.get("__target") or name) or _normalize_token(name)
            unit_id = _safe_format(
                str(coord_cfg.get("template", "coord.configure.{name}")),
                name=coord_name,
                target=coord_name,
            )
            dependency = _analyze_dependency(clean_props)
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=str(coord_cfg.get("gog_statement", "COORD")),
                gog_subclass=coord_name,
                dependency=dependency,
                path=path,
                settings=clean_props,
                confidence=0.95,
            )
            _insert_property_units(
                accum,
                props=clean_props,
                taxonomy=taxonomy,
                template=str(coord_cfg.get("property_template", "coord.configure.{target}.{property}")),
                target=coord_name,
                gog_statement=str(coord_cfg.get("gog_statement", "COORD")),
                gog_subclass="coord_property",
                path=path,
                confidence=0.94,
            )
            continue

        if category == "mark":
            mark_signal_cfg = mapping_cfg.get("mark_signal") if isinstance(mapping_cfg.get("mark_signal"), dict) else {}
            raw_mark_type = _normalize_token(name)
            mark_context = _mark_context_key(path)
            context_transforms = transforms_by_context.get(mark_context, set())
            resolved_mark_type, derived_rule = _resolve_mark_type(
                raw_mark_type=raw_mark_type,
                context_transforms=context_transforms,
                mark_cfg=mark_policy_cfg,
            )
            if not resolved_mark_type:
                continue
            unit_id = _safe_format(
                str(mark_signal_cfg.get("template", "mark.add.{mark_type}")),
                mark_type=resolved_mark_type,
                geometry=resolved_mark_type,
            )
            dependency = _analyze_dependency(props)
            mark_confidence = 0.99
            if derived_rule:
                mark_confidence = 0.97
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=str(mark_signal_cfg.get("gog_statement", "ELEMENT")),
                gog_subclass=resolved_mark_type,
                dependency=dependency,
                path=path,
                settings={
                    **props,
                    "raw_mark_type": raw_mark_type,
                    "resolved_mark_type": resolved_mark_type,
                    "derived_rule": derived_rule,
                    "context_transforms": sorted(context_transforms),
                },
                confidence=mark_confidence,
            )
            continue

        if category == "encoding":
            encoding_cfg = (
                mapping_cfg.get("encoding_signal") if isinstance(mapping_cfg.get("encoding_signal"), dict) else {}
            )
            channel = str(name).lower()
            if channel in facet_channels:
                unit_id = _safe_format(
                    str(encoding_cfg.get("facet_template", "encode.map.facet.{channel}")),
                    channel=channel,
                )
                subclass = "facet"
            elif channel in position_channels:
                unit_id = _safe_format(
                    str(encoding_cfg.get("position_template", "encode.map.position.{channel}")),
                    channel=channel,
                )
                subclass = "position"
            else:
                unit_id = _safe_format(
                    str(encoding_cfg.get("property_template", "encode.map.property.{channel}")),
                    channel=channel,
                )
                subclass = "property"

            dependency = _analyze_dependency(props)
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=str(encoding_cfg.get("gog_statement", "ELEMENT")),
                gog_subclass=subclass,
                dependency=dependency,
                path=path,
                settings=props,
                confidence=0.97,
            )

            for inline_key in inline_transform_keys:
                if inline_key in props:
                    transform_unit = _safe_format(transform_template, op=inline_key)
                    _insert_element(
                        accum,
                        unit_id=transform_unit,
                        gog_statement=transform_statement,
                        gog_subclass=inline_key,
                        dependency="dependent",
                        path=f"{path}/{inline_key}",
                        settings={inline_key: props.get(inline_key)},
                        confidence=0.96,
                    )
            continue

        if category == "guide":
            guide_signal_cfg = mapping_cfg.get("guide_signal") if isinstance(mapping_cfg.get("guide_signal"), dict) else {}
            guide_name = str(name).lower()
            guide_kind = _normalize_token(props.get("__guide_kind"))
            guide_target = _normalize_token(props.get("__target"))
            clean_props = _strip_internal_props(props)

            if guide_kind == "axis" or guide_name.startswith(axis_prefix):
                channel = guide_target or guide_name[len(axis_prefix) :]
                unit_id = _safe_format(
                    str(guide_signal_cfg.get("axis_template", "guide.configure.axis.{target}")),
                    channel=channel,
                    target=channel,
                )
                subclass = "axis"
                property_template = str(
                    guide_signal_cfg.get("axis_property_template", "guide.configure.axis.{target}.{property}")
                )
            elif guide_kind == "legend" or guide_name.startswith(legend_prefix):
                channel = guide_target or guide_name[len(legend_prefix) :]
                unit_id = _safe_format(
                    str(guide_signal_cfg.get("legend_template", "guide.configure.legend.{target}")),
                    channel=channel,
                    target=channel,
                )
                subclass = "legend"
                property_template = str(
                    guide_signal_cfg.get("legend_property_template", "guide.configure.legend.{target}.{property}")
                )
            elif guide_kind == "title_config":
                unit_id = str(guide_signal_cfg.get("title_config_unit", "guide.configure.title"))
                subclass = "title_config"
                property_template = str(
                    guide_signal_cfg.get("title_config_property_template", "guide.configure.title.{property}")
                )
                channel = "title"
            elif guide_kind == "title" or guide_name == title_name:
                unit_id = str(guide_signal_cfg.get("title_unit", "guide.add.title"))
                subclass = "title"
                property_template = str(guide_signal_cfg.get("title_property_template", "guide.add.title.{property}"))
                channel = "title"
            else:
                unit_id = _safe_format(
                    str(guide_signal_cfg.get("annotation_template", "guide.add.annotation.{kind}")),
                    kind=guide_name.replace(".", "_"),
                )
                subclass = "annotation"
                property_template = ""
                channel = guide_target or "annotation"

            dependency = _analyze_dependency(clean_props)
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=str(guide_signal_cfg.get("gog_statement", "GUIDE")),
                gog_subclass=subclass,
                dependency=dependency,
                path=path,
                settings=clean_props,
                confidence=0.95,
            )
            if property_template:
                _insert_property_units(
                    accum,
                    props=clean_props,
                    taxonomy=taxonomy,
                    template=property_template,
                    target=channel,
                    gog_statement=str(guide_signal_cfg.get("gog_statement", "GUIDE")),
                    gog_subclass=f"{subclass}_property",
                    path=path,
                    confidence=0.94,
                )
            continue

        if category == "style":
            clean_props = _strip_internal_props(props)
            style_family = _normalize_token(props.get("__style_family"))
            style_target = _normalize_property_token(props.get("__target") or name) or _normalize_property_token(name)
            if style_family == "mark":
                gog_statement = str(style_signal_cfg.get("mark_gog_statement", "ELEMENT"))
                unit_id = _safe_format(
                    str(style_signal_cfg.get("mark_template", "mark.configure.{target}")),
                    target=style_target,
                    style_name=style_target,
                )
                property_template = str(
                    style_signal_cfg.get("mark_property_template", "mark.configure.{target}.{property}")
                )
                subclass = "mark_config"
            elif style_family == "style":
                gog_statement = str(style_signal_cfg.get("style_gog_statement", "ELEMENT"))
                unit_id = _safe_format(
                    str(style_signal_cfg.get("style_template", "style.configure.{style_name}")),
                    target=style_target,
                    style_name=style_target,
                )
                property_template = str(
                    style_signal_cfg.get("style_property_template", "style.configure.{style_name}.{property}")
                )
                subclass = "style_config"
            else:
                continue

            dependency = _analyze_dependency(clean_props)
            _insert_element(
                accum,
                unit_id=unit_id,
                gog_statement=gog_statement,
                gog_subclass=subclass,
                dependency=dependency,
                path=path,
                settings=clean_props,
                confidence=0.95,
            )
            _insert_property_units(
                accum,
                props=clean_props,
                taxonomy=taxonomy,
                template=property_template,
                target=style_target,
                gog_statement=gog_statement,
                gog_subclass=f"{subclass}_property",
                path=path,
                confidence=0.94,
            )
            continue

        if category == "composition":
            composition_signal_cfg = (
                mapping_cfg.get("composition_signal") if isinstance(mapping_cfg.get("composition_signal"), dict) else {}
            )
            key = str(name).lower()
            if key in coord_comp_keys:
                _insert_element(
                    accum,
                    unit_id=_safe_format(
                        str(composition_signal_cfg.get("coord_template", "coord.configure.{key}")),
                        key=key,
                    ),
                    gog_statement=str(composition_signal_cfg.get("coord_gog_statement", "COORD")),
                    gog_subclass="composition_coord",
                    dependency="agnostic",
                    path=path,
                    settings=props,
                    confidence=0.94,
                )
            if key in evidence_comp_keys:
                _insert_element(
                    accum,
                    unit_id=_safe_format(
                        str(composition_signal_cfg.get("evidence_template", "scene.compose.{key}")),
                        key=key,
                    ),
                    gog_statement=str(composition_signal_cfg.get("evidence_gog_statement", "COORD")),
                    gog_subclass="composition_evidence",
                    dependency="agnostic",
                    path=path,
                    settings=props,
                    confidence=0.9,
                )
            continue

    out = [holder.element for holder in accum.values()]
    out.sort(key=lambda item: item.unit_id)
    return out


def compute_chart_presence_pairs(elements: List[NormalizedElement]) -> List[Tuple[str, str]]:
    unique_units = sorted({element.unit_id for element in elements})
    pairs: List[Tuple[str, str]] = []
    for idx, first in enumerate(unique_units):
        for second in unique_units[idx + 1 :]:
            pairs.append((first, second))
    return pairs
