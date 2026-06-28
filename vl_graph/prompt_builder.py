from __future__ import annotations

import json
from typing import Any, Dict, List

from contracts.schemas import DatasetProfile, NormalizedElement, PromptSections


def _json_block(value: Any, max_chars: int = 12000) -> str:
    text = json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...<truncated>"


def _dataset_profile_payload(dataset_profiles: List[DatasetProfile]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for profile in dataset_profiles:
        out.append(
            {
                "source_path": profile.source_path,
                "source_kind": profile.source_kind,
                "dataset_name": profile.dataset_name,
                "url": profile.url,
                "status": profile.status,
                "error": profile.error,
                "format": profile.format,
                "overall_type": profile.overall_type,
                "row_count_estimate": profile.row_count_estimate,
                "column_count_estimate": profile.column_count_estimate,
                "columns": [
                    {
                        "name": col.name,
                        "inferred_type": col.inferred_type,
                        "non_null_ratio": col.non_null_ratio,
                        "distinct_estimate": col.distinct_estimate,
                        "sample_values": col.sample_values,
                    }
                    for col in profile.columns
                ],
            }
        )
    return out


def _deterministic_elements_payload(elements: List[NormalizedElement]) -> List[Dict[str, Any]]:
    return [
        {
            "unit_id": element.unit_id,
            "gog_statement": element.gog_statement,
            "gog_subclass": element.gog_subclass,
            "dataset_dependency": element.dataset_dependency,
            "settings": element.settings,
            "evidence_paths": element.evidence_paths,
            "confidence": element.confidence,
        }
        for element in elements
    ]


def build_prompt_sections(
    *,
    chart_id: str,
    chart_path: str,
    spec_summary: Dict[str, Any],
    signal_summary: Dict[str, Any],
    compact_spec: Dict[str, Any],
    dataset_profiles: List[DatasetProfile],
    deterministic_elements: List[NormalizedElement],
) -> PromptSections:
    system_prompt = (
        "You are an expert visualization analysis assistant. "
        "Given deterministic extraction from a Vega-Lite chart, produce a final normalized GoG-aligned element list. "
        "Output must strictly match the provided response schema with no extra keys. "
        "Use library-agnostic semantics and preserve evidence paths. "
        "Use action-first unit IDs such as mark.add.*, encode.map.*, transform.apply.*, "
        "scale.configure.*, coord.configure.*, guide.configure.*, guide.add.*, mark.configure.*, style.configure.*, dataset.type.*. "
        "For scale/style families, emit bundle IDs (for example scale.configure.x.domain, guide.configure.axis.x.label_style). "
        "For marks, use only the allowed canonical mark units from the provided vocabulary. "
        "Do not invent or infer non-listed mark IDs. "
        "Keep style units clean and constrained to core+typography properties with valid target/property compatibility. "
        "Do not emit interaction-only canonical units (tooltip/href channels or tooltip-like annotations). "
        "Set needs_followup=true when confidence is insufficient."
    )

    user_payload = {
        "task": {
            "goal": "Validate and refine normalized chart elements for cross-library counting.",
            "constraints": [
                "One chart only.",
                "Respect GoG statements: DATA, TRANS, SCALE, COORD, ELEMENT, GUIDE.",
                "Unit IDs must follow action-first naming and be stable.",
                "ENCODE is represented by encode.map.* units but still maps to GoG ELEMENT statement.",
                "Use exact Vega-Lite channel names for channel-based units (for example x, y, x2, y2). "
                "Do not invent disambiguation suffixes such as x_2, y_3, color_2, or axis.x_2.",
                "Use a unified facet mapping action: always emit encode.map.facet.facet (never encode.map.facet.row or encode.map.facet.column).",
                "Distinguish title scopes: chart/subview title uses guide.add.title.*, "
                "axis/legend title text stays in guide.configure.axis.* or guide.configure.legend.* property units.",
                "Use bundle-based style IDs only (axis/legend/title/coord/mark/style bundles), and do not append literal values to unit_id.",
                "Use bundle-based scale IDs only (type/domain/zero/range/behavior/palette and resolve bundles).",
                "Do not emit coarse scale/style IDs without bundles (for example do not emit scale.configure.x or guide.configure.axis.x).",
                "Allowed mark units: mark.add.arc, mark.add.area, mark.add.bar, mark.add.boxplot, mark.add.circle, "
                "mark.add.errorband, mark.add.errorbar, mark.add.geoshape, mark.add.image, mark.add.line, "
                "mark.add.point, mark.add.rect, mark.add.rule, mark.add.square, mark.add.text, mark.add.tick, mark.add.trail.",
                "Do not emit deprecated, removed, or synthetic mark IDs outside the allowed native Vega-Lite set.",
                "Do not emit transform.apply.calculate. If temporal unit extraction intent is explicit, use transform.apply.timeUnit; otherwise omit the transform.",
                "Do not emit transform.apply.fold, transform.apply.lookup, or transform.apply.pivot.",
                "Do not emit non-facet composition authoring units such as coord.configure.layout.* or coord.configure.repeat.*.",
                "Legend units must use targets in {color,shape,size}.",
                "Axis units must use targets in {x,y}.",
                "Do not emit guide.configure.axis.*.unknown or guide.configure.legend.*.unknown.",
                "Exclude interaction-only units from canonical output: encode.map.property.tooltip, "
                "encode.map.property.href, and guide.add.annotation.* that contains tooltip semantics.",
                "dataset_dependency values must be agnostic/dependent/mixed.",
                "Return overall_confidence in [0,1].",
                "If uncertain, set needs_followup=true and fill uncertainty_reasons.",
            ],
        },
        "chart": {
            "chart_id": chart_id,
            "chart_path": chart_path,
        },
        "sections": {
            "spec_summary": spec_summary,
            "signal_summary": signal_summary,
            "dataset_profiles": _dataset_profile_payload(dataset_profiles),
            "deterministic_elements": _deterministic_elements_payload(deterministic_elements),
            "compact_spec": compact_spec,
        },
    }

    user_prompt = _json_block(user_payload, max_chars=75000)

    return PromptSections(system_prompt=system_prompt, user_prompt=user_prompt)
