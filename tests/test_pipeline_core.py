from __future__ import annotations

import json

import pytest

from vl_graph.aggregate import aggregate_jsonl
from vl_graph.dataset_profile import profile_spec_datasets
from contracts.schemas import DeterministicSignal, NormalizedElement
from contracts.semantic_units import (
    canonicalize_unit_id,
    enforce_deterministic_mark_units,
    enforce_deterministic_style_units,
    normalize_elements_for_semantics,
)
from vl_graph.spec_traversal import extract_deterministic_signals, extract_spec_summary
from vl_graph.taxonomy_mapper import compute_chart_presence_pairs, load_taxonomy_config, map_signals_to_elements


def test_spec_traversal_and_summary() -> None:
    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": [{"a": "x", "b": 1}, {"a": "y", "b": 2}]},
        "mark": "bar",
        "encoding": {
            "x": {"field": "a", "type": "nominal"},
            "y": {"field": "b", "type": "quantitative", "aggregate": "sum"},
            "color": {"value": "red"},
        },
        "title": "demo",
    }

    summary = extract_spec_summary(spec)
    signals = extract_deterministic_signals(spec)

    assert summary["mark_types"]["bar"] == 1
    assert summary["encoding_channels"]["x"] == 1
    assert any(sig.category == "mark" and sig.name == "bar" for sig in signals)
    assert any(sig.category == "guide" and sig.name == "title" for sig in signals)


def test_taxonomy_mapping_and_pairs() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")

    signals = [
        DeterministicSignal(category="mark", name="bar", path="$/mark", properties={}),
        DeterministicSignal(category="encoding", name="x", path="$/encoding/x", properties={"field": "a", "type": "nominal"}),
        DeterministicSignal(category="encoding", name="color", path="$/encoding/color", properties={"value": "red"}),
        DeterministicSignal(category="guide", name="title", path="$/title", properties={"value": "A title"}),
    ]

    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "mark.add.bar" in unit_ids
    assert "encode.map.position.x" in unit_ids
    assert "encode.map.property.color" in unit_ids
    assert "guide.add.title" in unit_ids

    pairs = compute_chart_presence_pairs(elements)
    assert pairs
    assert all(a < b for a, b in pairs)


def test_authoring_semantic_units_are_canonicalized() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    signals = [
        DeterministicSignal(category="composition", name="layer", path="$/layer", properties={}),
        DeterministicSignal(category="mark", name="bar", path="$/mark", properties={}),
        DeterministicSignal(category="data", name="name", path="$/data", properties={"source_kind": "name"}),
        DeterministicSignal(category="encoding", name="x", path="$/encoding/x", properties={"field": "a", "type": "temporal"}),
        DeterministicSignal(
            category="encoding",
            name="tooltip",
            path="$/encoding/tooltip",
            properties={"field": "detail", "type": "nominal"},
        ),
        DeterministicSignal(
            category="guide",
            name="tooltip_annotation",
            path="$/annotation",
            properties={"value": "hover here"},
        ),
    ]

    raw_elements = map_signals_to_elements(signals, taxonomy)
    semantic_elements = normalize_elements_for_semantics(
        raw_elements,
        semantic_mode="authoring",
        taxonomy=taxonomy,
    )
    semantic_ids = {element.unit_id for element in semantic_elements}

    assert canonicalize_unit_id("scene.compose.layer", semantic_mode="authoring") is None
    assert canonicalize_unit_id("data.source.name", semantic_mode="authoring") is None
    assert canonicalize_unit_id("encode.map.property.tooltip", semantic_mode="authoring") is None
    assert canonicalize_unit_id("encode.map.facet.row", semantic_mode="authoring") == "encode.map.facet.facet"
    assert canonicalize_unit_id("encode.map.facet.column", semantic_mode="authoring") == "encode.map.facet.facet"
    assert canonicalize_unit_id("ELEMENT.position.row", semantic_mode="authoring") == "encode.map.facet.facet"
    assert canonicalize_unit_id("encode.map.property.href", semantic_mode="authoring") is None
    assert canonicalize_unit_id("guide.add.annotation.tooltip_title", semantic_mode="authoring") is None
    assert "scene.compose.layer" not in semantic_ids
    assert "data.source.name" not in semantic_ids
    assert "encode.map.property.tooltip" not in semantic_ids
    assert "guide.add.annotation.tooltip_annotation" not in semantic_ids
    assert "mark.add.bar" in semantic_ids
    assert "encode.map.position.x" in semantic_ids


def test_authoring_drops_non_rendering_description_units_but_raw_keeps_them() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    authoring_cases = [
        "guide.add.title.description",
        "guide.configure.title.description",
        "guide.configure.axis.x.description",
        "guide.configure.legend.color.description",
        "mark.configure.bar.description",
        "style.configure.bar.description",
    ]
    for unit_id in authoring_cases:
        assert canonicalize_unit_id(unit_id, semantic_mode="authoring", taxonomy=taxonomy) is None
        assert canonicalize_unit_id(unit_id, semantic_mode="raw", taxonomy=taxonomy) == unit_id


def test_taxonomy_integrity_and_role_ownership() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")

    assert set(taxonomy["gog_reference"]["statements"]) == {"DATA", "TRANS", "SCALE", "COORD", "ELEMENT", "GUIDE"}

    canonical_units = taxonomy["authoring_taxonomy"]["canonical_units"]
    required_units = {
        "dataset_type",
        "mark_add",
        "mark_configure",
        "mark_configure_property",
        "encode_position",
        "encode_property",
        "encode_facet",
        "transform_apply",
        "scale_configure",
        "scale_configure_property",
        "coord_configure",
        "coord_configure_property",
        "guide_axis",
        "guide_axis_property",
        "guide_legend",
        "guide_legend_property",
        "guide_title",
        "guide_title_property",
        "guide_title_configure",
        "guide_title_configure_property",
        "guide_annotation",
        "style_configure",
        "style_configure_property",
    }
    assert required_units.issubset(set(canonical_units.keys()))

    mapping = taxonomy["adapter"]["vega_lite"]["mapping"]
    assert mapping["data_signal"]["gog_statement"] == "DATA"
    assert mapping["transform_signal"]["gog_statement"] == "TRANS"
    assert mapping["scale_signal"]["gog_statement"] == "SCALE"
    assert mapping["coord_signal"]["gog_statement"] == "COORD"
    assert mapping["mark_signal"]["gog_statement"] == "ELEMENT"
    assert mapping["encoding_signal"]["gog_statement"] == "ELEMENT"
    assert mapping["guide_signal"]["gog_statement"] == "GUIDE"
    assert mapping["mark_signal"]["template"] == "mark.add.{mark_type}"
    assert mapping["guide_signal"]["axis_property_template"] == "guide.configure.axis.{target}.{property}"
    assert mapping["guide_signal"]["title_config_unit"] == "guide.configure.title"
    assert mapping["style_signal"]["mark_property_template"] == "mark.configure.{target}.{property}"

    mark_policy = taxonomy["authoring_taxonomy"]["mark"]
    assert "errorbar" in mark_policy["allowed_types"]
    assert "errorband" in mark_policy["allowed_types"]
    assert "boxplot" in mark_policy["allowed_types"]
    assert mark_policy["mark_type_map"]["bar"] == "bar"


def test_encoding_and_axis_are_distinct_units() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "line",
        "encoding": {
            "x": {"field": "date", "type": "temporal", "axis": {"title": "Date"}},
            "y": {"field": "value", "type": "quantitative"},
        },
    }

    signals = extract_deterministic_signals(spec)
    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "encode.map.position.x" in unit_ids
    assert "guide.configure.axis.x" in unit_ids
    assert "encode.map.position.x" != "guide.configure.axis.x"


def test_axis_property_units_and_title_property_units_are_emitted() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "line",
        "encoding": {
            "x": {
                "field": "date",
                "type": "temporal",
                "axis": {"tickCount": 5, "labelFontSize": 12, "title": "Date"},
            },
            "y": {"field": "value", "type": "quantitative"},
        },
        "title": {"text": "Revenue", "subtitle": "By month", "anchor": "start"},
        "config": {"title": {"fontSize": 16}},
    }

    signals = extract_deterministic_signals(spec)
    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "guide.configure.axis.x" in unit_ids
    assert "guide.configure.axis.x.tick_count" in unit_ids
    assert "guide.configure.axis.x.label_font_size" in unit_ids
    assert "guide.configure.axis.x.title" in unit_ids
    assert "guide.add.title" in unit_ids
    assert "guide.add.title.text" in unit_ids
    assert "guide.add.title.subtitle" in unit_ids
    assert "guide.configure.title" in unit_ids
    assert "guide.configure.title.font_size" in unit_ids


def test_encoding_title_context_is_not_misclassified_as_chart_title() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "point",
        "encoding": {
            "x": {"field": "a", "type": "quantitative", "title": "X channel title"},
            "color": {"field": "cat", "type": "nominal", "title": "Legend title"},
        },
    }

    signals = extract_deterministic_signals(spec)
    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "guide.configure.axis.x.title" in unit_ids
    assert "guide.configure.legend.color.title" in unit_ids
    assert "guide.add.title" not in unit_ids


def test_config_style_families_emit_fine_grained_units() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "bar",
        "encoding": {"x": {"field": "a", "type": "nominal"}, "y": {"field": "b", "type": "quantitative"}},
        "config": {
            "axisX": {"titlePadding": 10},
            "title": {"fontSize": 18},
            "bar": {"opacity": 0.7},
            "style": {"guide-label": {"fill": "red"}},
            "view": {"stroke": "black"},
            "scale": {"useUnaggregatedDomain": True},
            "range": {"category": {"scheme": "tableau10"}},
        },
    }

    signals = extract_deterministic_signals(spec)
    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "guide.configure.axis.x.title_padding" in unit_ids
    assert "guide.configure.title.font_size" in unit_ids
    assert "mark.configure.bar.opacity" in unit_ids
    assert "style.configure.guide_label.fill" in unit_ids
    assert "coord.configure.view.stroke" in unit_ids
    assert "scale.configure.default" not in unit_ids
    assert "scale.configure.range" not in unit_ids
    assert "mark.add.bar" in unit_ids


def test_empty_axis_style_emits_unknown_property_unit() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "line",
        "encoding": {
            "x": {"field": "a", "type": "quantitative", "axis": None},
            "y": {"field": "b", "type": "quantitative", "axis": {}},
        },
    }

    signals = extract_deterministic_signals(spec)
    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "guide.configure.axis.x" in unit_ids
    assert "guide.configure.axis.x.unknown" in unit_ids
    assert "guide.configure.axis.y" in unit_ids
    assert "guide.configure.axis.y.unknown" in unit_ids


def test_mark_mapping_uses_native_vega_mark_units() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "layer": [
            {
                "transform": [{"density": "value"}],
                "mark": "line",
                "encoding": {
                    "x": {"field": "value", "type": "quantitative"},
                    "y": {"field": "density", "type": "quantitative"},
                },
            },
            {
                "mark": "point",
                "encoding": {
                    "x": {"field": "value", "type": "quantitative"},
                    "y": {"field": "count", "type": "quantitative"},
                },
            },
            {
                "mark": "errorbar",
                "encoding": {
                    "x": {"field": "category", "type": "nominal"},
                    "y": {"field": "value", "type": "quantitative"},
                },
            },
        ]
    }

    signals = extract_deterministic_signals(spec)
    elements = map_signals_to_elements(signals, taxonomy)
    unit_ids = {el.unit_id for el in elements}

    assert "mark.add.line" in unit_ids
    assert "mark.add.point" in unit_ids  # unaffected layer
    assert "mark.add.errorbar" in unit_ids


def test_mark_canonicalization_rejects_legacy_and_unknown() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    assert canonicalize_unit_id("mark.add.interval", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("mark.add.schema", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("mark.add.path", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("mark.add.weird_mark", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("mark.add.errorbar", semantic_mode="authoring", taxonomy=taxonomy) == "mark.add.errorbar"
    assert canonicalize_unit_id("mark.add.boxplot", semantic_mode="authoring", taxonomy=taxonomy) == "mark.add.boxplot"


def test_position_channel_normalization_and_merge() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")

    assert canonicalize_unit_id("encode.map.position.x_2", semantic_mode="authoring", taxonomy=taxonomy) == "encode.map.position.x2"
    assert canonicalize_unit_id("encode.map.position.y_3", semantic_mode="authoring", taxonomy=taxonomy) == "encode.map.position.y"
    assert canonicalize_unit_id("guide.configure.axis.x_2", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("scale.configure.y_3", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("guide.configure.axis.x.tickCount", semantic_mode="authoring", taxonomy=taxonomy) == "guide.configure.axis.x.formatting"
    assert canonicalize_unit_id("guide.add.title.subtitleFontSize", semantic_mode="authoring", taxonomy=taxonomy) == "guide.add.title.subtitle_style"
    assert canonicalize_unit_id("guide.configure.title.fontSize", semantic_mode="authoring", taxonomy=taxonomy) == "guide.configure.title.typography"
    assert canonicalize_unit_id("style.configure.guide-label.fill", semantic_mode="authoring", taxonomy=taxonomy) == "style.configure.guide_label.paint"
    assert canonicalize_unit_id("guide.configure.axis.x.tick_count.5", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("guide.configure.legend.tooltip.title", semantic_mode="authoring", taxonomy=taxonomy) is None

    elements = [
        NormalizedElement(
            unit_id="encode.map.position.x2",
            gog_statement="ELEMENT",
            gog_subclass="position",
            dataset_dependency="dependent",
            settings={},
            evidence_paths=["$/encoding/x2"],
            confidence=0.9,
        ),
        NormalizedElement(
            unit_id="encode.map.position.x_2",
            gog_statement="ELEMENT",
            gog_subclass="position",
            dataset_dependency="agnostic",
            settings={},
            evidence_paths=["$/encoding/x_2"],
            confidence=0.8,
        ),
    ]
    normalized = normalize_elements_for_semantics(elements, semantic_mode="authoring", taxonomy=taxonomy)

    assert len(normalized) == 1
    assert normalized[0].unit_id == "encode.map.position.x2"
    assert normalized[0].dataset_dependency == "mixed"
    assert "$/encoding/x2" in normalized[0].evidence_paths
    assert "$/encoding/x_2" in normalized[0].evidence_paths


def test_calculate_year_expression_reclassified_to_timeunit_signal() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "line",
        "transform": [{"calculate": "year(datum.Date)", "as": "Date_year"}],
        "encoding": {
            "x": {"field": "Date_year", "type": "temporal"},
            "y": {"field": "value", "type": "quantitative"},
        },
    }

    signals = extract_deterministic_signals(spec)
    assert any(sig.category == "transform" and sig.name == "timeUnit" for sig in signals)
    assert all(not (sig.category == "transform" and sig.name == "calculate") for sig in signals)

    elements = map_signals_to_elements(signals, taxonomy)
    semantic_elements = normalize_elements_for_semantics(
        elements,
        semantic_mode="authoring",
        taxonomy=taxonomy,
    )
    unit_ids = {element.unit_id for element in semantic_elements}
    assert "transform.apply.timeUnit" in unit_ids
    assert "transform.apply.calculate" not in unit_ids


def test_non_temporal_calculate_expression_is_omitted() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    spec = {
        "mark": "point",
        "transform": [{"calculate": "datum.A + datum.B", "as": "sum_ab"}],
        "encoding": {
            "x": {"field": "A", "type": "quantitative"},
            "y": {"field": "B", "type": "quantitative"},
        },
    }

    signals = extract_deterministic_signals(spec)
    assert all(sig.category != "transform" for sig in signals)

    elements = map_signals_to_elements(signals, taxonomy)
    semantic_elements = normalize_elements_for_semantics(
        elements,
        semantic_mode="authoring",
        taxonomy=taxonomy,
    )
    unit_ids = {element.unit_id for element in semantic_elements}
    assert "transform.apply.calculate" not in unit_ids
    assert "transform.apply.timeUnit" not in unit_ids


def test_canonicalization_rejects_transform_apply_calculate() -> None:
    taxonomy = load_taxonomy_config("config/gog_taxonomy.yaml")
    assert canonicalize_unit_id("transform.apply.calculate", semantic_mode="authoring", taxonomy=taxonomy) is None
    assert canonicalize_unit_id("TRANS.calculate", semantic_mode="authoring", taxonomy=taxonomy) is None


def test_mark_overlap_guardrail_bar_only_drops_rect() -> None:
    deterministic_elements = [
        NormalizedElement(
            unit_id="mark.add.bar",
            gog_statement="ELEMENT",
            gog_subclass="bar",
            dataset_dependency="agnostic",
            settings={"raw_mark_type": "bar"},
            evidence_paths=["$/mark"],
            confidence=0.99,
        )
    ]
    llm_elements = [
        NormalizedElement(
            unit_id="mark.add.bar",
            gog_statement="ELEMENT",
            gog_subclass="bar",
            dataset_dependency="agnostic",
            settings={},
            evidence_paths=["$/mark"],
            confidence=0.95,
        ),
        NormalizedElement(
            unit_id="mark.add.rect",
            gog_statement="ELEMENT",
            gog_subclass="rect",
            dataset_dependency="agnostic",
            settings={},
            evidence_paths=["$/mark"],
            confidence=0.6,
        ),
        NormalizedElement(
            unit_id="encode.map.position.x",
            gog_statement="ELEMENT",
            gog_subclass="position",
            dataset_dependency="dependent",
            settings={},
            evidence_paths=["$/encoding/x"],
            confidence=0.9,
        ),
    ]

    reconciled = enforce_deterministic_mark_units(llm_elements, deterministic_elements)
    ids = {item.unit_id for item in reconciled}
    assert "mark.add.bar" in ids
    assert "mark.add.rect" not in ids
    assert "encode.map.position.x" in ids


def test_mark_overlap_guardrail_keeps_explicit_rect() -> None:
    deterministic_elements = [
        NormalizedElement(
            unit_id="mark.add.bar",
            gog_statement="ELEMENT",
            gog_subclass="bar",
            dataset_dependency="agnostic",
            settings={"raw_mark_type": "bar"},
            evidence_paths=["$/layer/0/mark"],
            confidence=0.99,
        ),
        NormalizedElement(
            unit_id="mark.add.rect",
            gog_statement="ELEMENT",
            gog_subclass="rect",
            dataset_dependency="agnostic",
            settings={"raw_mark_type": "rect"},
            evidence_paths=["$/layer/1/mark"],
            confidence=0.99,
        ),
    ]
    llm_elements = [
        NormalizedElement(
            unit_id="mark.add.bar",
            gog_statement="ELEMENT",
            gog_subclass="bar",
            dataset_dependency="agnostic",
            settings={},
            evidence_paths=["$/layer/0/mark"],
            confidence=0.95,
        )
    ]

    reconciled = enforce_deterministic_mark_units(llm_elements, deterministic_elements)
    ids = {item.unit_id for item in reconciled}
    assert "mark.add.bar" in ids
    assert "mark.add.rect" in ids


def test_style_overlap_guardrail_drops_hallucinated_style_units() -> None:
    deterministic_elements = [
        NormalizedElement(
            unit_id="guide.configure.axis.x.tick_count",
            gog_statement="GUIDE",
            gog_subclass="axis_property",
            dataset_dependency="agnostic",
            settings={"property": "tick_count"},
            evidence_paths=["$/encoding/x/axis/tickCount"],
            confidence=0.95,
        )
    ]
    llm_elements = [
        NormalizedElement(
            unit_id="guide.configure.axis.x.tick_count",
            gog_statement="GUIDE",
            gog_subclass="axis_property",
            dataset_dependency="agnostic",
            settings={"property": "tick_count"},
            evidence_paths=["$/encoding/x/axis/tickCount"],
            confidence=0.9,
        ),
        NormalizedElement(
            unit_id="guide.configure.axis.x.label_font_size",
            gog_statement="GUIDE",
            gog_subclass="axis_property",
            dataset_dependency="agnostic",
            settings={"property": "label_font_size"},
            evidence_paths=["$/encoding/x/axis/labelFontSize"],
            confidence=0.7,
        ),
    ]

    reconciled = enforce_deterministic_style_units(llm_elements, deterministic_elements)
    ids = {item.unit_id for item in reconciled}
    assert "guide.configure.axis.x.tick_count" in ids
    assert "guide.configure.axis.x.label_font_size" not in ids


def test_dataset_profile_inline_and_unresolved_name(tmp_path) -> None:
    spec = {
        "data": {"values": [{"date": "2024-01-01", "value": 10}, {"date": "2024-01-02", "value": 20}]},
        "layer": [{"data": {"name": "missing-dataset"}, "mark": "line"}],
    }

    profiles = profile_spec_datasets(spec, cache_db_path=tmp_path / "cache.sqlite")
    assert len(profiles) >= 2

    inline = [p for p in profiles if p.source_kind == "values"]
    assert inline
    assert inline[0].status == "ok"
    assert inline[0].overall_type in {"time-series", "tabular"}

    unresolved = [p for p in profiles if p.source_kind == "name"]
    assert unresolved
    assert unresolved[0].status == "unresolved"


def test_dataset_profile_url_failure_is_partial(tmp_path, monkeypatch) -> None:
    import requests

    def _raise_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout("timeout")

    monkeypatch.setattr("vl_graph.dataset_profile.requests.get", _raise_timeout)

    spec = {"data": {"url": "https://example.com/data.csv"}, "mark": "line"}
    profiles = profile_spec_datasets(spec, cache_db_path=tmp_path / "cache.sqlite")

    assert len(profiles) == 1
    assert profiles[0].source_kind == "url"
    assert profiles[0].status == "failed"
    assert "Timeout" in (profiles[0].error or "")


def test_dataset_profile_handles_object_sample_values(tmp_path) -> None:
    spec = {
        "data": {
            "values": [
                {"id": 1, "props": {"a": 1, "b": 2}},
                {"id": 2, "props": {"a": 1, "b": 2}},
                {"id": 3, "props": {"a": 2, "b": 3}},
            ]
        },
        "mark": "point",
        "encoding": {"x": {"field": "id", "type": "quantitative"}},
    }

    profiles = profile_spec_datasets(spec, cache_db_path=tmp_path / "cache.sqlite")
    assert profiles
    cols = {col.name: col for col in profiles[0].columns}
    assert "props" in cols
    assert cols["props"].inferred_type == "object"
    assert len(cols["props"].sample_values) >= 1


def test_dataset_profile_classifies_high_cardinality_string_as_text(tmp_path) -> None:
    rows = [{"Name": f"car_{idx}", "Origin": "USA" if idx % 3 == 0 else "Europe", "Value": idx} for idx in range(140)]
    spec = {
        "data": {"values": rows},
        "mark": "point",
        "encoding": {"x": {"field": "Value", "type": "quantitative"}},
    }
    profiles = profile_spec_datasets(spec, cache_db_path=tmp_path / "cache.sqlite")
    assert profiles
    cols = {col.name: col for col in profiles[0].columns}
    assert cols["Name"].inferred_type == "text"
    assert cols["Origin"].inferred_type == "categorical"


def test_aggregate_chart_presence(tmp_path) -> None:
    row1 = {
        "chart_id": "a",
        "normalized_elements": [
            {"unit_id": "encode.map.position.x", "dataset_dependency": "dependent", "settings": {}},
            {"unit_id": "encode.map.position.y", "dataset_dependency": "dependent", "settings": {}},
            {"unit_id": "encode.map.position.x", "dataset_dependency": "dependent", "settings": {}},
        ],
        "cooccurrence_pairs": [
            {"element_a": "encode.map.position.x", "element_b": "encode.map.position.y"},
            {"element_a": "encode.map.position.x", "element_b": "encode.map.position.y"},
        ],
        "dataset_profiles": [],
    }
    row2 = {
        "chart_id": "b",
        "normalized_elements": [
            {"unit_id": "encode.map.position.x", "dataset_dependency": "dependent", "settings": {}},
        ],
        "cooccurrence_pairs": [],
        "dataset_profiles": [],
    }

    jsonl_path = tmp_path / "results.jsonl"
    jsonl_path.write_text(json.dumps(row1) + "\n" + json.dumps(row2) + "\n", encoding="utf-8")

    agg = aggregate_jsonl(jsonl_path)
    assert agg.element_frequency["encode.map.position.x"] == 2
    assert agg.element_frequency["encode.map.position.y"] == 1
    assert agg.pair_cooccurrence["encode.map.position.x||encode.map.position.y"] == 1
