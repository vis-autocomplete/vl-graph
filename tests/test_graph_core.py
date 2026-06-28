from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vl_graph.graph_core import (  # noqa: E402
    aggregate_presence,
    build_graph_data_from_rows,
    canonicalize_unit_id,
    is_parallel_relation,
    load_report_rows,
    node_text_metadata,
    orient_pair,
)


def _sample_row(node_ids, pairs, dataset_types=None):
    row = {
        "normalized_elements": [{"unit_id": node_id} for node_id in node_ids],
        "cooccurrence_pairs": [{"element_a": a, "element_b": b} for a, b in pairs],
    }
    if dataset_types is not None:
        row["dataset_profiles"] = [{"overall_type": dataset_type} for dataset_type in dataset_types]
    return row


def _is_dag(nodes, edges):
    indegree = {node: 0 for node in nodes}
    adjacency = {node: [] for node in nodes}
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        indegree[target] += 1
        adjacency[source].append(target)

    queue = [node for node, degree in indegree.items() if degree == 0]
    seen = 0
    while queue:
        current = queue.pop()
        seen += 1
        for nxt in adjacency[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return seen == len(nodes)


def test_presence_counting_is_chart_presence_based():
    row1 = _sample_row(
        node_ids=["encode.map.position.x", "encode.map.position.x", "encode.map.position.y"],
        pairs=[
            ("encode.map.position.x", "encode.map.position.y"),
            ("encode.map.position.y", "encode.map.position.x"),
            ("encode.map.position.x", "encode.map.position.y"),
        ],
    )
    row2 = _sample_row(
        node_ids=["encode.map.position.x"],
        pairs=[("encode.map.position.x", "encode.map.position.y")],
    )

    node_frequency, pair_weight = aggregate_presence([row1, row2])
    assert node_frequency["encode.map.position.x"] == 2
    assert node_frequency["encode.map.position.y"] == 1
    assert pair_weight[("encode.map.position.x", "encode.map.position.y")] == 2


def test_authoring_semantics_drop_low_level_and_canonicalize_units():
    assert canonicalize_unit_id("scene.compose.layer", semantic_mode="authoring") is None
    assert canonicalize_unit_id("data.source.name.data-1234", semantic_mode="authoring") is None
    assert canonicalize_unit_id("DATASET.type.unknown", semantic_mode="authoring") is None
    assert canonicalize_unit_id("ELEMENT.geometry.interval.bar", semantic_mode="authoring") == "mark.add.bar"
    assert canonicalize_unit_id("mark.add.schema", semantic_mode="authoring") is None
    assert canonicalize_unit_id("mark.add.path", semantic_mode="authoring") is None
    assert canonicalize_unit_id("mark.add.unmappedthing", semantic_mode="authoring") is None
    assert canonicalize_unit_id("ELEMENT.position.x.date", semantic_mode="authoring") == "encode.map.position.x"
    assert canonicalize_unit_id("encode.map.position.x_2", semantic_mode="authoring") == "encode.map.position.x2"
    assert canonicalize_unit_id("encode.map.position.y_3", semantic_mode="authoring") == "encode.map.position.y"
    assert canonicalize_unit_id("GUIDE.axis.x", semantic_mode="authoring") is None
    assert canonicalize_unit_id("guide.configure.axis.x_2", semantic_mode="authoring") is None
    assert canonicalize_unit_id("guide.configure.axis.x.tickCount", semantic_mode="authoring") == "guide.configure.axis.x.formatting"
    assert canonicalize_unit_id("guide.configure.axis.x.unknown", semantic_mode="authoring") is None
    assert canonicalize_unit_id("guide.add.title.subtitle", semantic_mode="authoring") == "guide.add.title.content"
    assert canonicalize_unit_id("guide.configure.title.fontSize", semantic_mode="authoring") == "guide.configure.title.typography"
    assert canonicalize_unit_id("mark.configure.default.opacity", semantic_mode="authoring") is None
    assert canonicalize_unit_id("mark.configure.bar.opacity", semantic_mode="authoring") == "mark.configure.bar.paint"
    assert canonicalize_unit_id("style.configure.guide-label.fill", semantic_mode="authoring") == "style.configure.guide_label.paint"
    assert canonicalize_unit_id("guide.configure.axis.x.tick_count.5", semantic_mode="authoring") is None
    assert canonicalize_unit_id("guide.configure.legend.tooltip.title", semantic_mode="authoring") is None
    assert canonicalize_unit_id("TRANS.aggregate", semantic_mode="authoring") == "transform.apply.aggregate"
    assert canonicalize_unit_id("encode.map.property.tooltip", semantic_mode="authoring") is None
    assert canonicalize_unit_id("encode.map.property.href", semantic_mode="authoring") is None


def test_graph_authoring_collapses_legacy_facet_ids_to_unified_node():
    rows = [
        _sample_row(
            node_ids=[
                "mark.add.point",
                "encode.map.position.x",
                "encode.map.facet.row",
                "encode.map.facet.column",
                "encode.map.facet.facet",
            ],
            pairs=[
                ("mark.add.point", "encode.map.position.x"),
                ("encode.map.position.x", "encode.map.facet.row"),
                ("encode.map.position.x", "encode.map.facet.column"),
                ("encode.map.position.x", "encode.map.facet.facet"),
            ],
            dataset_types=["tabular"],
        )
    ]
    graph = build_graph_data_from_rows(rows=rows, reports_scanned=1, top_n_default=120, quantile_bins=4)
    node_ids = {node["id"] for node in graph["nodes"]}
    assert "encode.map.facet.facet" in node_ids
    assert "encode.map.facet.row" not in node_ids
    assert "encode.map.facet.column" not in node_ids


def test_orient_pair_rules_mark_frequency_and_lexicographic():
    freq = {
        "dataset.type.tabular": 4,
        "mark.add.point": 2,
        "encode.map.position.x": 10,
        "guide.configure.axis.x": 10,
        "guide.configure.axis.y": 10,
    }

    assert orient_pair("dataset.type.tabular", "mark.add.point", freq) == (
        "dataset.type.tabular",
        "mark.add.point",
        "dataset_type_to_mark",
    )

    assert orient_pair("mark.add.point", "encode.map.position.x", freq) == (
        "mark.add.point",
        "encode.map.position.x",
        "mark_first",
    )
    assert orient_pair("encode.map.position.x", "mark.add.point", freq) == (
        "mark.add.point",
        "encode.map.position.x",
        "mark_first",
    )
    assert orient_pair("encode.map.position.x", "guide.configure.axis.x", freq) == (
        "encode.map.position.x",
        "guide.configure.axis.x",
        "lexicographic_tie",
    )
    assert orient_pair("guide.configure.axis.y", "guide.configure.axis.x", freq) == (
        "guide.configure.axis.x",
        "guide.configure.axis.y",
        "lexicographic_tie",
    )


def test_parallel_relation_rule_uses_50pct_frequency_gap():
    freq = {
        "encode.map.position.x": 4,
        "encode.map.property.color": 3,
        "transform.apply.aggregate": 1,
    }
    assert is_parallel_relation("encode.map.position.x", "encode.map.property.color", freq)
    assert not is_parallel_relation("encode.map.position.x", "transform.apply.aggregate", freq)


def test_graph_levels_respect_fixed_layers_with_parallel_edges():
    rows = [
        _sample_row(
            node_ids=[
                "mark.add.line",
                "encode.map.position.x",
                "encode.map.position.y",
                "encode.map.property.color",
                "guide.configure.axis.x",
                "transform.apply.aggregate",
            ],
            pairs=[
                ("mark.add.line", "encode.map.position.x"),
                ("encode.map.position.x", "encode.map.position.y"),
                ("encode.map.position.y", "encode.map.property.color"),
                ("encode.map.property.color", "guide.configure.axis.x"),
                ("encode.map.position.y", "guide.configure.axis.x"),
                ("guide.configure.axis.x", "transform.apply.aggregate"),
            ],
            dataset_types=["tabular"],
        ),
        _sample_row(
            node_ids=["mark.add.point", "encode.map.position.x", "encode.map.property.color"],
            pairs=[
                ("mark.add.point", "encode.map.position.x"),
                ("encode.map.position.x", "encode.map.property.color"),
            ],
            dataset_types=["tabular"],
        ),
    ]
    graph = build_graph_data_from_rows(rows=rows, reports_scanned=2, top_n_default=120, quantile_bins=4)
    nodes = graph["nodes"]
    edges = graph["edges"]

    for node in nodes:
        if node["id"].startswith("dataset.type."):
            assert node["topo_level"] == 1
        elif node["id"].startswith("mark.add."):
            assert node["topo_level"] == 2
        elif node["id"].startswith("encode.map.position."):
            assert node["topo_level"] == 3
        elif node["id"].startswith("encode.map.property."):
            assert node["topo_level"] == 4
        else:
            assert 5 <= node["topo_level"] <= 8  # quantile bins=4 -> L5..L8

    assert any(edge["direction_reason"] == "parallel_relation" for edge in edges)
    assert any(edge["source"] == "dataset.type.tabular" and edge["target"].startswith("mark.add.") for edge in edges)
    assert any(
        edge["source"] == "encode.map.position.x"
        and edge["target"] == "encode.map.property.color"
        and edge["direction_reason"] == "parallel_relation"
        for edge in edges
    )
    assert any(
        edge["source"] == "encode.map.property.color"
        and edge["target"] == "encode.map.position.x"
        and edge["direction_reason"] == "parallel_relation"
        for edge in edges
    )


def test_parallel_relation_emits_bidirectional_edges():
    rows = [
        _sample_row(
            node_ids=["encode.map.position.x", "encode.map.property.color"],
            pairs=[("encode.map.position.x", "encode.map.property.color")],
            dataset_types=["tabular"],
        ),
        _sample_row(
            node_ids=["encode.map.position.x", "encode.map.property.color"],
            pairs=[("encode.map.position.x", "encode.map.property.color")],
            dataset_types=["time-series"],
        ),
    ]
    graph = build_graph_data_from_rows(rows=rows, reports_scanned=2, top_n_default=120, quantile_bins=4)
    edges = [
        edge
        for edge in graph["edges"]
        if edge["pair_key"] == "encode.map.position.x||encode.map.property.color"
    ]
    assert len(edges) == 2
    assert all(edge["direction_reason"] == "parallel_relation" for edge in edges)
    assert {edge["source"] for edge in edges} == {"encode.map.position.x", "encode.map.property.color"}
    assert {edge["target"] for edge in edges} == {"encode.map.position.x", "encode.map.property.color"}


def test_load_report_rows_skips_malformed_files(tmp_path):
    good = {
        "chart_id": "vl_ok",
        "normalized_elements": [{"unit_id": "encode.map.position.x"}],
        "cooccurrence_pairs": [],
    }
    (tmp_path / "a.analysis.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "b.analysis.json").write_text("{not valid json", encoding="utf-8")

    scanned, rows = load_report_rows(tmp_path)
    assert scanned == 2
    assert len(rows) == 1
    assert rows[0]["chart_id"] == "vl_ok"


def test_raw_mode_keeps_low_level_nodes():
    row = _sample_row(
        node_ids=["scene.compose.layer", "mark.add.interval.bar"],
        pairs=[("scene.compose.layer", "mark.add.interval.bar")],
    )

    node_frequency_raw, pair_weight_raw = aggregate_presence([row], semantic_mode="raw")
    assert "scene.compose.layer" in node_frequency_raw
    assert ("mark.add.interval.bar", "scene.compose.layer") in pair_weight_raw

    node_frequency_authoring, pair_weight_authoring = aggregate_presence([row], semantic_mode="authoring")
    assert "scene.compose.layer" not in node_frequency_authoring
    assert "mark.add.bar" in node_frequency_authoring
    assert len(pair_weight_authoring) == 0


def test_authoring_mode_excludes_data_source_units():
    row = _sample_row(
        node_ids=["data.source.url", "mark.add.line", "encode.map.position.x"],
        pairs=[("data.source.url", "mark.add.line"), ("mark.add.line", "encode.map.position.x")],
        dataset_types=["tabular"],
    )
    node_frequency, pair_weight = aggregate_presence([row], semantic_mode="authoring")

    assert "data.source.url" not in node_frequency
    assert "dataset.type.tabular" in node_frequency
    assert ("dataset.type.tabular", "mark.add.line") in pair_weight


def test_authoring_mode_excludes_unknown_dataset_type():
    row = _sample_row(
        node_ids=["mark.add.line", "encode.map.position.x"],
        pairs=[("mark.add.line", "encode.map.position.x")],
        dataset_types=["unknown", "tabular", "", "inline_values"],
    )
    node_frequency, pair_weight = aggregate_presence([row], semantic_mode="authoring")

    assert "dataset.type.unknown" not in node_frequency
    assert "dataset.type.inline_values" not in node_frequency
    assert "dataset.type.tabular" in node_frequency
    assert ("dataset.type.tabular", "mark.add.line") in pair_weight


def test_canonical_filter_rejects_noisy_units():
    row = _sample_row(
        node_ids=[
            "dataset.type.inline_values",
            "guide.add.axis_title",
            "encode.map.property.tooltip",
            "encode.map.property.href",
            "guide.add.annotation.tooltip_title",
            "guide.configure.legend.tooltip.title",
            "mark.add.line",
            "encode.map.position.x",
            "encode.map.property.color",
            "guide.add.annotation.axis_title",
        ],
        pairs=[
            ("dataset.type.inline_values", "mark.add.line"),
            ("mark.add.line", "encode.map.position.x"),
            ("encode.map.position.x", "encode.map.property.color"),
            ("encode.map.property.color", "guide.add.axis_title"),
            ("encode.map.property.color", "encode.map.property.tooltip"),
            ("encode.map.property.color", "guide.add.annotation.axis_title"),
            ("encode.map.property.color", "guide.add.annotation.tooltip_title"),
            ("encode.map.property.color", "guide.configure.legend.tooltip.title"),
        ],
        dataset_types=["tabular", "inline_values"],
    )
    node_frequency, pair_weight = aggregate_presence([row], semantic_mode="authoring")

    assert "dataset.type.inline_values" not in node_frequency
    assert "guide.add.axis_title" not in node_frequency
    assert "encode.map.property.tooltip" not in node_frequency
    assert "encode.map.property.href" not in node_frequency
    assert "guide.add.annotation.tooltip_title" not in node_frequency
    assert "guide.configure.legend.tooltip.title" not in node_frequency
    assert "mark.add.line" in node_frequency
    assert "guide.add.annotation.axis_title" in node_frequency
    assert ("dataset.type.inline_values", "mark.add.line") not in pair_weight


def test_fine_grained_style_nodes_survive_canonical_filtering():
    row = _sample_row(
        node_ids=[
            "mark.add.line",
            "encode.map.position.x",
            "guide.configure.axis.x",
                "guide.configure.axis.x.formatting",
                "guide.add.title.content",
                "guide.configure.title.typography",
                "scale.configure.x.domain",
                "coord.configure.view.stroke",
                "mark.configure.bar.paint",
                "style.configure.guide_label.paint",
            ],
            pairs=[
                ("mark.add.line", "encode.map.position.x"),
                ("encode.map.position.x", "guide.configure.axis.x.formatting"),
                ("encode.map.position.x", "scale.configure.x.domain"),
                ("guide.add.title.content", "guide.configure.title.typography"),
                ("mark.configure.bar.paint", "style.configure.guide_label.paint"),
            ],
            dataset_types=["tabular"],
        )
    node_frequency, pair_weight = aggregate_presence([row], semantic_mode="authoring")

    assert "guide.configure.axis.x" not in node_frequency
    assert "guide.configure.axis.x.formatting" in node_frequency
    assert "guide.add.title.content" in node_frequency
    assert "guide.configure.title.typography" in node_frequency
    assert "scale.configure.x.domain" in node_frequency
    assert "coord.configure.view.stroke" in node_frequency
    assert "mark.configure.bar.paint" in node_frequency
    assert "style.configure.guide_label.paint" in node_frequency
    assert ("encode.map.position.x", "scale.configure.x.domain") in pair_weight


def test_style_unknown_property_nodes_are_kept_for_graph() -> None:
    row = _sample_row(
        node_ids=[
            "mark.add.line",
            "encode.map.position.x",
            "guide.configure.axis.x",
            "guide.configure.axis.x.unknown",
        ],
        pairs=[
            ("mark.add.line", "encode.map.position.x"),
            ("encode.map.position.x", "guide.configure.axis.x.unknown"),
        ],
        dataset_types=["tabular"],
    )
    node_frequency, pair_weight = aggregate_presence([row], semantic_mode="authoring")

    assert "guide.configure.axis.x" not in node_frequency
    assert "guide.configure.axis.x.unknown" not in node_frequency
    assert ("encode.map.position.x", "guide.configure.axis.x.unknown") not in pair_weight


def test_mark_aliases_are_dropped_for_graph_authoring():
    row = _sample_row(
        node_ids=[
            "mark.add.interval",
            "mark.add.schema",
            "mark.add.path",
            "mark.add.weird_custom_mark",
            "encode.map.position.x",
        ],
        pairs=[
            ("mark.add.interval", "encode.map.position.x"),
            ("mark.add.schema", "encode.map.position.x"),
            ("mark.add.path", "encode.map.position.x"),
            ("mark.add.weird_custom_mark", "encode.map.position.x"),
        ],
        dataset_types=["tabular"],
    )
    node_frequency, pair_weight = aggregate_presence([row], semantic_mode="authoring")

    assert "mark.add.bar" not in node_frequency
    assert "mark.add.boxplot" not in node_frequency
    assert "mark.add.arc" not in node_frequency
    assert "mark.add.interval" not in node_frequency
    assert "mark.add.schema" not in node_frequency
    assert "mark.add.path" not in node_frequency
    assert all("mark.add." not in edge[0] and "mark.add." not in edge[1] for edge in pair_weight)


def test_rest_nodes_use_quantile_levels_after_l4():
    rows = [
        _sample_row(
            node_ids=[
                "mark.add.line",
                "encode.map.position.x",
                "encode.map.property.color",
                "transform.apply.aggregate",
                "scale.configure.color.type",
                "coord.configure.view.stroke",
                "guide.configure.legend.color.title_style",
            ],
            pairs=[
                ("mark.add.line", "encode.map.position.x"),
                ("encode.map.position.x", "encode.map.property.color"),
                ("encode.map.property.color", "transform.apply.aggregate"),
                ("encode.map.property.color", "scale.configure.color.type"),
                ("encode.map.property.color", "coord.configure.view.stroke"),
                ("encode.map.property.color", "guide.configure.legend.color.title_style"),
            ],
            dataset_types=["tabular"],
        ),
        _sample_row(
            node_ids=[
                "mark.add.line",
                "encode.map.position.x",
                "encode.map.property.color",
                "transform.apply.aggregate",
            ],
            pairs=[
                ("mark.add.line", "encode.map.position.x"),
                ("encode.map.position.x", "encode.map.property.color"),
                ("encode.map.property.color", "transform.apply.aggregate"),
            ],
            dataset_types=["tabular"],
        ),
    ]

    graph = build_graph_data_from_rows(rows=rows, reports_scanned=2, top_n_default=120, quantile_bins=3)
    by_id = {node["id"]: node for node in graph["nodes"]}

    assert by_id["dataset.type.tabular"]["topo_level"] == 1
    assert by_id["mark.add.line"]["topo_level"] == 2
    assert by_id["encode.map.position.x"]["topo_level"] == 3
    assert by_id["encode.map.property.color"]["topo_level"] == 4

    rest_ids = [
        "transform.apply.aggregate",
        "scale.configure.color.type",
        "coord.configure.view.stroke",
        "guide.configure.legend.color.title_style",
    ]
    for node_id in rest_ids:
        assert 5 <= by_id[node_id]["topo_level"] <= 7

    # aggregate appears in both rows, so it should be in an earlier/equal quantile level
    # than single-occurrence rest nodes.
    agg_level = by_id["transform.apply.aggregate"]["topo_level"]
    assert agg_level <= by_id["scale.configure.color.type"]["topo_level"]


def test_node_text_metadata_explains_axis_vs_position():
    axis = node_text_metadata("guide.configure.axis.x")
    pos = node_text_metadata("encode.map.position.x")

    assert "without changing mark placement" in axis["description"]
    assert "horizontal position" in pos["description"]


def test_node_text_metadata_explains_style_bundle_units():
    axis_prop = node_text_metadata("guide.configure.axis.x.formatting")
    title_prop = node_text_metadata("guide.add.title.content")
    title_cfg_prop = node_text_metadata("guide.configure.title.typography")

    assert "formatting behavior" in axis_prop["description"]
    assert "title/subtitle content" in title_prop["description"]
    assert "config.title" in title_cfg_prop["description"]


def test_graph_meta_includes_run_summary_for_sample_batches():
    row1 = _sample_row(
        node_ids=["mark.add.bar", "encode.map.position.x"],
        pairs=[("mark.add.bar", "encode.map.position.x")],
        dataset_types=["tabular"],
    )
    row1["chart_id"] = "vl_0001"
    row1["llm_status"] = "success"
    row1["llm_calls_used"] = 1

    row2 = _sample_row(
        node_ids=["mark.add.line", "encode.map.position.x", "encode.map.position.y"],
        pairs=[("mark.add.line", "encode.map.position.x"), ("encode.map.position.x", "encode.map.position.y")],
        dataset_types=["time-series"],
    )
    row2["chart_id"] = "vl_0010"
    row2["llm_status"] = "fallback"
    row2["llm_calls_used"] = 3

    row3 = _sample_row(
        node_ids=["mark.add.line", "encode.map.position.x"],
        pairs=[("mark.add.line", "encode.map.position.x")],
        dataset_types=["time-series"],
    )
    row3["chart_id"] = "custom_chart"
    row3["llm_status"] = "success"

    graph = build_graph_data_from_rows(rows=[row1, row2, row3], reports_scanned=3, top_n_default=120, quantile_bins=3)
    summary = graph["meta"]["run_summary"]

    assert summary["chart_count"] == 3
    assert summary["chart_id_range"]["index_min"] == 1
    assert summary["chart_id_range"]["index_max"] == 10
    assert summary["llm_status_counts"]["success"] == 2
    assert summary["llm_status_counts"]["fallback"] == 1
    assert summary["llm_calls_total"] == 4
    assert summary["llm_calls_reported"] == 2
    assert summary["top_dataset_types"][0]["id"] == "dataset.type.time-series"
    assert summary["top_marks"][0]["id"] == "mark.add.line"
