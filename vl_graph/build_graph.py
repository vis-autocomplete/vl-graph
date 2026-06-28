#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vl_graph.graph_core import build_graph_data, load_description_overrides, write_graph_data
from contracts import load_taxonomy as load_taxonomy_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build directed dependency graph JSON from chart analysis reports."
    )
    parser.add_argument(
        "--reports-dir",
        default=str(REPO_ROOT / "output" / "reports_gpt52"),
        help="Directory containing *.analysis.json report files",
    )
    parser.add_argument(
        "--out",
        default=str(PACKAGE_ROOT / "inspector" / "public" / "graph_data.json"),
        help="Output path for graph JSON",
    )
    parser.add_argument(
        "--top-n-default",
        type=int,
        default=120,
        help="Default top-N node count used by the web UI",
    )
    parser.add_argument(
        "--quantile-bins",
        type=int,
        default=5,
        help="Number of frequency quantile bins for non-mark nodes",
    )
    parser.add_argument(
        "--semantic-mode",
        choices=["authoring", "raw"],
        default="authoring",
        help="Node granularity mode. 'authoring' collapses low-level units (recommended).",
    )
    parser.add_argument(
        "--descriptions-file",
        default=str(PACKAGE_ROOT / "inspector" / "node_descriptions.json"),
        help="JSON/YAML file with node description/display-name overrides",
    )
    parser.add_argument(
        "--taxonomy-path",
        default="",
        help="Taxonomy config path used for canonical validation and mark policy",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    description_overrides = load_description_overrides(args.descriptions_file)
    taxonomy = load_taxonomy_config(args.taxonomy_path or None)
    graph_data = build_graph_data(
        reports_dir=args.reports_dir,
        top_n_default=max(1, int(args.top_n_default)),
        quantile_bins=max(1, int(args.quantile_bins)),
        semantic_mode=args.semantic_mode,
        description_overrides=description_overrides,
        taxonomy=taxonomy,
    )
    output_path = write_graph_data(graph_data, args.out)

    print(
        json.dumps(
            {
                "reports_dir": str(Path(args.reports_dir).resolve()),
                "output_path": str(output_path),
                "reports_scanned": graph_data["meta"]["reports_scanned"],
                "reports_used": graph_data["meta"]["reports_used"],
                "node_count": len(graph_data["nodes"]),
                "edge_count": len(graph_data["edges"]),
                "top_n_default": graph_data["meta"]["defaults"]["top_n_default"],
                "quantile_bins": graph_data["meta"]["defaults"]["quantile_bins"],
                "semantic_mode": graph_data["meta"]["defaults"]["semantic_mode"],
                "description_overrides": len(description_overrides),
                "taxonomy_path": str(Path(args.taxonomy_path).resolve()) if args.taxonomy_path else "contracts-default",
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
