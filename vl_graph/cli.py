from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from vl_graph.aggregate import aggregate_jsonl, write_aggregation_outputs
from vl_graph.analyze_one import (
    analysis_to_jsonl_row,
    append_jsonl_row,
    run_chart_analysis,
    write_chart_report,
)
from vl_graph.build_graph import main as build_graph_main
from vl_graph.run_batch import run_batch
from vl_graph.serve_inspector import main as serve_inspector_main


DEFAULT_OUTPUT_DIR = Path("output")


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="gpt-5.2", help="OpenAI model name")
    parser.add_argument("--token-file", default="TOKEN.txt", help="Path to a file containing the OpenAI API key")
    parser.add_argument(
        "--taxonomy-path",
        default="",
        help="Optional taxonomy YAML override. Empty value uses the contracts package taxonomy.",
    )
    parser.add_argument(
        "--cache-db",
        default=str(DEFAULT_OUTPUT_DIR / "cache" / "url_profile_cache.sqlite"),
        help="SQLite cache file for URL dataset profiles",
    )
    parser.add_argument("--url-timeout-sec", type=int, default=8)
    parser.add_argument("--max-download-bytes", type=int, default=25_000_000)
    parser.add_argument("--sample-rows", type=int, default=5000)
    parser.add_argument("--skip-llm", action="store_true", help="Skip model calls and use deterministic mapping only")
    parser.add_argument("--max-llm-calls", type=int, default=3)
    parser.add_argument("--llm-min-avg-confidence", type=float, default=0.85)
    parser.add_argument(
        "--semantic-mode",
        choices=["authoring", "raw"],
        default="authoring",
        help="Normalized element granularity for output and co-occurrence",
    )


def _cmd_analyze_one(args: argparse.Namespace) -> None:
    analysis = run_chart_analysis(
        chart_path=args.chart_path,
        model=args.model,
        taxonomy_path=args.taxonomy_path or None,
        token_file=args.token_file,
        cache_db_path=args.cache_db,
        timeout_sec=args.url_timeout_sec,
        max_download_bytes=args.max_download_bytes,
        sample_rows=args.sample_rows,
        skip_llm=args.skip_llm,
        max_llm_calls=args.max_llm_calls,
        llm_min_avg_confidence=args.llm_min_avg_confidence,
        semantic_mode=args.semantic_mode,
    )
    report_path = write_chart_report(analysis, args.report_dir)
    append_jsonl_row(analysis_to_jsonl_row(analysis), args.jsonl_path)
    print(
        json.dumps(
            {
                "chart_id": analysis.chart_id,
                "chart_path": analysis.chart_path,
                "llm_status": analysis.llm_status,
                "normalized_elements": len(analysis.normalized_elements),
                "cooccurrence_pairs": len(analysis.cooccurrence_pairs),
                "semantic_mode": analysis.semantic_mode,
                "report_path": str(report_path.resolve()),
                "jsonl_path": str(Path(args.jsonl_path).resolve()),
                "errors": analysis.errors,
            },
            ensure_ascii=True,
            indent=2,
        )
    )


def _cmd_run_batch(args: argparse.Namespace) -> None:
    summary = run_batch(
        charts_dir=args.charts_dir,
        workers=args.workers,
        model=args.model,
        taxonomy_path=args.taxonomy_path or None,
        token_file=args.token_file,
        cache_db_path=args.cache_db,
        report_dir=args.report_dir,
        jsonl_path=args.jsonl_path,
        timeout_sec=args.url_timeout_sec,
        max_download_bytes=args.max_download_bytes,
        sample_rows=args.sample_rows,
        resume=not args.no_resume,
        skip_llm=args.skip_llm,
        max_llm_calls=args.max_llm_calls,
        llm_min_avg_confidence=args.llm_min_avg_confidence,
        semantic_mode=args.semantic_mode,
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))


def _cmd_aggregate(args: argparse.Namespace) -> None:
    aggregation = aggregate_jsonl(args.jsonl_path)
    output_paths = write_aggregation_outputs(aggregation, args.output_dir)
    print(
        json.dumps(
            {
                "jsonl_path": str(Path(args.jsonl_path).resolve()),
                "output_paths": output_paths,
                "element_count": len(aggregation.element_frequency),
                "pair_count": len(aggregation.pair_cooccurrence),
                "top_agnostic_settings": len(aggregation.top_agnostic_settings),
            },
            ensure_ascii=True,
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vl-graph", description="Analyze Vega-Lite specs and build co-occurrence graphs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze-one", help="Analyze one Vega-Lite chart")
    analyze.add_argument("--chart-path", required=True, help="Path to a .vl.json chart file")
    analyze.add_argument("--report-dir", default=str(DEFAULT_OUTPUT_DIR / "reports"), help="Per-chart report output dir")
    analyze.add_argument("--jsonl-path", default=str(DEFAULT_OUTPUT_DIR / "results.jsonl"), help="JSONL append output")
    _add_runtime_options(analyze)
    analyze.set_defaults(func=_cmd_analyze_one)

    batch = subparsers.add_parser("run-batch", help="Analyze a directory of .vl.json charts")
    batch.add_argument("--charts-dir", default="chart", help="Directory with .vl.json chart files")
    batch.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    batch.add_argument("--report-dir", default=str(DEFAULT_OUTPUT_DIR / "reports"), help="Per-chart report output dir")
    batch.add_argument("--jsonl-path", default=str(DEFAULT_OUTPUT_DIR / "results.jsonl"), help="JSONL append output")
    batch.add_argument("--no-resume", action="store_true", help="Disable resume behavior")
    _add_runtime_options(batch)
    batch.set_defaults(func=_cmd_run_batch)

    aggregate = subparsers.add_parser("aggregate", help="Aggregate analysis JSONL into summary JSON files")
    aggregate.add_argument("--jsonl-path", default=str(DEFAULT_OUTPUT_DIR / "results.jsonl"))
    aggregate.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR / "aggregate"))
    aggregate.set_defaults(func=_cmd_aggregate)

    build_graph = subparsers.add_parser("build-graph", help="Build inspector graph_data.json")
    build_graph.set_defaults(func=lambda _args: None)

    serve = subparsers.add_parser("serve-inspector", help="Serve graph inspector with POST /api/rebuild")
    serve.set_defaults(func=lambda _args: None)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "build-graph":
        sys.argv = [sys.argv[0], *raw_args[1:]]
        build_graph_main()
        return
    if raw_args and raw_args[0] == "serve-inspector":
        sys.argv = [sys.argv[0], *raw_args[1:]]
        serve_inspector_main()
        return

    parser = build_parser()
    args = parser.parse_args(raw_args)
    args.func(args)


if __name__ == "__main__":
    main()
