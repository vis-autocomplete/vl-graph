#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vl_graph.graph_core import build_graph_data, load_description_overrides, write_graph_data
from contracts import load_taxonomy as load_taxonomy_config


@dataclass(frozen=True)
class RebuildConfig:
    reports_dir: Path
    out: Path
    top_n_default: int
    quantile_bins: int
    semantic_mode: str
    descriptions_file: Path
    taxonomy_path: Path | None


def _extract_llm_calls_used(row: Dict[str, Any]) -> int | None:
    direct = row.get("llm_calls_used")
    if isinstance(direct, (int, float)):
        return int(direct)

    spec_summary = row.get("spec_summary")
    if isinstance(spec_summary, dict):
        nested = spec_summary.get("llm_calls_used")
        if isinstance(nested, (int, float)):
            return int(nested)

    return None


def _build_results_summary(results_jsonl: Path, recent_limit: int) -> Dict[str, Any]:
    if not results_jsonl.exists():
        return {
            "status": "missing",
            "message": f"Results file not found: {results_jsonl}",
            "results_path": str(results_jsonl),
            "row_count": 0,
            "chart_count": 0,
            "llm_status_counts": {},
            "llm_calls_total": 0,
            "llm_calls_reported": 0,
            "llm_calls_average": 0.0,
            "llm_calls_histogram": {},
            "recent_rows": [],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    status_counts: Counter[str] = Counter()
    calls_histogram: Counter[int] = Counter()
    chart_ids: set[str] = set()
    row_count = 0
    recent_rows: deque[Dict[str, Any]] = deque(maxlen=max(1, int(recent_limit)))

    with results_jsonl.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue

            row_count += 1
            chart_id = str(row.get("chart_id") or "").strip()
            if chart_id:
                chart_ids.add(chart_id)

            llm_status_raw = row.get("llm_status")
            llm_status = str(llm_status_raw).strip().lower() if isinstance(llm_status_raw, str) else "unknown"
            if not llm_status:
                llm_status = "unknown"
            status_counts[llm_status] += 1

            llm_calls_used = _extract_llm_calls_used(row)
            if isinstance(llm_calls_used, int) and llm_calls_used >= 0:
                calls_histogram[llm_calls_used] += 1

            recent_rows.append(
                {
                    "chart_id": chart_id or None,
                    "analysis_timestamp": row.get("analysis_timestamp"),
                    "llm_status": llm_status,
                    "llm_calls_used": llm_calls_used,
                    "model_used": row.get("model_used"),
                }
            )

    llm_calls_total = int(sum(int(calls) * int(freq) for calls, freq in calls_histogram.items()))
    llm_calls_reported = int(sum(calls_histogram.values()))
    llm_calls_average = float(llm_calls_total / llm_calls_reported) if llm_calls_reported > 0 else 0.0
    success_count = int(status_counts.get("success", 0))
    success_rate = float(success_count / row_count) if row_count > 0 else 0.0

    return {
        "status": "ok",
        "message": "Results summary loaded.",
        "results_path": str(results_jsonl),
        "row_count": int(row_count),
        "chart_count": int(len(chart_ids)),
        "llm_status_counts": dict(sorted(status_counts.items(), key=lambda item: item[0])),
        "llm_success_rate": success_rate,
        "llm_calls_total": llm_calls_total,
        "llm_calls_reported": llm_calls_reported,
        "llm_calls_average": llm_calls_average,
        "llm_calls_histogram": {
            str(int(call_count)): int(freq)
            for call_count, freq in sorted(calls_histogram.items(), key=lambda item: item[0])
        },
        "recent_rows": list(reversed(list(recent_rows))),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _run_rebuild(cfg: RebuildConfig) -> Dict[str, Any]:
    description_overrides = load_description_overrides(cfg.descriptions_file)
    taxonomy = load_taxonomy_config(cfg.taxonomy_path or None)
    graph_data = build_graph_data(
        reports_dir=cfg.reports_dir,
        top_n_default=max(1, int(cfg.top_n_default)),
        quantile_bins=max(1, int(cfg.quantile_bins)),
        semantic_mode=cfg.semantic_mode,
        description_overrides=description_overrides,
        taxonomy=taxonomy,
    )
    output_path = write_graph_data(graph_data, cfg.out)
    return {
        "status": "ok",
        "message": "Graph data rebuilt.",
        "generated_at": graph_data["meta"]["generated_at"],
        "reports_scanned": graph_data["meta"]["reports_scanned"],
        "reports_used": graph_data["meta"]["reports_used"],
        "node_count": len(graph_data["nodes"]),
        "edge_count": len(graph_data["edges"]),
        "output_path": str(output_path),
        "semantic_mode": graph_data["meta"]["defaults"]["semantic_mode"],
    }


class GraphWebHandler(SimpleHTTPRequestHandler):
    rebuild_cfg: RebuildConfig | None = None
    rebuild_lock = threading.Lock()
    last_rebuild: Dict[str, Any] | None = None
    results_jsonl: Path | None = None
    results_recent_limit: int = 12

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=True, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/results-summary":
            if self.results_jsonl is None:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"status": "error", "error": "Results summary config is not initialized."},
                )
                return
            try:
                payload = _build_results_summary(self.results_jsonl, self.results_recent_limit)
                self._send_json(HTTPStatus.OK, payload)
            except Exception as exc:  # pragma: no cover - defensive for runtime
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            return
        if path == "/api/rebuild":
            payload = {
                "status": "ready",
                "message": "Use POST /api/rebuild to rebuild graph_data.json.",
                "last_rebuild": self.last_rebuild,
                "server_time": datetime.now(timezone.utc).isoformat(),
            }
            self._send_json(HTTPStatus.OK, payload)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/rebuild":
            self._send_json(HTTPStatus.NOT_FOUND, {"status": "error", "error": "Unknown API route."})
            return

        if self.rebuild_cfg is None:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"status": "error", "error": "Rebuild config is not initialized."},
            )
            return

        acquired = self.rebuild_lock.acquire(blocking=False)
        if not acquired:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "status": "busy",
                    "error": "Rebuild already in progress.",
                    "last_rebuild": self.last_rebuild,
                },
            )
            return

        try:
            result = _run_rebuild(self.rebuild_cfg)
            self.__class__.last_rebuild = result
            self._send_json(HTTPStatus.OK, result)
        except Exception as exc:  # pragma: no cover - defensive for runtime
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        finally:
            self.rebuild_lock.release()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve the graph inspector and support POST /api/rebuild for graph_data regeneration."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind")
    parser.add_argument(
        "--public-dir",
        default=str(PACKAGE_ROOT / "inspector" / "public"),
        help="Directory for static files",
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
    parser.add_argument("--top-n-default", type=int, default=120, help="Default top-N node count")
    parser.add_argument("--quantile-bins", type=int, default=5, help="Quantile bin count")
    parser.add_argument(
        "--semantic-mode",
        choices=["authoring", "raw"],
        default="authoring",
        help="Node granularity mode",
    )
    parser.add_argument(
        "--descriptions-file",
        default=str(PACKAGE_ROOT / "inspector" / "node_descriptions.json"),
        help="JSON/YAML file with node description overrides",
    )
    parser.add_argument(
        "--taxonomy-path",
        default="",
        help="Taxonomy config path",
    )
    parser.add_argument(
        "--results-jsonl",
        default=str(REPO_ROOT / "output" / "results_gpt52.jsonl"),
        help="JSONL file for run result summaries shown in graph view",
    )
    parser.add_argument(
        "--results-recent-limit",
        type=int,
        default=12,
        help="Number of recent rows exposed by GET /api/results-summary",
    )
    parser.add_argument(
        "--no-build-on-start",
        action="store_true",
        help="Skip initial rebuild before serving.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    public_dir = Path(args.public_dir).resolve()
    public_dir.mkdir(parents=True, exist_ok=True)

    cfg = RebuildConfig(
        reports_dir=Path(args.reports_dir).resolve(),
        out=Path(args.out).resolve(),
        top_n_default=max(1, int(args.top_n_default)),
        quantile_bins=max(1, int(args.quantile_bins)),
        semantic_mode=str(args.semantic_mode),
        descriptions_file=Path(args.descriptions_file).resolve(),
        taxonomy_path=Path(args.taxonomy_path).resolve() if args.taxonomy_path else None,
    )

    if not args.no_build_on_start:
        try:
            initial = _run_rebuild(cfg)
            GraphWebHandler.last_rebuild = initial
            print(json.dumps({"initial_rebuild": initial}, ensure_ascii=True))
        except Exception as exc:  # pragma: no cover - runtime diagnostics
            print(
                json.dumps(
                    {
                        "initial_rebuild_error": f"{type(exc).__name__}: {exc}",
                    },
                    ensure_ascii=True,
                )
            )

    GraphWebHandler.rebuild_cfg = cfg
    GraphWebHandler.results_jsonl = Path(args.results_jsonl).resolve()
    GraphWebHandler.results_recent_limit = max(1, int(args.results_recent_limit))

    def handler_factory(*factory_args: Any, **factory_kwargs: Any) -> GraphWebHandler:
        return GraphWebHandler(*factory_args, directory=str(public_dir), **factory_kwargs)

    server = ThreadingHTTPServer((args.host, int(args.port)), handler_factory)
    print(
        json.dumps(
            {
                "status": "serving",
                "host": args.host,
                "port": int(args.port),
                "public_dir": str(public_dir),
                "rebuild_api": f"http://{args.host}:{int(args.port)}/api/rebuild",
                "results_summary_api": f"http://{args.host}:{int(args.port)}/api/results-summary",
                "results_jsonl": str(GraphWebHandler.results_jsonl),
            },
            ensure_ascii=True,
        )
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
