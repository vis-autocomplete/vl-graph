from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

from vl_graph.analyze_one import analysis_to_jsonl_row, append_jsonl_row, run_chart_analysis, write_chart_report
from contracts.semantic_units import SemanticMode
from vl_graph.spec_traversal import stable_chart_id


def collect_chart_files(charts_dir: str | Path) -> List[Path]:
    root = Path(charts_dir)
    files = sorted(root.glob("*.vl.json"))
    return files


def load_processed_chart_ids(jsonl_path: str | Path) -> Set[str]:
    path = Path(jsonl_path)
    processed: Set[str] = set()
    if not path.exists():
        return processed

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                import json

                obj = json.loads(line)
                chart_id = obj.get("chart_id")
                if isinstance(chart_id, str) and chart_id:
                    processed.add(chart_id)
            except Exception:
                continue
    return processed


def run_batch(
    *,
    charts_dir: str | Path,
    workers: int = 4,
    model: str = "gpt-5.2",
    taxonomy_path: str | Path | None = None,
    token_file: str | Path = "TOKEN.txt",
    cache_db_path: str | Path = "output/cache/url_profile_cache.sqlite",
    report_dir: str | Path = "output/reports",
    jsonl_path: str | Path = "output/results.jsonl",
    timeout_sec: int = 8,
    max_download_bytes: int = 25_000_000,
    sample_rows: int = 5000,
    resume: bool = True,
    skip_llm: bool = False,
    max_llm_calls: int = 3,
    llm_min_avg_confidence: float = 0.85,
    semantic_mode: SemanticMode = "authoring",
) -> Dict[str, Any]:
    chart_paths = collect_chart_files(charts_dir)

    if resume:
        processed = load_processed_chart_ids(jsonl_path)
        targets = [path for path in chart_paths if stable_chart_id(path) not in processed]
    else:
        targets = chart_paths

    summary: Dict[str, Any] = {
        "total_charts": len(chart_paths),
        "scheduled_charts": len(targets),
        "completed": 0,
        "failed": 0,
        "workers": workers,
        "resume": resume,
        "semantic_mode": semantic_mode,
    }

    if not targets:
        return summary

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                run_chart_analysis,
                chart_path=str(path),
                model=model,
                taxonomy_path=taxonomy_path,
                token_file=token_file,
                cache_db_path=cache_db_path,
                timeout_sec=timeout_sec,
                max_download_bytes=max_download_bytes,
                sample_rows=sample_rows,
                skip_llm=skip_llm,
                max_llm_calls=max_llm_calls,
                llm_min_avg_confidence=llm_min_avg_confidence,
                semantic_mode=semantic_mode,
            ): path
            for path in targets
        }

        for future in as_completed(future_map):
            path = future_map[future]
            try:
                analysis = future.result()
                write_chart_report(analysis, report_dir)
                append_jsonl_row(analysis_to_jsonl_row(analysis), jsonl_path)
                summary["completed"] += 1
            except Exception as exc:
                summary["failed"] += 1
                failure_row = {
                    "chart_id": stable_chart_id(path),
                    "chart_path": str(path.resolve()),
                    "model_used": model,
                    "analysis_timestamp": None,
                    "spec_summary": {},
                    "dataset_profiles": [],
                    "normalized_elements": [],
                    "cooccurrence_pairs": [],
                    "semantic_mode": semantic_mode,
                    "llm_status": "failed",
                    "errors": [f"Unhandled exception: {type(exc).__name__}: {exc}"],
                }
                append_jsonl_row(failure_row, jsonl_path)

    return summary
