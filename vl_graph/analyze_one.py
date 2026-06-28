from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from vl_graph.dataset_profile import profile_spec_datasets
from vl_graph.openai_client import (
    OpenAIClientError,
    read_api_key_from_token_file,
    run_llm_normalization_with_retries,
)
from vl_graph.prompt_builder import build_prompt_sections
from contracts.schemas import ChartAnalysis, CooccurrencePair, NormalizedElement
from contracts.semantic_units import (
    SemanticMode,
    enforce_deterministic_mark_units,
    enforce_deterministic_style_units,
    normalize_elements_for_semantics,
)
from vl_graph.spec_traversal import (
    compact_spec_for_prompt,
    extract_deterministic_signals,
    extract_spec_summary,
    load_chart_spec,
    stable_chart_id,
    summarize_signals,
)
from vl_graph.taxonomy_mapper import compute_chart_presence_pairs, load_taxonomy_config, map_signals_to_elements


def run_chart_analysis(
    *,
    chart_path: str | Path,
    model: str = "gpt-5.2",
    taxonomy_path: str | Path | None = None,
    token_file: str | Path = "TOKEN.txt",
    cache_db_path: str | Path = "output/cache/url_profile_cache.sqlite",
    timeout_sec: int = 8,
    max_download_bytes: int = 25_000_000,
    sample_rows: int = 5000,
    skip_llm: bool = False,
    max_llm_calls: int = 3,
    llm_min_avg_confidence: float = 0.85,
    semantic_mode: SemanticMode = "authoring",
) -> ChartAnalysis:
    chart_path = str(Path(chart_path).resolve())
    chart_id = stable_chart_id(chart_path)

    errors: List[str] = []

    spec = load_chart_spec(chart_path)
    spec_summary = extract_spec_summary(spec)
    signals = extract_deterministic_signals(spec)
    signal_summary = summarize_signals(signals)

    dataset_profiles = profile_spec_datasets(
        spec,
        cache_db_path=cache_db_path,
        timeout_sec=timeout_sec,
        max_download_bytes=max_download_bytes,
        sample_rows=sample_rows,
    )

    taxonomy = load_taxonomy_config(taxonomy_path)
    deterministic_elements_raw = map_signals_to_elements(signals, taxonomy)
    deterministic_elements = normalize_elements_for_semantics(
        deterministic_elements_raw,
        semantic_mode=semantic_mode,
        taxonomy=taxonomy,
    )

    llm_status = "skipped"
    final_elements: List[NormalizedElement] = deterministic_elements
    llm_calls_used = 0

    if not skip_llm:
        compact_spec = compact_spec_for_prompt(spec)
        prompt = build_prompt_sections(
            chart_id=chart_id,
            chart_path=chart_path,
            spec_summary=spec_summary,
            signal_summary=signal_summary,
            compact_spec=compact_spec,
            dataset_profiles=dataset_profiles,
            deterministic_elements=deterministic_elements,
        )
        try:
            api_key = read_api_key_from_token_file(token_file)
            llm_result, llm_calls_used = run_llm_normalization_with_retries(
                model=model,
                prompt=prompt,
                api_key=api_key,
                max_calls=max_llm_calls,
                min_avg_confidence=llm_min_avg_confidence,
            )
            final_elements = normalize_elements_for_semantics(
                llm_result.normalized_elements,
                semantic_mode=semantic_mode,
                taxonomy=taxonomy,
            )
            final_elements = enforce_deterministic_mark_units(
                final_elements,
                deterministic_elements=deterministic_elements,
            )
            final_elements = enforce_deterministic_style_units(
                final_elements,
                deterministic_elements=deterministic_elements,
            )
            llm_status = "success"
            if llm_result.needs_followup:
                errors.append(
                    "LLM reported remaining uncertainty after max calls: "
                    + "; ".join(llm_result.uncertainty_reasons or ["unspecified"])
                )
        except OpenAIClientError as exc:
            errors.append(str(exc))
            llm_status = "failed"

    final_elements = enforce_deterministic_mark_units(
        final_elements,
        deterministic_elements=deterministic_elements,
    )
    final_elements = enforce_deterministic_style_units(
        final_elements,
        deterministic_elements=deterministic_elements,
    )

    pairs = [CooccurrencePair(element_a=a, element_b=b) for a, b in compute_chart_presence_pairs(final_elements)]

    summary: Dict[str, Any] = {
        **spec_summary,
        "signal_summary": signal_summary,
        "signal_count": len(signals),
        "llm_calls_used": llm_calls_used,
        "semantic_mode": semantic_mode,
    }

    analysis = ChartAnalysis(
        chart_id=chart_id,
        chart_path=chart_path,
        model_used=model,
        spec_summary=summary,
        dataset_profiles=dataset_profiles,
        normalized_elements=final_elements,
        cooccurrence_pairs=pairs,
        semantic_mode=semantic_mode,
        llm_status=llm_status,  # type: ignore[arg-type]
        errors=errors,
    )
    return analysis


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def report_output_path(report_dir: str | Path, chart_id: str) -> Path:
    return Path(report_dir) / f"{chart_id}.analysis.json"


def write_chart_report(analysis: ChartAnalysis, report_dir: str | Path) -> Path:
    out_path = report_output_path(report_dir, analysis.chart_id)
    ensure_parent_dir(out_path)
    out_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def analysis_to_jsonl_row(analysis: ChartAnalysis) -> Dict[str, Any]:
    return {
        "chart_id": analysis.chart_id,
        "chart_path": analysis.chart_path,
        "model_used": analysis.model_used,
        "analysis_timestamp": analysis.analysis_timestamp,
        "spec_summary": analysis.spec_summary,
        "dataset_profiles": [profile.model_dump() for profile in analysis.dataset_profiles],
        "normalized_elements": [element.model_dump() for element in analysis.normalized_elements],
        "cooccurrence_pairs": [pair.model_dump() for pair in analysis.cooccurrence_pairs],
        "semantic_mode": analysis.semantic_mode,
        "llm_status": analysis.llm_status,
        "errors": analysis.errors,
    }


def append_jsonl_row(row: Dict[str, Any], jsonl_path: str | Path) -> None:
    out_path = Path(jsonl_path)
    ensure_parent_dir(out_path)
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")
