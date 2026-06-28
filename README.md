# vl-graph

`vl-graph` analyzes Vega-Lite specs into chart analysis reports, aggregates co-occurrence data, and serves the graph inspector.

This repository depends on the Python `contracts` package for taxonomy, semantic unit canonicalization, and analysis schemas.
Repository: https://github.com/vis-autocomplete/vl-graph

## Scope

Included:

- Vega-Lite spec traversal and deterministic signal extraction.
- Dataset profiling.
- LLM-backed normalization orchestration.
- Chart analysis JSON and JSONL outputs.
- Co-occurrence graph building.
- Graph inspector static UI and development server.

Not included:

- VisAuto recommendation runtime.
- VisAuto UI cards, preview, upload, history, or export UX.
- Any Python recommendation/session runtime endpoint.

## CLI

```sh
vl-graph analyze-one --chart-path chart/example.vl.json --skip-llm
vl-graph run-batch --charts-dir chart --workers 4 --skip-llm
vl-graph aggregate --jsonl-path output/results.jsonl
vl-graph build-graph --reports-dir output/reports --out vl_graph/inspector/public/graph_data.json
vl-graph serve-inspector --reports-dir output/reports --port 8080
```

`--taxonomy-path` is optional. If omitted, `vl-graph` uses the packaged taxonomy from `contracts`.

## Outputs

- `*.analysis.json`: per-chart normalized analysis reports.
- `results.jsonl`: append-only batch analysis rows.
- `graph_data.json`: graph inspector and recommendation-engine graph artifact.

## Inspector

Use `vl-graph serve-inspector` during development. Its `POST /api/rebuild` route rebuilds `graph_data.json`, then the inspector fetches the updated file.

Serving `vl_graph/inspector/public` with a plain static server is supported only for viewing an already-built `graph_data.json`; in that mode, `Refresh Data` cannot rebuild and may only refetch stale data.

## Development

```sh
python3 -m pip install -e ../contracts
python3 -m pip install -e .
PYTHONPATH=/Users/hj/Desktop/contracts:/Users/hj/Desktop/vl-graph python3 -m pytest -q
```
