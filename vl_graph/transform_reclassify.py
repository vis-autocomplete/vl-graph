from __future__ import annotations

import copy
import re
from typing import Any, Dict, Optional, Tuple


KNOWN_TRANSFORM_KEYS = (
    "aggregate",
    "joinaggregate",
    "window",
    "density",
    "regression",
    "loess",
    "stack",
    "filter",
    "calculate",
    "fold",
    "flatten",
    "lookup",
    "bin",
    "timeUnit",
    "impute",
    "pivot",
    "extent",
    "identifier",
    "quantile",
    "sample",
)

TEMPORAL_CALCULATE_UNITS = {
    "year",
    "quarter",
    "month",
    "date",
    "day",
    "week",
    "dayofyear",
    "hours",
    "minutes",
    "seconds",
    "utcyear",
    "utcquarter",
    "utcmonth",
    "utcdate",
    "utcday",
    "utcweek",
    "utcdayofyear",
    "utchours",
    "utcminutes",
    "utcseconds",
}

_CALCULATE_TIMEUNIT_PATTERN = re.compile(
    r"""
    ^\s*
    (?P<unit>[A-Za-z_][A-Za-z0-9_]*)
    \s*\(\s*
    datum
    (?:
      \.
      (?P<dot_field>[A-Za-z_][A-Za-z0-9_]*)
      |
      \[
        (?P<quote>['"])
        (?P<bracket_field>[^'"]+)
        (?P=quote)
      \]
    )
    \s*\)
    \s*$
    """,
    re.VERBOSE,
)


def infer_transform_op(transform_obj: Dict[str, Any]) -> str:
    for key in KNOWN_TRANSFORM_KEYS:
        if key in transform_obj:
            return key
    for key in transform_obj:
        if key not in {"as", "from", "fields", "field", "expr", "param", "value", "values", "groupby", "sort"}:
            return key
    return "unknown"


def _as_alias(field_name: str, unit_name: str, existing_alias: str) -> str:
    alias = str(existing_alias or "").strip()
    if alias:
        return alias
    return f"{field_name}_{unit_name}"


def _reclassify_calculate_to_timeunit(step: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    expression = str(step.get("calculate", "") or "").strip()
    if not expression:
        return None, None

    matched = _CALCULATE_TIMEUNIT_PATTERN.match(expression)
    if not matched:
        return None, None

    unit_token = str(matched.group("unit") or "").strip().lower()
    if unit_token not in TEMPORAL_CALCULATE_UNITS:
        return None, None

    field_name = str(matched.group("dot_field") or matched.group("bracket_field") or "").strip()
    if not field_name:
        return None, None

    return "timeUnit", {
        "timeUnit": unit_token,
        "field": field_name,
        "as": _as_alias(field_name, unit_token, str(step.get("as", "") or "")),
    }


def reclassify_transform_step(step: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    op = infer_transform_op(step)
    if op != "calculate":
        return op, copy.deepcopy(step)
    return _reclassify_calculate_to_timeunit(step)
