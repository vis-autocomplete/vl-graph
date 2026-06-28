from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import ValidationError

from contracts.schemas import LLMNormalizationResult, PromptSections


class OpenAIClientError(RuntimeError):
    """Raised when OpenAI structured analysis fails."""


def read_api_key_from_token_file(token_file: str | Path) -> str:
    path = Path(token_file)
    if not path.exists():
        raise OpenAIClientError(f"Token file not found: {path}")
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise OpenAIClientError(f"Token file is empty: {path}")
    return token


def _extract_message_text(message_content: Any) -> str:
    if isinstance(message_content, str):
        return message_content
    if isinstance(message_content, list):
        parts: List[str] = []
        for block in message_content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _is_parse_response_schema_error(exc: Exception) -> bool:
    text = str(exc or "")
    lowered = text.lower()
    if "invalid schema" not in lowered and "badrequesterror" not in lowered:
        return False
    if "response_format" not in lowered:
        return False
    # Covers both additionalProperties rejections and strict-mode 'required' array issues
    return (
        "additionalproperties" in lowered
        or "'required' is required" in lowered
        or "required key" in lowered
    )


def _coerce_payload_shape(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize loosely structured model JSON into LLMNormalizationResult shape."""
    normalized: Dict[str, Any] = {}

    def _statement_for_unit_id(unit_id: str) -> str:
        token = str(unit_id or "").strip()
        if token.startswith("dataset.type."):
            return "DATA"
        if token.startswith("transform.apply."):
            return "TRANS"
        if token.startswith("scale.configure."):
            return "SCALE"
        if token.startswith("coord.configure."):
            return "COORD"
        if token.startswith("guide."):
            return "GUIDE"
        return "ELEMENT"

    def _subclass_for_unit_id(unit_id: str) -> str:
        token = str(unit_id or "").strip()
        parts = [part for part in token.split(".") if part]
        if token.startswith("dataset.type.") and len(parts) >= 3:
            return parts[2]
        if token.startswith("mark.add.") and len(parts) >= 3:
            return parts[2]
        if token.startswith("transform.apply.") and len(parts) >= 3:
            return parts[2]
        if token.startswith("scale.configure.") and len(parts) >= 4:
            return f"{parts[2]}_{parts[3]}"
        if token.startswith("scale.configure.") and len(parts) >= 3:
            return parts[2]
        if token.startswith("coord.configure.") and len(parts) >= 4:
            return f"{parts[2]}_{parts[3]}"
        if token.startswith("coord.configure.") and len(parts) >= 3:
            return parts[2]
        if token.startswith("encode.map.") and len(parts) >= 4:
            return parts[3]
        if token.startswith("guide.configure.axis.") and len(parts) >= 5:
            return f"{parts[3]}_{parts[4]}"
        if token.startswith("guide.configure.axis.") and len(parts) >= 4:
            return parts[3]
        if token.startswith("guide.configure.legend.") and len(parts) >= 5:
            return f"{parts[3]}_{parts[4]}"
        if token.startswith("guide.configure.legend.") and len(parts) >= 4:
            return parts[3]
        if token.startswith("guide.add.annotation.") and len(parts) >= 4:
            return parts[3]
        if token.startswith("guide.add.title.") and len(parts) >= 4:
            return f"title_{parts[3]}"
        if token.startswith("guide.add.title"):
            return "title"
        if token.startswith("guide.configure.title.") and len(parts) >= 4:
            return f"title_{parts[3]}"
        if token.startswith("guide.configure.title"):
            return "title"
        if token.startswith("mark.configure.") and len(parts) >= 4:
            return f"{parts[2]}_{parts[3]}"
        if token.startswith("style.configure.") and len(parts) >= 4:
            return f"{parts[2]}_{parts[3]}"
        return "unknown"

    coercion_notes: List[str] = []

    def _coerce_element(raw: Any) -> Dict[str, Any] | None:
        if not isinstance(raw, dict):
            coercion_notes.append("Dropped invalid normalized element (not an object).")
            return None

        unit_id = str(raw.get("unit_id") or raw.get("gog_unit") or "").strip()
        if not unit_id:
            coercion_notes.append("Dropped invalid normalized element (missing unit_id).")
            return None

        gog_statement = str(raw.get("gog_statement") or "").strip().upper()
        if gog_statement not in {"DATA", "TRANS", "SCALE", "COORD", "ELEMENT", "GUIDE"}:
            gog_statement = _statement_for_unit_id(unit_id)

        gog_subclass = str(raw.get("gog_subclass") or "").strip()
        if not gog_subclass:
            gog_subclass = _subclass_for_unit_id(unit_id)

        dataset_dependency = str(raw.get("dataset_dependency") or "").strip().lower()
        if dataset_dependency not in {"agnostic", "dependent", "mixed"}:
            dataset_dependency = "agnostic"

        settings = raw.get("settings")
        if not isinstance(settings, dict):
            settings = {}

        evidence_paths = raw.get("evidence_paths")
        if not isinstance(evidence_paths, list):
            evidence_paths = []
            evidence = raw.get("evidence")
            if isinstance(evidence, list):
                for item in evidence:
                    if isinstance(item, dict):
                        path = str(item.get("path", "")).strip()
                        if path:
                            evidence_paths.append(path)
        evidence_paths = [str(path).strip() for path in evidence_paths if str(path).strip()]

        confidence_raw = raw.get("confidence")
        try:
            confidence = float(confidence_raw)
        except Exception:
            confidence = 1.0
        if confidence < 0.0:
            confidence = 0.0
        if confidence > 1.0:
            confidence = 1.0

        return {
            "unit_id": unit_id,
            "gog_statement": gog_statement,
            "gog_subclass": gog_subclass,
            "dataset_dependency": dataset_dependency,
            "settings": settings,
            "evidence_paths": evidence_paths,
            "confidence": confidence,
        }

    raw_elements: List[Any]
    if "normalized_elements" in payload and isinstance(payload.get("normalized_elements"), list):
        raw_elements = list(payload.get("normalized_elements") or [])
    elif "elements" in payload and isinstance(payload.get("elements"), list):
        raw_elements = list(payload.get("elements") or [])
    else:
        raw_elements = []
    coerced_elements: List[Dict[str, Any]] = []
    for item in raw_elements:
        normalized_item = _coerce_element(item)
        if normalized_item is None:
            continue
        coerced_elements.append(normalized_item)
    normalized["normalized_elements"] = coerced_elements

    if isinstance(payload.get("notes"), list):
        normalized["notes"] = payload.get("notes")
    else:
        normalized["notes"] = []
    if coercion_notes:
        normalized["notes"] = [*normalized["notes"], *coercion_notes]

    if isinstance(payload.get("overall_confidence"), (int, float)):
        normalized["overall_confidence"] = float(payload.get("overall_confidence"))

    if isinstance(payload.get("needs_followup"), bool):
        normalized["needs_followup"] = payload.get("needs_followup")
    else:
        normalized["needs_followup"] = False

    if isinstance(payload.get("uncertainty_reasons"), list):
        normalized["uncertainty_reasons"] = payload.get("uncertainty_reasons")
    else:
        normalized["uncertainty_reasons"] = []

    return normalized


def run_one_shot_llm_normalization(
    *,
    model: str,
    prompt: PromptSections,
    api_key: str,
) -> LLMNormalizationResult:
    try:
        from openai import OpenAI
    except Exception as exc:
        raise OpenAIClientError(f"openai package import failed: {exc}") from exc

    client = OpenAI(api_key=api_key)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": prompt.system_prompt},
        {"role": "user", "content": prompt.user_prompt},
    ]

    parse_callable = getattr(client.chat.completions, "parse", None)

    try:
        if callable(parse_callable):
            completion = parse_callable(
                model=model,
                messages=messages,
                response_format=LLMNormalizationResult,
            )
            message = completion.choices[0].message
            refusal = getattr(message, "refusal", None)
            if refusal:
                raise OpenAIClientError(f"Model refusal: {refusal}")
            parsed = getattr(message, "parsed", None)
            if parsed is None:
                raise OpenAIClientError("Model returned no parsed payload.")
            return parsed
    except Exception as exc:
        # Structured parse can fail when the model API rejects generated JSON schema
        # for permissive object fields (e.g. Dict[str, Any]). Fall back to json_object.
        if not _is_parse_response_schema_error(exc):
            if isinstance(exc, OpenAIClientError):
                raise
            raise OpenAIClientError(f"OpenAI call failed: {type(exc).__name__}: {exc}") from exc

    try:
        # Single request fallback when parse() helper is unavailable.
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        message = completion.choices[0].message
        text = _extract_message_text(message.content)
        if not text:
            raise OpenAIClientError("Empty response body from model.")
        payload = json.loads(text)
        coerced = _coerce_payload_shape(payload)
        return LLMNormalizationResult.model_validate(coerced)

    except ValidationError as exc:
        raise OpenAIClientError(f"Structured output schema validation failed: {exc}") from exc
    except OpenAIClientError:
        raise
    except Exception as exc:
        raise OpenAIClientError(f"OpenAI call failed: {type(exc).__name__}: {exc}") from exc


def _average_element_confidence(result: LLMNormalizationResult) -> float:
    if not result.normalized_elements:
        return 0.0
    return sum(max(0.0, min(1.0, item.confidence)) for item in result.normalized_elements) / len(
        result.normalized_elements
    )


def _is_uncertain(result: LLMNormalizationResult, min_avg_confidence: float) -> bool:
    if result.needs_followup:
        return True
    if not result.normalized_elements:
        return True
    avg_conf = _average_element_confidence(result)
    if result.overall_confidence is not None and result.overall_confidence < min_avg_confidence:
        return True
    if avg_conf < min_avg_confidence:
        return True
    return False


def _build_followup_user_prompt(base_user_prompt: str, previous_result: LLMNormalizationResult, attempt: int) -> str:
    previous_json = previous_result.model_dump_json(indent=2)
    return (
        f"{base_user_prompt}\n\n"
        f"Follow-up attempt #{attempt}: previous response indicated uncertainty.\n"
        "Re-evaluate and improve accuracy. Keep only valid, evidence-backed normalized elements.\n"
        "If still uncertain, set needs_followup=true and explain uncertainty_reasons.\n\n"
        "Previous response JSON:\n"
        f"{previous_json}\n"
    )


def run_llm_normalization_with_retries(
    *,
    model: str,
    prompt: PromptSections,
    api_key: str,
    max_calls: int = 3,
    min_avg_confidence: float = 0.85,
) -> Tuple[LLMNormalizationResult, int]:
    if max_calls < 1:
        raise OpenAIClientError("max_calls must be >= 1")

    best_result: LLMNormalizationResult | None = None
    best_score = -1.0
    last_error: OpenAIClientError | None = None

    current_prompt = prompt
    calls_used = 0

    for attempt in range(1, max_calls + 1):
        calls_used += 1
        try:
            result = run_one_shot_llm_normalization(
                model=model,
                prompt=current_prompt,
                api_key=api_key,
            )
        except OpenAIClientError as exc:
            last_error = exc
            continue

        score = result.overall_confidence if result.overall_confidence is not None else _average_element_confidence(result)
        if score > best_score:
            best_score = score
            best_result = result

        if not _is_uncertain(result, min_avg_confidence):
            return result, calls_used

        if attempt < max_calls:
            current_prompt = PromptSections(
                system_prompt=prompt.system_prompt,
                user_prompt=_build_followup_user_prompt(prompt.user_prompt, result, attempt + 1),
            )

    if best_result is not None:
        return best_result, calls_used
    if last_error is not None:
        raise last_error
    raise OpenAIClientError("No successful OpenAI responses were produced.")
