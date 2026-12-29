"""Gemini Generative AI service using the official Google Gen AI Python SDK (google-genai).

Includes:
- Structured error classification (temporary outage, rate limit, quota, invalid key, invalid model)
- Automatic retries with exponential backoff (up to 3 retry attempts) for 429/500/502/503/504
- Optional fallback ONLY to verified alternative models returned by client.models.list()
- Transparent fallback notices so the app never silently switches models
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import hashlib
import json
import logging
import os
import random
import re
import time

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load local .env variables once without overwriting already-exported environment vars.
load_dotenv(override=False)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
MAX_CHUNK_CHARS = 12_000
CHUNK_OVERLAP_CHARS = 400
MAX_CHUNKS_TO_SUMMARIZE = 8

# Retry configuration for transient API errors (429, 500, 502, 503, 504).
MAX_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 8.0
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}

# Preferred fallback candidates — ONLY ever used if verified present in client.models.list().
PREFERRED_FALLBACK_MODELS: Tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
)
MODEL_LIST_CACHE_TTL_SECONDS = 300.0
_VERIFIED_MODELS_CACHE: Dict[str, Tuple[float, List[str]]] = {}


class GeminiServiceError(RuntimeError):
    """Structured exception raised by the Gemini AI service with a clear error category."""

    def __init__(
        self,
        message: str,
        category: str = "api_error",
        status_code: Optional[int] = None,
        model: str = "",
        retryable: bool = False,
        attempts_made: int = 1,
        raw_error: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.category = category
        self.status_code = status_code
        self.model = model
        self.retryable = retryable
        self.attempts_made = attempts_made
        self.raw_error = raw_error


@dataclass
class GenerationResult:
    """Text response returned by Gemini alongside model and fallback metadata."""

    text: str
    model_used: str
    primary_model: str
    used_fallback: bool = False
    fallback_notice: str = ""
    attempts_made: int = 1


@dataclass
class AISummaryResult:
    """Structured AI-generated document summary sections."""

    success: bool
    executive_summary: str = ""
    detailed_summary: str = ""
    key_points: List[str] = field(default_factory=list)
    main_findings: List[str] = field(default_factory=list)
    important_takeaways: List[str] = field(default_factory=list)
    model_used: str = ""
    primary_model: str = ""
    used_fallback: bool = False
    fallback_notice: str = ""
    chunk_count: int = 1
    error_message: str = ""
    error_category: str = ""
    retryable: bool = False


@dataclass
class AIComparisonResult:
    """Structured AI-generated document comparison narrative and error metadata."""

    success: bool
    summary: str = ""
    model_used: str = ""
    primary_model: str = ""
    used_fallback: bool = False
    fallback_notice: str = ""
    error_message: str = ""
    error_category: str = ""
    retryable: bool = False


def _get_streamlit_secret(key: str) -> Optional[str]:
    """Safely look up a key in Streamlit secrets if running inside Streamlit."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            return val or None
    except Exception:
        return None
    return None


def get_api_key() -> Optional[str]:
    """Resolve GEMINI_API_KEY from environment variables or Streamlit secrets.

    Never hardcodes or exposes the key value.
    """
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_api_key_here":
        return env_key

    secret_key = _get_streamlit_secret("GEMINI_API_KEY")
    if secret_key and secret_key != "your_api_key_here":
        return secret_key

    return None


def get_model_name() -> str:
    """Resolve the configured Gemini model name with a sensible default."""
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    if env_model:
        return env_model
    secret_model = _get_streamlit_secret("GEMINI_MODEL")
    if secret_model:
        return secret_model
    return DEFAULT_GEMINI_MODEL


def is_gemini_configured() -> bool:
    """Return True if a non-placeholder Gemini API key is configured."""
    return get_api_key() is not None


def get_ai_status() -> Dict[str, object]:
    """Return safe configuration metadata without revealing secret values."""
    key_present = is_gemini_configured()
    sdk_installed = True
    try:
        from google import genai  # noqa: F401
    except ImportError:
        sdk_installed = False

    return {
        "sdk_installed": sdk_installed,
        "api_key_configured": key_present,
        "model": get_model_name(),
        "ready": sdk_installed and key_present,
    }


def clear_verified_models_cache() -> None:
    """Clear cached model list (useful in tests or after switching API keys)."""
    _VERIFIED_MODELS_CACHE.clear()


def _create_client():
    """Create a Google Gen AI Client using the configured API key."""
    api_key = get_api_key()
    if not api_key:
        raise GeminiServiceError(
            "GEMINI_API_KEY is not configured. Add it to your .env file "
            "(or Streamlit secrets) to enable AI-powered summaries, Q&A, and comparisons.",
            category="missing_api_key",
            retryable=False,
        )
    try:
        from google import genai
    except ImportError as exc:
        raise GeminiServiceError(
            "The official 'google-genai' package is not installed. "
            "Run: pip install google-genai",
            category="sdk_missing",
            retryable=False,
        ) from exc

    return genai.Client(api_key=api_key)


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Extract an HTTP status code from google-genai exceptions or error text."""
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
        if isinstance(val, str) and val.isdigit():
            parsed = int(val)
            if 100 <= parsed <= 599:
                return parsed

    match = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def classify_gemini_error(exc: Exception, model_name: str = "") -> Tuple[str, str, bool, Optional[int]]:
    """Classify a raw Gemini/HTTP error into category, friendly message, retryable flag, and status code.

    Categories:
      - invalid_api_key     : 401/403 or invalid key (NOT retried)
      - invalid_model       : 404 or unknown/unsupported model (NOT retried on same model)
      - quota_exceeded      : explicit billing/daily/account quota exhaustion (NOT retried)
      - rate_limit          : temporary HTTP 429 / per-minute throttling (retried)
      - service_unavailable : temporary 500/502/503/504, high demand, or network timeout (retried)
      - api_error           : other non-retryable error
    """
    model = model_name or get_model_name()
    raw = str(exc)
    lower = raw.lower()
    status_code = _extract_status_code(exc)

    # 1. Invalid / unauthorized API key
    if (
        status_code in {401, 403}
        or "api_key_invalid" in lower
        or "invalid api key" in lower
        or "api key not valid" in lower
        or "unauthorized" in lower
        or "permission denied" in lower
    ):
        return (
            "invalid_api_key",
            "Your Gemini API key appears to be invalid or unauthorized. "
            "Please verify GEMINI_API_KEY in your .env file (or Streamlit secrets).",
            False,
            status_code,
        )

    # 2. Invalid or unsupported model name
    if (
        status_code == 404
        or ("model" in lower and ("not found" in lower or "does not exist" in lower or "not supported" in lower))
    ):
        return (
            "invalid_model",
            f"The configured Gemini model ('{model}') was not found or is not available "
            "for your API key. Update GEMINI_MODEL in your .env file to a supported model in Google AI Studio.",
            False,
            status_code,
        )

    # 3. Hard quota / billing exhaustion (distinguished from temporary 429 rate throttling)
    hard_quota_markers = (
        "exceeded your current quota",
        "insufficient_quota",
        "billing",
        "quota exceeded for quota metric",
        "free_tier",
        "daily limit",
        "monthly limit",
        "limit: 0",
    )
    if any(marker in lower for marker in hard_quota_markers):
        return (
            "quota_exceeded",
            "Your Gemini API quota has been exhausted. Please check your usage and billing "
            "limits in Google AI Studio, or try again after your quota resets.",
            False,
            status_code,
        )

    # 4. Temporary rate limit (HTTP 429 / throttling)
    if (
        status_code == 429
        or "rate limit" in lower
        or "too many requests" in lower
        or "resource_exhausted" in lower
    ):
        return (
            "rate_limit",
            "Gemini API is temporarily rate-limiting requests (HTTP 429). "
            "DocuSense AI retried automatically, but the limit is still active. "
            "Please wait a few seconds and click Retry.",
            True,
            status_code or 429,
        )

    # 5. Temporary service outage / high demand / network timeout (500, 502, 503, 504)
    transient_markers = (
        "unavailable",
        "high demand",
        "overloaded",
        "temporarily",
        "try again later",
        "service unavailable",
        "internal error",
        "bad gateway",
        "gateway timeout",
        "deadline exceeded",
        "timed out",
        "timeout",
        "connection reset",
        "connection error",
        "network",
    )
    if status_code in {500, 502, 503, 504} or any(marker in lower for marker in transient_markers):
        code_label = f"HTTP {status_code}" if status_code else "temporary outage"
        return (
            "service_unavailable",
            f"Gemini is temporarily unavailable ({code_label} — the model may be experiencing high demand). "
            "DocuSense AI retried automatically with backoff, but the service is still busy. "
            "Please try again shortly using the Retry button.",
            True,
            status_code,
        )

    # 6. Other unexpected errors
    return (
        "api_error",
        f"Gemini API request failed: {raw}",
        False,
        status_code,
    )


def _friendly_api_error(exc: Exception, model_name: str = "") -> str:
    """Return only the user-friendly message for an exception."""
    _, message, _, _ = classify_gemini_error(exc, model_name=model_name)
    return message


def _normalize_model_id(name: str) -> str:
    """Normalize 'models/gemini-2.5-flash' -> 'gemini-2.5-flash'."""
    cleaned = str(name or "").strip()
    if cleaned.startswith("models/"):
        return cleaned[len("models/") :]
    return cleaned


def _model_supports_generate_content(model_obj: object) -> bool:
    """Check whether a Model object returned by client.models.list() supports text generation."""
    for attr in ("supported_actions", "supported_generation_methods"):
        actions = getattr(model_obj, attr, None)
        if actions:
            normalized = {str(a).lower() for a in actions}
            if any("generatecontent" in a or "generate_content" in a for a in normalized):
                return True
            return False
    # If the SDK model object does not expose actions metadata, avoid blindly assuming support.
    return False


def get_verified_fallback_models(client, primary_model: str) -> List[str]:
    """Query client.models.list() to discover verified alternatives available to this API key.

    Never returns unverified or guessed model names.
    """
    api_key = get_api_key() or "anonymous"
    cache_key = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    now = time.monotonic()

    available_models: Optional[List[str]] = None
    cached = _VERIFIED_MODELS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < MODEL_LIST_CACHE_TTL_SECONDS:
        available_models = cached[1]
    else:
        try:
            listed = client.models.list()
            verified: List[str] = []
            for m in listed:
                model_id = _normalize_model_id(getattr(m, "name", ""))
                if not model_id or "gemini" not in model_id.lower():
                    continue
                if "embedding" in model_id.lower() or "imagen" in model_id.lower() or "tts" in model_id.lower():
                    continue
                if _model_supports_generate_content(m):
                    verified.append(model_id)
            _VERIFIED_MODELS_CACHE[cache_key] = (now, verified)
            available_models = verified
        except Exception as exc:
            logger.warning("Could not verify alternative Gemini models via models.list(): %s", type(exc).__name__)
            return []

    primary_norm = _normalize_model_id(primary_model)
    available_set = set(available_models or [])

    # Return only candidates explicitly verified to exist for this API key, ordered by preference.
    candidates: List[str] = []
    for preferred in PREFERRED_FALLBACK_MODELS:
        if preferred in available_set and preferred != primary_norm:
            candidates.append(preferred)

    # Also allow verified general flash models reported by the API if none of the preferred list matched.
    if not candidates:
        for model_id in available_models or []:
            if model_id != primary_norm and "flash" in model_id.lower() and "preview" not in model_id.lower():
                candidates.append(model_id)
                break

    return candidates[:2]


def _compute_backoff_delay(attempt_index: int, base_delay: float = RETRY_BASE_DELAY_SECONDS) -> float:
    """Calculate exponential backoff delay with small bounded jitter.

    attempt_index=0 -> ~1.0s, attempt_index=1 -> ~2.0s, attempt_index=2 -> ~4.0s
    """
    raw_delay = min(RETRY_MAX_DELAY_SECONDS, base_delay * (2 ** attempt_index))
    jitter = random.uniform(0.0, min(0.35, raw_delay * 0.2))
    return raw_delay + jitter


def _call_model_with_retries(
    client,
    model: str,
    prompt: str,
    config,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> Tuple[str, int]:
    """Call client.models.generate_content with exponential backoff for transient errors.

    Returns (response_text, attempts_made). Raises GeminiServiceError on final failure.
    """
    total_attempts = max(1, 1 + max_retries)
    last_error: Optional[GeminiServiceError] = None

    for attempt in range(total_attempts):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            text = getattr(response, "text", None)
            if not text or not str(text).strip():
                raise GeminiServiceError(
                    "Gemini returned an empty response. Please try again.",
                    category="service_unavailable",
                    model=model,
                    retryable=True,
                    attempts_made=attempt + 1,
                )
            return str(text).strip(), attempt + 1
        except GeminiServiceError as exc:
            last_error = exc
            if not exc.retryable or attempt >= total_attempts - 1:
                raise
            delay = _compute_backoff_delay(attempt, base_delay=base_delay)
            logger.warning(
                "Gemini model '%s' returned empty response (attempt %d/%d); retrying in %.2fs",
                model,
                attempt + 1,
                total_attempts,
                delay,
            )
            time.sleep(delay)
        except Exception as exc:
            category, friendly_msg, retryable, status_code = classify_gemini_error(exc, model_name=model)
            last_error = GeminiServiceError(
                friendly_msg,
                category=category,
                status_code=status_code,
                model=model,
                retryable=retryable,
                attempts_made=attempt + 1,
                raw_error=str(exc),
            )
            if not retryable or attempt >= total_attempts - 1:
                raise last_error from exc

            delay = _compute_backoff_delay(attempt, base_delay=base_delay)
            logger.warning(
                "Temporary Gemini error [%s, status=%s] on model '%s' (attempt %d/%d); retrying in %.2fs",
                category,
                status_code,
                model,
                attempt + 1,
                total_attempts,
                delay,
            )
            time.sleep(delay)

    assert last_error is not None
    raise last_error


def generate_with_metadata(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.25,
    max_retries: int = MAX_RETRIES,
    allow_fallback: bool = True,
) -> GenerationResult:
    """Generate text from Gemini using retry + exponential backoff and verified fallback models."""
    client = _create_client()
    primary_model = get_model_name()

    from google.genai import types

    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction if system_instruction else None,
    )

    try:
        text, attempts = _call_model_with_retries(
            client=client,
            model=primary_model,
            prompt=prompt,
            config=config,
            max_retries=max_retries,
        )
        return GenerationResult(
            text=text,
            model_used=primary_model,
            primary_model=primary_model,
            used_fallback=False,
            attempts_made=attempts,
        )
    except GeminiServiceError as primary_err:
        # Never switch models on invalid API key or exhausted billing/account quota.
        should_try_fallback = allow_fallback and primary_err.category in {
            "service_unavailable",
            "rate_limit",
        }
        if not should_try_fallback:
            raise

        fallback_models = get_verified_fallback_models(client, primary_model)
        if not fallback_models:
            raise

        last_err = primary_err
        for alt_model in fallback_models:
            logger.info(
                "Primary model '%s' failed (%s); trying verified alternative model '%s'",
                primary_model,
                primary_err.category,
                alt_model,
            )
            try:
                text, alt_attempts = _call_model_with_retries(
                    client=client,
                    model=alt_model,
                    prompt=prompt,
                    config=config,
                    max_retries=min(1, max_retries),
                )
                notice = (
                    f"Configured model '{primary_model}' was temporarily unavailable "
                    f"({primary_err.category.replace('_', ' ')}). "
                    f"Response generated using verified available model '{alt_model}'."
                )
                return GenerationResult(
                    text=text,
                    model_used=alt_model,
                    primary_model=primary_model,
                    used_fallback=True,
                    fallback_notice=notice,
                    attempts_made=primary_err.attempts_made + alt_attempts,
                )
            except GeminiServiceError as alt_err:
                last_err = alt_err
                # Stop immediately if an auth or account-level quota error occurs.
                if alt_err.category in {"invalid_api_key", "quota_exceeded"}:
                    raise

        # All verified fallback models also failed — raise a clear message naming the primary model.
        raise GeminiServiceError(
            primary_err.message
            + f" Verified alternative model(s) ({', '.join(fallback_models)}) were also unavailable.",
            category=primary_err.category,
            status_code=primary_err.status_code,
            model=primary_model,
            retryable=True,
            attempts_made=primary_err.attempts_made,
            raw_error=last_err.raw_error,
        ) from last_err


def generate_text(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.25,
) -> str:
    """Backwards-compatible wrapper returning only the generated text string."""
    return generate_with_metadata(
        prompt=prompt,
        system_instruction=system_instruction,
        temperature=temperature,
    ).text


def chunk_text_for_llm(
    text: str,
    max_chars: int = MAX_CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> List[str]:
    """Split long document text into overlapping chunks respecting paragraph boundaries."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    chunks: List[str] = []
    start = 0
    total_len = len(clean)

    while start < total_len and len(chunks) < MAX_CHUNKS_TO_SUMMARIZE:
        end = min(start + max_chars, total_len)
        if end < total_len:
            para_break = clean.rfind("\n\n", start + max_chars // 2, end)
            if para_break != -1:
                end = para_break
            else:
                sent_break = clean.rfind(". ", start + max_chars // 2, end)
                if sent_break != -1:
                    end = sent_break + 1

        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _extract_json_object(raw_text: str) -> Optional[dict]:
    """Parse a JSON object from model output, tolerating fenced markdown blocks."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _ensure_list(value: object) -> List[str]:
    """Coerce a JSON field into a clean list of non-empty strings."""
    if isinstance(value, list):
        return [str(item).strip().lstrip("-•* ").strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [
            line.strip().lstrip("-•* ").strip()
            for line in value.splitlines()
            if line.strip()
        ]
    return []


def generate_document_summary(document_name: str, text: str) -> AISummaryResult:
    """Generate structured 5-part document summaries using Gemini with unified retry & fallback."""
    if not text or not text.strip():
        return AISummaryResult(
            success=False,
            error_message="No extracted text is available to summarize.",
            error_category="empty_input",
        )

    status = get_ai_status()
    if not status["ready"]:
        if not status["sdk_installed"]:
            msg = "The 'google-genai' package is not installed. Run: pip install google-genai"
            cat = "sdk_missing"
        else:
            msg = (
                "Gemini API key not found. Add GEMINI_API_KEY to your .env file "
                "(or Streamlit secrets) to generate AI summaries. All non-AI features "
                "such as TF-IDF keywords, NER, similarity, and analytics continue to work."
            )
            cat = "missing_api_key"
        return AISummaryResult(success=False, error_message=msg, error_category=cat)

    system_instruction = (
        "You are an expert document analyst for DocuSense AI. "
        "Base every statement strictly on the provided document content. "
        "Do not fabricate statistics, names, dates, or claims not supported by the text. "
        "Write in clear, concise, professional English."
    )

    chunks = chunk_text_for_llm(text)
    primary_model = get_model_name()
    used_fallback = False
    fallback_notices: List[str] = []
    last_model_used = primary_model

    try:
        if len(chunks) > 1:
            partials: List[str] = []
            for idx, chunk in enumerate(chunks, start=1):
                map_prompt = (
                    f"Summarize section {idx} of {len(chunks)} from the document '{document_name}'. "
                    "Capture key facts, metrics, arguments, entities, conclusions, and dates strictly from this excerpt. "
                    "Return concise bullet points only.\n\n"
                    f"EXCERPT {idx}:\n{chunk}"
                )
                part_res = generate_with_metadata(map_prompt, system_instruction, temperature=0.15)
                last_model_used = part_res.model_used
                if part_res.used_fallback:
                    used_fallback = True
                    if part_res.fallback_notice not in fallback_notices:
                        fallback_notices.append(part_res.fallback_notice)
                partials.append(f"Section {idx}:\n" + part_res.text)
            source_material = "\n\n".join(partials)
            material_label = "COMBINED SECTION NOTES"
        else:
            source_material = chunks[0]
            material_label = "DOCUMENT TEXT"

        reduce_prompt = f"""Analyze the following content from the PDF document "{document_name}" and produce a structured analysis as a valid JSON object with EXACTLY these keys:
- "executive_summary": A crisp 3-5 sentence high-level overview (string).
- "detailed_summary": A well-written 2-4 paragraph detailed summary covering the main sections, context, and conclusions (string).
- "key_points": 5-7 concise bullet points highlighting the most important ideas (array of strings).
- "main_findings": 4-6 factual findings, results, metrics, or arguments directly supported by the document (array of strings).
- "important_takeaways": 4-5 actionable or memorable takeaways for a reader (array of strings).

Rules:
- Respond ONLY with valid JSON (no preamble or extra commentary).
- Never invent facts, numbers, or references not present in the source material.

{material_label}:
{source_material}
"""
        gen_res = generate_with_metadata(reduce_prompt, system_instruction=system_instruction, temperature=0.2)
        last_model_used = gen_res.model_used
        if gen_res.used_fallback:
            used_fallback = True
            if gen_res.fallback_notice not in fallback_notices:
                fallback_notices.append(gen_res.fallback_notice)

        parsed = _extract_json_object(gen_res.text)
        notice_str = " ".join(fallback_notices)

        if not parsed:
            return AISummaryResult(
                success=True,
                executive_summary=gen_res.text[:700].strip(),
                detailed_summary=gen_res.text.strip(),
                key_points=[],
                main_findings=[],
                important_takeaways=[],
                model_used=last_model_used,
                primary_model=primary_model,
                used_fallback=used_fallback,
                fallback_notice=notice_str,
                chunk_count=len(chunks),
            )

        return AISummaryResult(
            success=True,
            executive_summary=str(parsed.get("executive_summary", "")).strip(),
            detailed_summary=str(parsed.get("detailed_summary", "")).strip(),
            key_points=_ensure_list(parsed.get("key_points")),
            main_findings=_ensure_list(parsed.get("main_findings")),
            important_takeaways=_ensure_list(parsed.get("important_takeaways")),
            model_used=last_model_used,
            primary_model=primary_model,
            used_fallback=used_fallback,
            fallback_notice=notice_str,
            chunk_count=len(chunks),
        )
    except GeminiServiceError as exc:
        return AISummaryResult(
            success=False,
            model_used=exc.model or last_model_used,
            primary_model=primary_model,
            chunk_count=len(chunks),
            error_message=exc.message,
            error_category=exc.category,
            retryable=exc.retryable,
        )
    except Exception as exc:
        category, msg, retryable, _ = classify_gemini_error(exc, model_name=last_model_used)
        return AISummaryResult(
            success=False,
            model_used=last_model_used,
            primary_model=primary_model,
            chunk_count=len(chunks),
            error_message=msg,
            error_category=category,
            retryable=retryable,
        )


def generate_comparison_summary_detailed(
    doc1_name: str,
    doc1_text: str,
    doc2_name: str,
    doc2_text: str,
    similarity_percentage: float,
    common_keywords: List[str],
    unique_doc1: List[str],
    unique_doc2: List[str],
) -> AIComparisonResult:
    """Generate an AI-powered comparison narrative with unified retry, fallback, and error metadata."""
    status = get_ai_status()
    primary_model = get_model_name()
    if not status["ready"]:
        return AIComparisonResult(
            success=False,
            primary_model=primary_model,
            error_category="missing_api_key" if status["sdk_installed"] else "sdk_missing",
            error_message=(
                "Gemini API key is not configured. Quantitative similarity and keyword comparisons "
                "are still available above. Add GEMINI_API_KEY to your .env file to generate "
                "an AI narrative comparison."
            ),
            retryable=False,
        )

    excerpt1 = (doc1_text or "")[:6000]
    excerpt2 = (doc2_text or "")[:6000]
    common_str = ", ".join(common_keywords[:12]) or "None identified"
    uniq1_str = ", ".join(unique_doc1[:10]) or "None identified"
    uniq2_str = ", ".join(unique_doc2[:10]) or "None identified"

    prompt = f"""Compare the two PDF documents below based ONLY on the provided excerpts and metrics.

Document A: {doc1_name}
Document B: {doc2_name}
Calculated TF-IDF Cosine Similarity: {similarity_percentage:.2f}%
Common Keywords: {common_str}
Keywords Unique to Document A: {uniq1_str}
Keywords Unique to Document B: {uniq2_str}

Excerpt from Document A:
{excerpt1}

Excerpt from Document B:
{excerpt2}

Write a clear, structured comparison covering:
1. Overall Relationship & Similarity Assessment (2-3 sentences)
2. Key Overlaps Between the Two Documents (3-4 bullet points)
3. Key Differences & Unique Focus Areas (3-4 bullet points)
4. Practical Conclusion (1-2 sentences)

Do not invent facts not present in the excerpts."""

    system_instruction = (
        "You are a neutral analytical assistant comparing two documents strictly from provided text. "
        "Be accurate, concise, and well-structured."
    )

    try:
        gen_res = generate_with_metadata(prompt, system_instruction=system_instruction, temperature=0.2)
        return AIComparisonResult(
            success=True,
            summary=gen_res.text,
            model_used=gen_res.model_used,
            primary_model=gen_res.primary_model,
            used_fallback=gen_res.used_fallback,
            fallback_notice=gen_res.fallback_notice,
        )
    except GeminiServiceError as exc:
        return AIComparisonResult(
            success=False,
            model_used=exc.model,
            primary_model=primary_model,
            error_message=exc.message,
            error_category=exc.category,
            retryable=exc.retryable,
        )
    except Exception as exc:
        category, msg, retryable, _ = classify_gemini_error(exc, model_name=primary_model)
        return AIComparisonResult(
            success=False,
            model_used=primary_model,
            primary_model=primary_model,
            error_message=msg,
            error_category=category,
            retryable=retryable,
        )


def generate_comparison_summary(
    doc1_name: str,
    doc1_text: str,
    doc2_name: str,
    doc2_text: str,
    similarity_percentage: float,
    common_keywords: List[str],
    unique_doc1: List[str],
    unique_doc2: List[str],
) -> tuple[bool, str]:
    """Backwards-compatible wrapper returning (success, summary_or_error_message)."""
    res = generate_comparison_summary_detailed(
        doc1_name=doc1_name,
        doc1_text=doc1_text,
        doc2_name=doc2_name,
        doc2_text=doc2_text,
        similarity_percentage=similarity_percentage,
        common_keywords=common_keywords,
        unique_doc1=unique_doc1,
        unique_doc2=unique_doc2,
    )
    return res.success, (res.summary if res.success else res.error_message)
