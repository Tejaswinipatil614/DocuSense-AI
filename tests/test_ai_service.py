"""Tests for Gemini retry, exponential backoff, error classification, and verified fallback."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from modules import ai_service
from modules.ai_service import (
    GeminiServiceError,
    classify_gemini_error,
    clear_verified_models_cache,
    generate_comparison_summary_detailed,
    generate_document_summary,
    generate_with_metadata,
)
from modules.document_qa import answer_document_question
from modules.pdf_processor import PageData


def _mock_model(name: str, actions=("generateContent",)):
    return SimpleNamespace(name=name, supported_actions=list(actions))


def _mock_client(generate_side_effect, listed_models=None):
    client = MagicMock()
    client.models.generate_content.side_effect = generate_side_effect
    client.models.list.return_value = listed_models if listed_models is not None else []
    return client


@pytest.fixture(autouse=True)
def _reset_cache():
    clear_verified_models_cache()
    yield
    clear_verified_models_cache()


def test_classify_distinguishes_all_error_categories():
    cat, msg, retry, code = classify_gemini_error(RuntimeError("503 UNAVAILABLE - high demand"))
    assert cat == "service_unavailable" and retry is True and code == 503
    assert "temporarily unavailable" in msg.lower()

    cat, _, retry, code = classify_gemini_error(RuntimeError("500 Internal error"))
    assert cat == "service_unavailable" and retry is True and code == 500

    cat, _, retry, code = classify_gemini_error(RuntimeError("502 Bad Gateway"))
    assert cat == "service_unavailable" and retry is True and code == 502

    cat, _, retry, code = classify_gemini_error(RuntimeError("504 Gateway Timeout"))
    assert cat == "service_unavailable" and retry is True and code == 504

    cat, _, retry, code = classify_gemini_error(RuntimeError("429 Too Many Requests: rate limit"))
    assert cat == "rate_limit" and retry is True and code == 429

    cat, msg, retry, _ = classify_gemini_error(RuntimeError("429 You exceeded your current quota, check billing"))
    assert cat == "quota_exceeded" and retry is False
    assert "quota" in msg.lower()

    cat, msg, retry, code = classify_gemini_error(RuntimeError("401 API_KEY_INVALID: API key not valid"))
    assert cat == "invalid_api_key" and retry is False and code == 401
    assert "api key" in msg.lower()

    cat, msg, retry, code = classify_gemini_error(RuntimeError("404 models/bad-model is not found"), model_name="bad-model")
    assert cat == "invalid_model" and retry is False and code == 404
    assert "bad-model" in msg


def test_503_retries_with_exponential_backoff_then_succeeds():
    responses = [
        RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand."),
        RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand."),
        SimpleNamespace(text="Recovered summary text."),
    ]
    client = _mock_client(responses)
    sleeps = []

    with patch.object(ai_service, "_create_client", return_value=client), \
         patch.object(ai_service, "get_model_name", return_value="gemini-3.8-flash"), \
         patch.object(ai_service.time, "sleep", side_effect=sleeps.append):
        res = generate_with_metadata("Hello", allow_fallback=False)

    assert res.text == "Recovered summary text."
    assert res.attempts_made == 3
    assert not res.used_fallback
    assert len(sleeps) == 2
    assert sleeps[0] >= 1.0 and sleeps[1] >= 2.0


def test_503_exhausts_max_3_retries_without_unverified_fallback():
    err = RuntimeError("503 UNAVAILABLE - high demand")
    # models.list returns NO compatible alternative (only an embedding model).
    client = _mock_client(
        [err, err, err, err],
        listed_models=[_mock_model("models/text-embedding-004", actions=("embedContent",))],
    )
    sleeps = []

    with patch.object(ai_service, "_create_client", return_value=client), \
         patch.object(ai_service, "get_model_name", return_value="gemini-3.8-flash"), \
         patch.object(ai_service, "get_api_key", return_value="test-key"), \
         patch.object(ai_service.time, "sleep", side_effect=sleeps.append):
        with pytest.raises(GeminiServiceError) as exc_info:
            generate_with_metadata("Hello", allow_fallback=True)

    assert exc_info.value.category == "service_unavailable"
    assert exc_info.value.retryable is True
    assert client.models.generate_content.call_count == 4  # 1 initial + 3 retries
    assert len(sleeps) == 3
    # Confirm we never attempted any unverified model name.
    called_models = {call.kwargs["model"] for call in client.models.generate_content.call_args_list}
    assert called_models == {"gemini-3.8-flash"}


def test_verified_fallback_model_used_transparently_after_primary_503():
    err = RuntimeError("503 UNAVAILABLE - high demand")

    def side_effect(model, contents, config):
        if model == "gemini-3.8-flash":
            raise err
        if model == "gemini-2.5-flash":
            return SimpleNamespace(text="Fallback answer works.")
        raise AssertionError(f"Unexpected unverified model called: {model}")

    client = _mock_client(
        side_effect,
        listed_models=[
            _mock_model("models/gemini-3.8-flash"),
            _mock_model("models/gemini-2.5-flash"),
        ],
    )

    with patch.object(ai_service, "_create_client", return_value=client), \
         patch.object(ai_service, "get_model_name", return_value="gemini-3.8-flash"), \
         patch.object(ai_service, "get_api_key", return_value="test-key"), \
         patch.object(ai_service.time, "sleep"):
        res = generate_with_metadata("Hello", allow_fallback=True)

    assert res.text == "Fallback answer works."
    assert res.used_fallback is True
    assert res.primary_model == "gemini-3.8-flash"
    assert res.model_used == "gemini-2.5-flash"
    assert "gemini-2.5-flash" in res.fallback_notice
    assert "gemini-3.8-flash" in res.fallback_notice


def test_non_retryable_errors_fail_immediately_without_retries():
    for error_text, expected_cat in (
        ("401 API_KEY_INVALID: API key not valid", "invalid_api_key"),
        ("404 models/unknown-model not found", "invalid_model"),
        ("429 You exceeded your current quota, please check billing", "quota_exceeded"),
    ):
        client = _mock_client(RuntimeError(error_text))
        sleeps = []
        with patch.object(ai_service, "_create_client", return_value=client), \
             patch.object(ai_service, "get_model_name", return_value="unknown-model"), \
             patch.object(ai_service.time, "sleep", side_effect=sleeps.append):
            with pytest.raises(GeminiServiceError) as exc_info:
                generate_with_metadata("Hello", allow_fallback=True)
        assert exc_info.value.category == expected_cat
        assert client.models.generate_content.call_count == 1
        assert len(sleeps) == 0


def test_qa_preserves_chunks_and_page_refs_on_503():
    pages = [
        PageData(1, "Artificial intelligence reduces radiology triage time by 28 percent in hospitals.", 80, 11, 0),
        PageData(2, "Hospital administrators use predictive analytics for ICU capacity planning.", 75, 9, 0),
    ]
    fake_ready = {"sdk_installed": True, "api_key_configured": True, "model": "gemini-3.8-flash", "ready": True}
    fake_err = GeminiServiceError(
        "Gemini is temporarily unavailable (HTTP 503).",
        category="service_unavailable",
        status_code=503,
        model="gemini-3.8-flash",
        retryable=True,
    )

    with patch("modules.document_qa.get_ai_status", return_value=fake_ready), \
         patch("modules.document_qa.generate_with_metadata", side_effect=fake_err):
        resp = answer_document_question("health.pdf", pages, "How much does AI reduce radiology triage time?")

    assert not resp.ai_generated
    assert resp.error_category == "service_unavailable"
    assert resp.retryable is True
    assert resp.retrieved_chunks
    assert 1 in resp.page_references
    assert "temporarily unavailable" in resp.answer.lower()
    assert "page(s): 1" in resp.answer.lower()


def test_summary_and_comparison_share_structured_error_handling():
    fake_ready = {"sdk_installed": True, "api_key_configured": True, "model": "gemini-3.8-flash", "ready": True}
    fake_err = GeminiServiceError(
        "Gemini is temporarily unavailable (HTTP 503).",
        category="service_unavailable",
        status_code=503,
        model="gemini-3.8-flash",
        retryable=True,
    )

    with patch.object(ai_service, "get_ai_status", return_value=fake_ready), \
         patch.object(ai_service, "generate_with_metadata", side_effect=fake_err):
        sum_res = generate_document_summary("doc.pdf", "Sample healthcare document text.")
        cmp_res = generate_comparison_summary_detailed(
            "a.pdf", "Text A", "b.pdf", "Text B", 42.0, ["health"], ["mri"], ["nlp"]
        )

    assert not sum_res.success and sum_res.error_category == "service_unavailable" and sum_res.retryable is True
    assert not cmp_res.success and cmp_res.error_category == "service_unavailable" and cmp_res.retryable is True
