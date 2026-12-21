"""End-to-end through the HTTP layer with a faked provider."""
import logging

import pytest
from starlette.testclient import TestClient

import api.main as main
from core.brain import CompletionResponse, ModelConfig, ProviderConfig, ProviderType

LOCAL = ("127.0.0.1", 50000)
SECRET = "my-private-prompt-text"


@pytest.fixture
def api(monkeypatch):
    brain = main.brain
    monkeypatch.setitem(brain.models, "test/alpha", ModelConfig(
        id="test/alpha", provider=ProviderType.CUSTOM, name="alpha", is_local=True))
    monkeypatch.setitem(brain.providers, ProviderType.CUSTOM, ProviderConfig(
        type=ProviderType.CUSTOM, name="fake", base_url="http://fake", rate_limit_rpm=1000))

    async def fake_call(model, req):
        return CompletionResponse(id="x", content="An answer.", model=model.id,
                                  provider="custom", usage={"total_tokens": 3},
                                  latency_ms=100, request_id="req-abc")
    monkeypatch.setattr(brain, "_call_provider", fake_call)
    brain.cache.clear()
    return TestClient(main.app, client=LOCAL, base_url="http://127.0.0.1:8200")


def chat(api, **extra):
    return api.post("/api/v1/chat/completions", json={
        "model": "test/alpha", "messages": [{"role": "user", "content": SECRET}], **extra})


def test_completion_returns_a_request_id(api):
    body = chat(api).json()
    assert body["choices"][0]["message"]["content"] == "An answer."
    assert body["request_id"] == "req-abc"


def test_feedback_by_request_id_credits_the_model_that_answered(api):
    chat(api)
    r = api.post("/api/v1/learning/feedback", json={"request_id": "req-abc", "positive": True})
    assert r.status_code == 200 and r.json()["model"] == "test/alpha"


def test_feedback_without_model_or_known_request_is_rejected(api):
    r = api.post("/api/v1/learning/feedback", json={"request_id": "nope", "positive": True})
    assert r.status_code == 400


def test_prompt_text_is_not_logged(api, caplog):
    with caplog.at_level(logging.DEBUG):
        chat(api)
    assert SECRET not in caplog.text


def test_default_temperature_is_not_served_from_cache(api):
    assert chat(api).json()["cached"] is False
    assert chat(api).json()["cached"] is False
    assert chat(api, temperature=0).json()["cached"] is False
    assert chat(api, temperature=0).json()["cached"] is True
