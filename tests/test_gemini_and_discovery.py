"""Native Gemini streaming, provider model sync, and the catalog override file."""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core import discovery
from core.brain import (
    CompletionRequest, ModelConfig, NeuralBrain, ProviderConfig, ProviderType, RoutingStrategy,
    StreamResult,
)
from core.catalog import DEFAULT_MODELS

MSG = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
       {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Capital of the UAE?"}]


async def start(routes):
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    server = TestServer(app)
    await server.start_server()
    return server, str(server.make_url("")).rstrip("/")


def google(brain, url):
    brain.providers[ProviderType.GOOGLE] = ProviderConfig(
        type=ProviderType.GOOGLE, name="g", base_url=url, api_key="secret-key")
    return ModelConfig(id="gemini-test", provider=ProviderType.GOOGLE, name="g")


async def test_gemini_streams_natively_with_usage(brain):
    seen = {}

    async def handler(request):
        seen["query"], seen["key"] = request.query_string, request.headers.get("x-goog-api-key")
        seen["body"] = await request.json()
        resp = web.StreamResponse()
        await resp.prepare(request)
        for ev in [
            {"candidates": [{"content": {"parts": [{"text": "Abu "}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "Dhabi."}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 3, "totalTokenCount": 14}},
        ]:
            await resp.write(f"data: {json.dumps(ev)}\r\n\r\n".encode())
        return resp
    server, url = await start([("POST", "/models/{m}", handler)])
    try:
        model = google(brain, url)
        meta = StreamResult()
        chunks = [c async for c in brain._stream_provider(
            model, CompletionRequest(messages=MSG, system="You are a bot."), meta)]
        assert chunks == ["Abu ", "Dhabi."]
        assert meta.usage == {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}
        assert meta.finish_reason == "stop"
        assert seen["query"] == "alt=sse" and seen["key"] == "secret-key"     # key not in the URL
        assert [c["role"] for c in seen["body"]["contents"]] == ["user", "model", "user"]
        assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "You are a bot.\n\nBe brief."
    finally:
        await brain.close(); await server.close()


async def test_gemini_blocked_prompt_raises_instead_of_crashing(brain):
    async def handler(request):
        return web.json_response({"promptFeedback": {"blockReason": "SAFETY"}})
    server, url = await start([("POST", "/models/{m}", handler)])
    try:
        with pytest.raises(RuntimeError, match="no answer"):
            await brain._call_google(google(brain, url), CompletionRequest(messages=MSG))
    finally:
        await brain.close(); await server.close()


# ── discovery ──

def test_listing_parsers_keep_chat_models_only():
    openai = {"data": [{"id": "gpt-new"}, {"id": "text-embedding-3-small"}, {"id": "whisper-1"}]}
    assert [m["upstream_id"] for m in discovery.parse_listing(ProviderType.OPENAI, openai)] == ["gpt-new"]
    gem = {"models": [
        {"name": "models/gemini-new", "displayName": "Gemini New", "inputTokenLimit": 1000000,
         "outputTokenLimit": 65536, "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]}]}
    parsed = discovery.parse_listing(ProviderType.GOOGLE, gem)
    assert parsed == [{"upstream_id": "gemini-new", "name": "Gemini New",
                       "context_window": 1000000, "max_output": 65536}]
    router = {"data": [{"id": "vendor/model-x", "context_length": 200000,
                        "pricing": {"prompt": "0.000003", "completion": "0.000015"}}]}
    m = discovery.parse_listing(ProviderType.OPENROUTER, router)[0]
    assert m["cost_in"] == pytest.approx(0.003) and m["cost_out"] == pytest.approx(0.015)


async def test_sync_adds_new_models_and_reports_retired_ones(brain):
    async def models(request):
        assert request.headers["Authorization"] == "Bearer k"
        return web.json_response({"data": [
            {"id": "vendor/brand-new", "context_length": 64000,
             "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
            {"id": "still-here"}, {"id": "no-price-model"}, {"id": "text-embedding-9"}]})
    server, url = await start([("GET", "/models", models)])
    try:
        brain.providers[ProviderType.OPENROUTER] = ProviderConfig(
            type=ProviderType.OPENROUTER, name="or", base_url=url, api_key="k")
        for mid in ("openrouter/still-here", "openrouter/retired-model"):
            brain.models[mid] = ModelConfig(id=mid, provider=ProviderType.OPENROUTER, name=mid)

        report = await brain.sync_provider_models("openrouter")
        assert report["served"] == 3
        assert report["added"] == ["openrouter/no-price-model", "openrouter/vendor/brand-new"]
        assert report["catalog_not_listed"] == ["openrouter/retired-model"] and report["disabled"] == []
        new = brain.models["openrouter/vendor/brand-new"]
        assert new.upstream_id == "vendor/brand-new" and new.price_known
        assert new.cost_per_1k_input == pytest.approx(0.001) and new.context_window == 64000
        assert brain.models["openrouter/no-price-model"].price_known is False

        again = await brain.sync_provider_models("openrouter", disable_missing=True)
        assert again["added"] == [] and again["disabled"] == ["openrouter/retired-model"]
        assert brain.models["openrouter/retired-model"].enabled is False
    finally:
        await brain.close(); await server.close()


async def test_sync_of_an_unconfigured_provider_is_a_clear_error(brain):
    with pytest.raises(ValueError, match="not configured"):
        await brain.sync_provider_models("mistral")


def test_unknown_price_is_not_treated_as_free(brain):
    brain.models["test/alpha"].cost_per_1k_input = 0.002
    brain.models["test/beta"].price_known = False            # cost fields are 0.0
    cheapest = brain.router.select_model(
        CompletionRequest(messages=MSG, routing_strategy=RoutingStrategy.CHEAPEST))
    assert [m.id for m in cheapest] == ["test/alpha", "test/beta"]
    capped = brain.router.select_model(CompletionRequest(messages=MSG, max_cost_per_request=1.0))
    assert [m.id for m in capped] == ["test/alpha"]


def test_cost_cap_survives_tool_messages_without_text(brain):
    msgs = MSG + [{"role": "assistant", "content": None, "tool_calls": []},
                  {"role": "user", "content": [{"type": "text", "text": "x"}]}]
    assert brain.router.select_model(CompletionRequest(messages=msgs, max_cost_per_request=1.0))


def test_models_file_adds_corrects_and_disables(tmp_path, monkeypatch):
    some_id = next(iter(DEFAULT_MODELS))
    other_id = list(DEFAULT_MODELS)[1]
    f = tmp_path / "models.json"
    f.write_text(json.dumps({
        "models": [
            {"id": "custom/mine", "provider": "custom", "upstream_id": "mine",
             "endpoint": "http://box:8000/v1", "capabilities": ["chat", "function_calling"]},
            {"id": some_id, "cost_per_1k_input": 9.5},
            {"id": "broken", "provider": "not-a-provider"},
        ],
        "disable": [other_id, "never-existed"],
    }))
    monkeypatch.setenv("NEURAL_BRAIN_MODELS_FILE", str(f))
    monkeypatch.setenv("NEURAL_BRAIN_DATA_DIR", str(tmp_path))
    b = NeuralBrain()
    assert b.models["custom/mine"].endpoint == "http://box:8000/v1"
    assert b.models[some_id].cost_per_1k_input == 9.5
    assert b.models[other_id].enabled is False and "broken" not in b.models
    # the shared catalog is untouched
    assert DEFAULT_MODELS[some_id].cost_per_1k_input != 9.5 and DEFAULT_MODELS[other_id].enabled


def test_sync_endpoint_is_admin_only():
    from api import security
    assert security.required_role("POST", "/api/providers/openai/sync") == "admin"
