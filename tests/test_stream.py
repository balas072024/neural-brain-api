"""Streaming: same routing, failover, accounting and learning as the buffered path."""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from starlette.testclient import TestClient

import api.main as main
from core.brain import (
    CompletionRequest, ModelConfig, ProviderConfig, ProviderType, StreamResult,
)

MSG = [{"role": "user", "content": "Explain how a heat pump works."}]


def script(brain, plans):
    """plans: model_id -> list of chunks; an Exception in the list is raised there."""
    calls = []

    async def fake_stream(model, req, meta=None):
        calls.append(model.id)
        for item in plans.get(model.id, ["ok"]):
            if isinstance(item, Exception):
                raise item
            yield item
        if meta is not None:
            meta.usage.update({"prompt_tokens": 7, "completion_tokens": 11})
            meta.finish_reason = "stop"

    brain._stream_provider = fake_stream
    return calls


async def collect(gen):
    return [c async for c in gen]


def perf(brain, model_id, qtype="general"):
    return brain.learning.performance[model_id][qtype]


# ── brain.complete_stream ──

async def test_stream_yields_chunks_and_reports_the_result(brain):
    script(brain, {"test/alpha": ["Heat ", "pumps ", "move heat."]})
    result = StreamResult()
    chunks = await collect(brain.complete_stream(
        CompletionRequest(messages=MSG, model="test/alpha"), result=result))
    assert chunks == ["Heat ", "pumps ", "move heat."]
    assert result.model == "test/alpha" and result.request_id
    assert result.usage == {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}
    assert result.latency_ms >= result.ttft_ms >= 0


async def test_streamed_requests_are_counted_and_learned_from(brain):
    """Streaming used to bypass usage tracking and learning entirely."""
    script(brain, {})
    result = StreamResult()
    await collect(brain.complete_stream(
        CompletionRequest(messages=MSG, model="test/alpha", product="valluvan"), result=result))
    summary = brain.usage.get_summary()
    assert summary["total_requests"] == 1 and summary["total_tokens"] == 18
    assert summary["by_product"]["valluvan"]["requests"] == 1
    assert perf(brain, "test/alpha").successes == 1
    assert brain.models["test/alpha"].total_requests == 1
    assert brain.lookup_request(result.request_id) == ("test/alpha", "general")


async def test_stream_fails_over_before_the_first_chunk(brain):
    """Streaming used to try one model and stop."""
    calls = script(brain, {"test/alpha": [RuntimeError("connection refused")],
                           "test/beta": ["from ", "beta"]})
    result = StreamResult()
    chunks = await collect(brain.complete_stream(
        CompletionRequest(messages=MSG, model="test/alpha"), result=result))
    assert chunks == ["from ", "beta"] and calls == ["test/alpha", "test/beta"]
    assert result.model == "test/beta" and result.models_tried == ["test/alpha", "test/beta"]
    assert perf(brain, "test/alpha").failures == 1 and perf(brain, "test/beta").successes == 1


async def test_stream_does_not_switch_models_mid_answer(brain):
    calls = script(brain, {"test/alpha": ["Half an ans", RuntimeError("socket closed")]})
    got = []
    with pytest.raises(RuntimeError, match="socket closed"):
        async for c in brain.complete_stream(CompletionRequest(messages=MSG, model="test/alpha")):
            got.append(c)
    assert got == ["Half an ans"] and calls == ["test/alpha"]
    assert perf(brain, "test/alpha").failures == 1
    assert brain.usage.get_summary()["total_requests"] == 0


async def test_empty_stream_counts_as_a_failure_and_fails_over(brain):
    calls = script(brain, {"test/alpha": [], "test/beta": ["real answer"]})
    chunks = await collect(brain.complete_stream(CompletionRequest(messages=MSG, model="test/alpha")))
    assert chunks == ["real answer"] and calls == ["test/alpha", "test/beta"]


async def test_stream_with_no_model_uses_the_router_not_a_hard_coded_default(brain):
    calls = script(brain, {})
    await collect(brain.complete_stream(CompletionRequest(messages=MSG)))
    assert calls and calls[0] in brain.models


async def test_stream_honours_caller_preferred_fallbacks(brain):
    brain.models["test/gamma"] = ModelConfig(
        id="test/gamma", provider=ProviderType.CUSTOM, name="gamma", is_local=True)
    calls = script(brain, {"test/alpha": [RuntimeError("down")], "test/gamma": ["g"]})
    await collect(brain.complete_stream(
        CompletionRequest(messages=MSG, model="test/alpha"), preferred=["test/gamma"]))
    assert calls == ["test/alpha", "test/gamma"]


async def test_stream_respects_the_rate_limit(brain):
    script(brain, {})
    brain.providers[ProviderType.CUSTOM].rate_limit_rpm = 1
    await collect(brain.complete_stream(CompletionRequest(messages=MSG, model="test/alpha")))
    with pytest.raises(RuntimeError, match="rate limit"):
        await collect(brain.complete_stream(CompletionRequest(messages=MSG, model="test/alpha")))


async def test_all_streams_failing_raises(brain):
    script(brain, {"test/alpha": [RuntimeError("a")], "test/beta": [RuntimeError("b")]})
    with pytest.raises(RuntimeError, match="All providers failed"):
        await collect(brain.complete_stream(CompletionRequest(messages=MSG)))


# ── provider wire formats, against real local HTTP servers ──

async def serve(handler, path):
    app = web.Application()
    app.router.add_post(path, handler)
    server = TestServer(app)
    await server.start_server()
    return server, str(server.make_url("")).rstrip("/")


async def lines(request, items, sse=False):
    resp = web.StreamResponse()
    await resp.prepare(request)
    for item in items:
        text = item if isinstance(item, str) else json.dumps(item)
        await resp.write((f"data: {text}\n\n" if sse else text + "\n").encode())
    return resp


async def test_ollama_stream_captures_tokens_and_finish_reason(brain):
    async def handler(request):
        return await lines(request, [
            {"message": {"content": "Hel"}, "done": False},
            {"message": {"content": "lo"}, "done": False},
            {"message": {"content": ""}, "done": True, "done_reason": "length",
             "prompt_eval_count": 12, "eval_count": 34},
        ])
    server, url = await serve(handler, "/api/chat")
    try:
        model = ModelConfig(id="ollama/tiny", provider=ProviderType.OLLAMA, name="t", endpoint=url)
        meta = StreamResult()
        assert await collect(brain._stream_provider(model, CompletionRequest(messages=MSG), meta)) == ["Hel", "lo"]
        assert meta.usage == {"prompt_tokens": 12, "completion_tokens": 34}
        assert meta.finish_reason == "length"
    finally:
        await brain.close(); await server.close()


async def test_ollama_http_error_raises_instead_of_an_empty_stream(brain):
    async def handler(request):
        return web.json_response({"error": "model 'tiny' not found"}, status=404)
    server, url = await serve(handler, "/api/chat")
    try:
        model = ModelConfig(id="ollama/tiny", provider=ProviderType.OLLAMA, name="t", endpoint=url)
        with pytest.raises(RuntimeError, match="404.*not found"):
            await collect(brain._stream_provider(model, CompletionRequest(messages=MSG)))
    finally:
        await brain.close(); await server.close()


async def test_openai_compatible_stream_reads_usage_chunk(brain):
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return await lines(request, [
            {"choices": [{"delta": {"role": "assistant", "content": "Hi"}}]},
            {"choices": [{"delta": {"content": " there"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
            "[DONE]",
        ], sse=True)
    server, url = await serve(handler, "/chat/completions")
    try:
        brain.providers[ProviderType.GROQ] = ProviderConfig(
            type=ProviderType.GROQ, name="groq", base_url=url, api_key="k")
        model = ModelConfig(id="groq/fast-model", provider=ProviderType.GROQ, name="f")
        meta = StreamResult()
        assert await collect(brain._stream_provider(model, CompletionRequest(messages=MSG), meta)) == ["Hi", " there"]
        assert meta.usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        assert seen["stream_options"] == {"include_usage": True} and seen["model"] == "fast-model"
    finally:
        await brain.close(); await server.close()


async def test_unknown_openai_compatible_provider_is_not_sent_stream_options(brain):
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return await lines(request, [{"choices": [{"delta": {"content": "x"}}]}, "[DONE]"], sse=True)
    server, url = await serve(handler, "/chat/completions")
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        await collect(brain._stream_provider(brain.models["test/alpha"], CompletionRequest(messages=MSG)))
        assert "stream_options" not in seen
    finally:
        await brain.close(); await server.close()


async def test_openai_compatible_http_error_raises(brain):
    async def handler(request):
        return web.json_response({"error": {"message": "bad key"}}, status=401)
    server, url = await serve(handler, "/chat/completions")
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        with pytest.raises(RuntimeError, match="401"):
            await collect(brain._stream_provider(brain.models["test/alpha"], CompletionRequest(messages=MSG)))
    finally:
        await brain.close(); await server.close()


async def test_anthropic_stream_captures_usage_and_mid_stream_errors(brain):
    async def good(request):
        return await lines(request, [
            {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Yes"}},
            {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 4}},
            {"type": "message_stop"},
        ], sse=True)

    async def overloaded(request):
        return await lines(request, [
            {"type": "content_block_delta", "delta": {"text": "Par"}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        ], sse=True)

    model = ModelConfig(id="claude-test", provider=ProviderType.ANTHROPIC, name="c")
    for handler, check in ((good, "ok"), (overloaded, "error")):
        server, url = await serve(handler, "/v1/messages")
        try:
            brain.providers[ProviderType.ANTHROPIC] = ProviderConfig(
                type=ProviderType.ANTHROPIC, name="a", base_url=url, api_key="k")
            meta = StreamResult()
            if check == "ok":
                assert await collect(brain._stream_provider(model, CompletionRequest(messages=MSG), meta)) == ["Yes"]
                assert meta.usage == {"prompt_tokens": 9, "completion_tokens": 4}
                assert meta.finish_reason == "length"
            else:
                with pytest.raises(RuntimeError, match="Overloaded"):
                    await collect(brain._stream_provider(model, CompletionRequest(messages=MSG), meta))
        finally:
            await brain.close(); await server.close()


# ── HTTP layer ──

@pytest.fixture
def api(monkeypatch):
    b = main.brain
    monkeypatch.setitem(b.models, "test/alpha", ModelConfig(
        id="test/alpha", provider=ProviderType.CUSTOM, name="alpha", is_local=True))
    monkeypatch.setitem(b.providers, ProviderType.CUSTOM, ProviderConfig(
        type=ProviderType.CUSTOM, name="fake", base_url="http://fake", rate_limit_rpm=1000))
    monkeypatch.setattr(b, "_stream_provider", b._stream_provider)  # restored after the test
    plans = {}
    calls = script(b, plans)
    c = TestClient(main.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8200")
    c.plans, c.calls = plans, calls
    return c


def events(response):
    out = []
    for line in response.text.splitlines():
        if line.startswith("data: "):
            out.append(line[6:] if line == "data: [DONE]" else json.loads(line[6:]))
    return out


def post_stream(api, **body):
    return api.post("/api/v1/chat/completions", json={
        "messages": MSG, "stream": True, **body})


def test_sse_stream_is_openai_shaped_and_ends_with_usage(api):
    api.plans["test/alpha"] = ["Heat ", "pump"]
    ev = events(post_stream(api, model="test/alpha"))
    assert ev[-1] == "[DONE]"
    first, second, final, usage = ev[0], ev[1], ev[-3], ev[-2]
    assert first["object"] == "chat.completion.chunk" and first["model"] == "test/alpha"
    assert first["choices"][0]["delta"] == {"content": "Heat ", "role": "assistant"}
    assert second["choices"][0]["delta"] == {"content": "pump"}
    assert final["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert usage["choices"] == [] and usage["usage"]["total_tokens"] == 18
    assert usage["request_id"] and first["id"] == f"chatcmpl-{usage['request_id']}"


def test_sse_stream_reports_upstream_failure_as_an_error_event(api):
    api.plans["test/alpha"] = ["Half", RuntimeError("socket closed")]
    ev = events(post_stream(api, model="test/alpha"))
    assert ev[0]["choices"][0]["delta"]["content"] == "Half"
    assert ev[-2]["error"]["message"] == "socket closed" and ev[-1] == "[DONE]"


def test_ensemble_smart_mode_streams_token_by_token(api):
    """It used to wait for the whole answer and send it as one chunk."""
    default = ["one ", "two ", "three"]
    for m in main.brain.models:
        api.plans[m] = default
    ev = events(post_stream(api, model="ensemble/smart"))
    deltas = [e["choices"][0]["delta"].get("content") for e in ev[:-1]
              if e.get("choices") and e["choices"][0]["delta"].get("content")]
    assert deltas == default
    usage = ev[-2]
    assert usage["provider"] == "ensemble" and usage["usage"]["total_tokens"] == 18
    assert usage["model"] == api.calls[-1]


def test_ensemble_consensus_stream_is_buffered_but_reports_usage(api, monkeypatch):
    from core.brain import CompletionResponse

    async def fake_call(model, req):
        return CompletionResponse(id="x", content="Use PostgreSQL.", model=model.id,
                                  provider="ollama", latency_ms=50, request_id="r",
                                  usage={"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11})
    monkeypatch.setattr(main.brain, "_call_provider", fake_call)
    ev = events(post_stream(api, model="ensemble/consensus"))
    assert ev[-1] == "[DONE]" and ev[0]["choices"][0]["delta"]["content"]
    assert ev[-2]["usage"]["total_tokens"] >= 11      # every model consulted is counted


def test_ensemble_non_stream_reports_real_usage(api, monkeypatch):
    from core.brain import CompletionResponse

    async def fake_call(model, req):
        return CompletionResponse(id="x", content="An answer.", model=model.id, provider="ollama",
                                  latency_ms=50, request_id="r", cost=0.002,
                                  usage={"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11})
    monkeypatch.setattr(main.brain, "_call_provider", fake_call)
    body = api.post("/api/v1/chat/completions", json={"messages": MSG, "model": "ensemble/smart"}).json()
    assert body["usage"]["total_tokens"] == 11 and body["cost_usd"] == pytest.approx(0.002)


def test_websocket_stream_ends_with_usage(api):
    api.plans["test/alpha"] = ["a", "b"]
    with api.websocket_connect("ws://127.0.0.1:8200/ws") as ws:
        ws.send_text(json.dumps({"type": "chat", "model": "test/alpha", "messages": MSG}))
        assert ws.receive_json() == {"type": "chunk", "content": "a"}
        assert ws.receive_json() == {"type": "chunk", "content": "b"}
        done = ws.receive_json()
        assert done["type"] == "done" and done["model"] == "test/alpha"
        assert done["usage"]["total_tokens"] == 18 and done["request_id"]


def test_websocket_reports_failure_and_stays_open(api):
    for m in main.brain.models:
        api.plans[m] = [RuntimeError("down")]
    with api.websocket_connect("ws://127.0.0.1:8200/ws") as ws:
        ws.send_text(json.dumps({"type": "chat", "model": "test/alpha", "messages": MSG}))
        assert ws.receive_json()["type"] == "error"
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json() == {"type": "pong"}
