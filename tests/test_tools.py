"""Tool calling: OpenAI format at the edge, translated per provider."""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from starlette.testclient import TestClient

import api.main as main
from core import tools as tf
from core.brain import (
    CompletionRequest, CompletionResponse, ModelConfig, ProviderConfig, ProviderType, StreamResult,
)

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
MSG = [{"role": "user", "content": "Weather in Abu Dhabi?"}]
CALL = {"id": "call_1", "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Abu Dhabi"}'}}
HISTORY = MSG + [
    {"role": "assistant", "content": None, "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": "call_1", "content": "31C, clear"},
]


# ── format translation ──

def test_tool_definitions_are_normalised_from_any_accepted_shape():
    bare = {"name": "get_weather", "description": "d", "parameters": {"type": "object"}}
    anthropic = {"name": "get_weather", "input_schema": {"type": "object"}}
    for shape in (WEATHER, bare, anthropic):
        out = tf.normalize_tools([shape])
        assert out[0]["type"] == "function" and out[0]["function"]["name"] == "get_weather"
        assert "function" not in out[0]["function"]          # never double-wrapped
    assert tf.normalize_tools([{"description": "no name"}, "junk"]) == []


def test_anthropic_tools_and_choice():
    assert tf.to_anthropic_tools([WEATHER]) == [{
        "name": "get_weather", "description": "Current weather for a city",
        "input_schema": WEATHER["function"]["parameters"]}]
    assert tf.to_anthropic_tool_choice("auto") is None
    assert tf.to_anthropic_tool_choice("required") == {"type": "any"}
    assert tf.to_anthropic_tool_choice({"type": "function", "function": {"name": "f"}}) == {"type": "tool", "name": "f"}


def test_history_is_translated_for_anthropic():
    two_results = HISTORY[:2] + [
        {"role": "tool", "tool_call_id": "call_1", "content": "31C"},
        {"role": "tool", "tool_call_id": "call_2", "content": "humid"},
    ]
    msgs, system = tf.to_anthropic_messages(
        [{"role": "system", "content": "Be brief."}] + two_results, system="You are a bot.")
    assert system == "You are a bot.\n\nBe brief."
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == [{"type": "tool_use", "id": "call_1", "name": "get_weather",
                                   "input": {"city": "Abu Dhabi"}}]
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["call_1", "call_2"]


def test_ollama_history_gets_object_arguments():
    out = tf.to_ollama_messages(HISTORY)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Abu Dhabi"}
    assert out[1]["content"] == "" and out[2] == HISTORY[2]


def test_streamed_deltas_assemble_into_complete_calls():
    a = tf.ToolCallAssembler()
    a.add([{"index": 0, "id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": ""}}])
    a.add([{"index": 0, "function": {"arguments": '{"city": '}}])
    a.add([{"index": 0, "function": {"arguments": '"Dubai"}'}}, {"index": 1, "function": {"name": "now"}}])
    calls = a.result()
    assert calls[0] == {"id": "call_9", "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Dubai"}'}}
    assert calls[1]["function"] == {"name": "now", "arguments": "{}"} and calls[1]["id"].startswith("call_")


# ── provider wire formats ──

async def serve(handler, path):
    app = web.Application()
    app.router.add_post(path, handler)
    server = TestServer(app)
    await server.start_server()
    return server, str(server.make_url("")).rstrip("/")


async def sse(request, items):
    resp = web.StreamResponse()
    await resp.prepare(request)
    for item in items:
        await resp.write(f"data: {item if isinstance(item, str) else json.dumps(item)}\n\n".encode())
    return resp


def tool_req(**kw):
    return CompletionRequest(messages=HISTORY, tools=[WEATHER["function"]], **kw)   # bare shape in


async def test_openai_compatible_sends_tools_once_wrapped_and_returns_calls(brain):
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return web.json_response({"id": "x", "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [CALL]}}], "usage": {"total_tokens": 9}})
    server, url = await serve(handler, "/chat/completions")
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        resp = await brain._call_openai_compatible(
            brain.models["test/alpha"], tool_req(tool_choice="required", stop=["END"],
                                                 response_format={"type": "json_object"}))
        assert seen["tools"] == [WEATHER] and seen["tool_choice"] == "required"
        assert seen["stop"] == ["END"] and seen["response_format"] == {"type": "json_object"}
        assert seen["messages"][-1]["role"] == "tool"
        assert resp.tool_calls == [CALL] and resp.content == "" and resp.finish_reason == "tool_calls"
    finally:
        await brain.close(); await server.close()


async def test_upstream_id_is_sent_verbatim(brain):
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})
    server, url = await serve(handler, "/chat/completions")
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        model = ModelConfig(id="custom/vendor/big-model", provider=ProviderType.CUSTOM,
                            name="m", upstream_id="vendor/big-model")
        await brain._call_openai_compatible(model, CompletionRequest(messages=MSG))
        assert seen["model"] == "vendor/big-model"
    finally:
        await brain.close(); await server.close()


async def test_ollama_tools_round_trip(brain):
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return web.json_response({"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "Abu Dhabi"}}}]},
            "done": True, "done_reason": "stop", "prompt_eval_count": 3, "eval_count": 4})
    server, url = await serve(handler, "/api/chat")
    try:
        model = ModelConfig(id="ollama/tiny", provider=ProviderType.OLLAMA, name="t", endpoint=url)
        resp = await brain._call_local(model, tool_req(response_format={"type": "json_object"}))
        assert seen["tools"] == [WEATHER] and seen["format"] == "json"
        assert seen["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"city": "Abu Dhabi"}
        call = resp.tool_calls[0]
        assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Abu Dhabi"}'}
        assert call["id"].startswith("call_") and resp.finish_reason == "tool_calls"
    finally:
        await brain.close(); await server.close()


async def test_anthropic_tools_round_trip(brain):
    seen = {}

    async def handler(request):
        seen.update(await request.json())
        return web.json_response({"id": "msg_1", "stop_reason": "tool_use", "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Abu Dhabi"}}],
            "usage": {"input_tokens": 10, "output_tokens": 5}})
    server, url = await serve(handler, "/v1/messages")
    try:
        brain.providers[ProviderType.ANTHROPIC] = ProviderConfig(
            type=ProviderType.ANTHROPIC, name="a", base_url=url, api_key="k")
        model = ModelConfig(id="claude-test", provider=ProviderType.ANTHROPIC, name="c")
        resp = await brain._call_anthropic(model, tool_req(tool_choice="required", system="Be brief."))
        assert seen["tools"][0]["input_schema"] == WEATHER["function"]["parameters"]
        assert seen["tool_choice"] == {"type": "any"} and seen["system"] == "Be brief."
        assert seen["messages"][1]["content"][0]["type"] == "tool_use"
        assert seen["messages"][2]["content"][0]["type"] == "tool_result"
        assert resp.content == "Checking." and resp.finish_reason == "tool_calls"
        assert resp.tool_calls == [{"id": "toolu_1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Abu Dhabi"}'}}]
    finally:
        await brain.close(); await server.close()


async def collect(gen):
    return [c async for c in gen]


async def test_anthropic_streams_tool_calls_as_openai_deltas(brain):
    async def handler(request):
        return await sse(request, [
            {"type": "message_start", "message": {"usage": {"input_tokens": 8}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking."}},
            {"type": "content_block_start", "index": 1,
             "content_block": {"type": "tool_use", "id": "toolu_7", "name": "get_weather", "input": {}}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": ' "Dubai"}'}},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 6}},
        ])
    server, url = await serve(handler, "/v1/messages")
    try:
        brain.providers[ProviderType.ANTHROPIC] = ProviderConfig(
            type=ProviderType.ANTHROPIC, name="a", base_url=url, api_key="k")
        brain.models["claude-test"] = ModelConfig(id="claude-test", provider=ProviderType.ANTHROPIC, name="c")
        result = StreamResult()
        chunks = await collect(brain.complete_stream(
            CompletionRequest(messages=MSG, model="claude-test", tools=[WEATHER]), result=result))
        assert chunks[0] == "Checking."
        assert chunks[1]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert result.tool_calls == [{"id": "toolu_7", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Dubai"}'}}]
        assert result.finish_reason == "tool_calls"
    finally:
        await brain.close(); await server.close()


async def test_openai_compatible_streams_tool_call_deltas(brain):
    async def handler(request):
        return await sse(request, [
            {"choices": [{"delta": {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "call_5", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":"Al Ain"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        ])
    server, url = await serve(handler, "/chat/completions")
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        result = StreamResult()
        chunks = await collect(brain.complete_stream(
            CompletionRequest(messages=MSG, model="test/alpha", tools=[WEATHER]), result=result))
        assert all(isinstance(c, dict) for c in chunks) and len(chunks) == 2
        assert result.tool_calls[0]["function"]["arguments"] == '{"city":"Al Ain"}'
        # a tool-call-only answer is a valid answer, not an "empty response"
        assert brain.learning.performance["test/alpha"]["general"].successes == 1
    finally:
        await brain.close(); await server.close()


async def test_ollama_streams_whole_tool_calls(brain):
    async def handler(request):
        resp = web.StreamResponse()
        await resp.prepare(request)
        for item in [
            {"message": {"content": "", "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Fujairah"}}}]}, "done": False},
            {"message": {"content": ""}, "done": True, "done_reason": "stop",
             "prompt_eval_count": 2, "eval_count": 3},
        ]:
            await resp.write((json.dumps(item) + "\n").encode())
        return resp
    server, url = await serve(handler, "/api/chat")
    try:
        brain.models["ollama/tiny"] = ModelConfig(
            id="ollama/tiny", provider=ProviderType.OLLAMA, name="t", endpoint=url, is_local=True)
        result = StreamResult()
        await collect(brain.complete_stream(
            CompletionRequest(messages=MSG, model="ollama/tiny", tools=[WEATHER]), result=result))
        assert result.tool_calls[0]["function"] == {"name": "get_weather", "arguments": '{"city": "Fujairah"}'}
        assert result.finish_reason == "tool_calls"
    finally:
        await brain.close(); await server.close()


async def test_gemini_refuses_tools_so_the_router_moves_on(brain):
    gem = ModelConfig(id="gemini-test", provider=ProviderType.GOOGLE, name="g")
    brain.models["gemini-test"] = gem
    brain.providers[ProviderType.GOOGLE] = ProviderConfig(
        type=ProviderType.GOOGLE, name="g", base_url="http://unused", api_key="k")
    brain._call_provider = brain.__class__._call_provider.__get__(brain)

    async def openai_ok(model, req):
        return CompletionResponse(id="x", content="handled", model=model.id, provider="custom")
    brain._call_openai_compatible = openai_ok
    resp = await brain.complete(CompletionRequest(messages=MSG, model="gemini-test", tools=[WEATHER]))
    assert resp.model != "gemini-test" and resp.content == "handled"
    await brain.close()


# ── HTTP layer ──

@pytest.fixture
def api(monkeypatch):
    b = main.brain
    monkeypatch.setitem(b.models, "test/alpha", ModelConfig(
        id="test/alpha", provider=ProviderType.CUSTOM, name="alpha", is_local=True))
    monkeypatch.setitem(b.providers, ProviderType.CUSTOM, ProviderConfig(
        type=ProviderType.CUSTOM, name="fake", base_url="http://fake", rate_limit_rpm=1000))
    seen = {}

    async def fake_call(model, req):
        seen["req"], seen["model"] = req, model.id
        return CompletionResponse(id="x", content="", model=model.id, provider="custom",
                                  finish_reason="tool_calls", tool_calls=[CALL], request_id="r1")

    async def fake_stream(model, req, meta=None):
        seen["req"], seen["model"] = req, model.id
        yield {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                               "function": {"name": "get_weather", "arguments": ""}}]}
        yield {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": "Abu Dhabi"}'}}]}
    monkeypatch.setattr(b, "_call_provider", fake_call)
    monkeypatch.setattr(b, "_stream_provider", fake_stream)
    b.cache.clear()
    c = TestClient(main.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8200")
    c.seen = seen
    return c


def test_api_returns_tool_calls_and_forwards_the_request_fields(api):
    body = api.post("/api/v1/chat/completions", json={
        "model": "test/alpha", "messages": HISTORY, "tools": [WEATHER], "tool_choice": "required",
        "stop": "END", "top_p": 0.9, "response_format": {"type": "json_object"}}).json()
    choice = body["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": None, "tool_calls": [CALL]}
    assert choice["finish_reason"] == "tool_calls"
    req = api.seen["req"]
    assert req.tools == [WEATHER] and req.tool_choice == "required" and req.stop == ["END"]
    assert req.top_p == 0.9 and req.response_format == {"type": "json_object"}
    assert req.messages[-1]["role"] == "tool"


def test_api_streams_tool_call_deltas(api):
    r = api.post("/api/v1/chat/completions", json={
        "model": "test/alpha", "messages": MSG, "tools": [WEATHER], "stream": True})
    events = [json.loads(l[6:]) for l in r.text.splitlines()
              if l.startswith("data: ") and l != "data: [DONE]"]
    first = events[0]["choices"][0]["delta"]
    assert first["role"] == "assistant" and first["tool_calls"][0]["function"]["name"] == "get_weather"
    assert events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"city": "Abu Dhabi"}'
    assert events[2]["choices"][0]["finish_reason"] == "tool_calls"


def test_ensemble_with_tools_keeps_the_tool_conversation_intact(api):
    """The ensemble's message cleaning dropped tool calls; with tools it now only picks the model."""
    body = api.post("/api/v1/chat/completions", json={
        "model": "ensemble/smart", "messages": HISTORY, "tools": [WEATHER]}).json()
    assert body["choices"][0]["message"]["tool_calls"] == [CALL]
    req = api.seen["req"]
    assert req.messages == HISTORY and req.tools == [WEATHER]
    assert api.seen["model"] in main.brain.models
