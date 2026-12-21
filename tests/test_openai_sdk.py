"""The official OpenAI client library must be able to talk to the gateway.
Skipped when the library is not installed (it is not a runtime dependency)."""
import json

import httpx
import pytest

openai = pytest.importorskip("openai")

import api.main as main  # noqa: E402
from core.brain import CompletionResponse, ModelConfig, ProviderConfig, ProviderType  # noqa: E402

WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
CALL_DELTAS = [
    {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]},
    {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": "Abu Dhabi"}'}}]},
]


@pytest.fixture
def sdk(monkeypatch):
    b = main.brain
    monkeypatch.setitem(b.models, "test/alpha", ModelConfig(
        id="test/alpha", provider=ProviderType.CUSTOM, name="alpha", is_local=True))
    monkeypatch.setitem(b.providers, ProviderType.CUSTOM, ProviderConfig(
        type=ProviderType.CUSTOM, name="fake", base_url="http://fake", rate_limit_rpm=1000))

    async def fake_call(model, req):
        if req.tools and req.messages[-1]["role"] != "tool":
            return CompletionResponse(id="", content="", model=model.id, provider="custom", finish_reason="tool_calls",
                                      usage={"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
                                      tool_calls=[{"id": "call_1", "type": "function", "function": {
                                          "name": "get_weather", "arguments": '{"city": "Abu Dhabi"}'}}])
        return CompletionResponse(id="", content="It is 31C.", model=model.id, provider="custom",
                                  usage={"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7})

    async def fake_stream(model, req, meta=None):
        for item in (CALL_DELTAS if req.tools else ["It ", "is ", "31C."]):
            yield item
        if meta is not None:
            meta.usage.update({"prompt_tokens": 3, "completion_tokens": 4})
    monkeypatch.setattr(b, "_call_provider", b._call_provider)
    monkeypatch.setattr(b, "_stream_provider", fake_stream)
    b._call_provider = lambda model, req: _wrap(b, fake_call, model, req)
    b.cache.clear()
    transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 50000))
    return openai.AsyncOpenAI(base_url="http://127.0.0.1:8200/api/v1", api_key="sk-placeholder",
                              http_client=httpx.AsyncClient(transport=transport), max_retries=0)


async def _wrap(brain, fake, model, req):
    resp = await fake(model, req)
    resp.request_id = "req-1"
    resp.id = resp.id or "chatcmpl-req-1"
    return resp


async def test_sdk_reads_a_plain_answer(sdk):
    r = await sdk.chat.completions.create(model="test/alpha", messages=[{"role": "user", "content": "weather?"}])
    assert r.choices[0].message.content == "It is 31C." and r.choices[0].finish_reason == "stop"
    assert r.usage.total_tokens == 7 and r.id


async def test_sdk_reads_a_stream_with_usage(sdk):
    text, finish, usage = "", None, None
    stream = await sdk.chat.completions.create(model="test/alpha", stream=True,
                                               messages=[{"role": "user", "content": "weather?"}])
    async for chunk in stream:
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
            finish = chunk.choices[0].finish_reason or finish
        if chunk.usage:
            usage = chunk.usage
    assert text == "It is 31C." and finish == "stop" and usage.total_tokens == 7


async def test_sdk_tool_call_round_trip(sdk):
    question = {"role": "user", "content": "weather?"}
    r = await sdk.chat.completions.create(model="test/alpha", messages=[question], tools=WEATHER)
    call = r.choices[0].message.tool_calls[0]
    assert call.function.name == "get_weather" and json.loads(call.function.arguments) == {"city": "Abu Dhabi"}
    assert r.choices[0].finish_reason == "tool_calls" and r.choices[0].message.content is None
    final = await sdk.chat.completions.create(model="test/alpha", tools=WEATHER, messages=[
        question, r.choices[0].message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": "31C"}])
    assert final.choices[0].message.content == "It is 31C."


async def test_sdk_reads_streamed_tool_calls(sdk):
    name, args, finish = "", "", None
    stream = await sdk.chat.completions.create(model="test/alpha", stream=True, tools=WEATHER,
                                               messages=[{"role": "user", "content": "weather?"}])
    async for chunk in stream:
        if chunk.choices:
            for d in chunk.choices[0].delta.tool_calls or []:
                name += d.function.name or ""
                args += d.function.arguments or ""
            finish = chunk.choices[0].finish_reason or finish
    assert name == "get_weather" and json.loads(args) == {"city": "Abu Dhabi"} and finish == "tool_calls"
