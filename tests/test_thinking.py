"""Thinking models (qwen3, deepseek-r1 ...) on Ollama."""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core.brain import CompletionRequest, ModelConfig, ProviderType, StreamResult

MSG = [{"role": "user", "content": "Reply with only: zx81"}]


@pytest.fixture
async def ollama(brain):
    """Behaves like Ollama serving a thinking model: unless told think=false, it
    spends a small token budget entirely on thinking and returns no answer."""
    bodies = []
    state = {"rejects_think": False}

    async def chat(request):
        body = await request.json()
        bodies.append(body)
        if state["rejects_think"] and "think" in body:
            return web.json_response({"error": '"tiny" does not support thinking'}, status=400)
        thinks = body.get("think") is not False and not state["rejects_think"]
        budget = body["options"]["num_predict"]
        if thinks and budget < 200:
            final = {"message": {"content": "", "thinking": "Let me consider what the user wants"},
                     "done": True, "done_reason": "length", "prompt_eval_count": 10, "eval_count": budget}
            parts = [{"message": {"content": "", "thinking": "Let me consider "}, "done": False}]
        else:
            final = {"message": {"content": "zx81", **({"thinking": "Simple."} if thinks else {})},
                     "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 4}
            parts = [{"message": {"content": "zx"}, "done": False}, {"message": {"content": "81"}, "done": False}]
        if not body["stream"]:
            return web.json_response(final)
        resp = web.StreamResponse()
        await resp.prepare(request)
        end = {**final, "message": {"content": ""}}
        for item in parts + [end]:
            await resp.write((json.dumps(item) + "\n").encode())
        return resp

    app = web.Application()
    app.router.add_post("/api/chat", chat)
    server = TestServer(app)
    await server.start_server()
    model = ModelConfig(id="ollama/tiny", provider=ProviderType.OLLAMA, name="t", is_local=True,
                        endpoint=str(server.make_url("")).rstrip("/"))
    brain.models[model.id] = model
    yield {"brain": brain, "model": model, "bodies": bodies, "state": state}
    await brain.close()
    await server.close()


async def test_budget_spent_on_thinking_is_retried_with_thinking_off(ollama):
    """Seen live with qwen3:14b at max_tokens=60: an empty answer, finish_reason length."""
    b, bodies = ollama["brain"], ollama["bodies"]
    resp = await b._call_local(ollama["model"], CompletionRequest(messages=MSG, max_tokens=60))
    assert resp.content == "zx81" and resp.finish_reason == "stop"
    assert "think" not in bodies[0] and bodies[1]["think"] is False
    assert resp.usage["completion_tokens"] == 64            # both attempts are counted


async def test_same_rescue_when_streaming(ollama):
    b, bodies = ollama["brain"], ollama["bodies"]
    result = StreamResult()
    chunks = [c async for c in b.complete_stream(
        CompletionRequest(messages=MSG, model="ollama/tiny", max_tokens=60), result=result)]
    assert chunks == ["zx", "81"] and result.model == "ollama/tiny"      # same model, no failover
    assert len(bodies) == 2 and bodies[1]["think"] is False
    assert result.usage["completion_tokens"] == 64


async def test_thinking_is_kept_when_the_budget_allows_it(ollama):
    resp = await ollama["brain"]._call_local(ollama["model"], CompletionRequest(messages=MSG, max_tokens=4096))
    assert resp.content == "zx81" and resp.reasoning == "Simple." and len(ollama["bodies"]) == 1


async def test_think_false_is_passed_through_and_never_retried(ollama):
    resp = await ollama["brain"]._call_local(ollama["model"], CompletionRequest(messages=MSG, max_tokens=60, think=False))
    assert resp.content == "zx81" and ollama["bodies"] == [ollama["bodies"][0]]
    assert ollama["bodies"][0]["think"] is False


async def test_asking_for_thinking_is_respected_even_if_it_returns_nothing(ollama):
    """think=True is the caller's explicit choice; the gateway does not override it."""
    resp = await ollama["brain"]._call_local(ollama["model"], CompletionRequest(messages=MSG, max_tokens=60, think=True))
    assert resp.content == "" and len(ollama["bodies"]) == 1


async def test_a_server_without_the_think_switch_is_remembered(ollama):
    ollama["state"]["rejects_think"] = True
    b = ollama["brain"]
    req = lambda: CompletionRequest(messages=MSG, max_tokens=60, think=False)
    assert (await b._call_local(ollama["model"], req())).content == "zx81"
    assert len(ollama["bodies"]) == 2 and "think" not in ollama["bodies"][1]
    assert [c async for c in b._stream_provider(ollama["model"], req())] == ["zx", "81"]
    assert len(ollama["bodies"]) == 3 and "think" not in ollama["bodies"][2]     # learned: no wasted call


def test_think_changes_the_cache_key():
    from core.brain import PromptCache, CompletionResponse
    c = PromptCache()
    c.set(CompletionRequest(messages=MSG, temperature=0), CompletionResponse(id="1", content="a", model="m", provider="p"))
    assert c.get(CompletionRequest(messages=MSG, temperature=0, think=False)) is None


def test_api_accepts_think_and_openai_reasoning_effort(monkeypatch):
    from starlette.testclient import TestClient
    import api.main as main
    from core.brain import CompletionResponse, ProviderConfig
    b = main.brain
    monkeypatch.setitem(b.models, "test/alpha", ModelConfig(id="test/alpha", provider=ProviderType.CUSTOM, name="a", is_local=True))
    monkeypatch.setitem(b.providers, ProviderType.CUSTOM, ProviderConfig(type=ProviderType.CUSTOM, name="f", base_url="http://f", rate_limit_rpm=1000))
    seen = []

    async def fake(model, req):
        seen.append(req.think)
        return CompletionResponse(id="x", content="ok", model=model.id, provider="custom", reasoning="because")
    monkeypatch.setattr(b, "_call_provider", fake)
    c = TestClient(main.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8200")
    base = {"model": "test/alpha", "messages": MSG}
    first = c.post("/api/v1/chat/completions", json=base).json()
    c.post("/api/v1/chat/completions", json={**base, "think": False})
    c.post("/api/v1/chat/completions", json={**base, "reasoning_effort": "none"})
    c.post("/api/v1/chat/completions", json={**base, "reasoning_effort": "high"})
    assert seen == [None, False, False, None]
    assert first["choices"][0]["message"]["reasoning_content"] == "because"
