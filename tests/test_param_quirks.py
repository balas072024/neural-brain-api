"""Models differ in the request parameters they accept; the gateway adapts."""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core.brain import CompletionRequest, ModelConfig, ProviderConfig, ProviderType

MSG = [{"role": "user", "content": "hi"}]


async def serve(handler):
    app = web.Application()
    app.router.add_post("/chat/completions", handler)
    server = TestServer(app)
    await server.start_server()
    return server, str(server.make_url("")).rstrip("/")


def reasoning_model_handler(bodies, stream=False):
    """Behaves like an OpenAI reasoning model: no max_tokens, no custom temperature."""
    async def handler(request):
        body = await request.json()
        bodies.append(body)
        for param, msg in (("max_tokens", "Unsupported parameter: 'max_tokens' is not supported with this model. "
                                          "Use 'max_completion_tokens' instead."),
                           ("temperature", "Unsupported value: 'temperature' does not support 0.2 with this model.")):
            if param in body:
                return web.json_response({"error": {"message": msg, "param": param}}, status=400)
        if not stream:
            return web.json_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
        resp = web.StreamResponse()
        await resp.prepare(request)
        await resp.write(b'data: {"choices": [{"delta": {"content": "ok"}}]}\n\ndata: [DONE]\n\n')
        return resp
    return handler


def openai(brain, url):
    brain.providers[ProviderType.OPENAI] = ProviderConfig(
        type=ProviderType.OPENAI, name="openai", base_url=url, api_key="k")
    return ModelConfig(id="gpt-reasoner", provider=ProviderType.OPENAI, name="r")


async def test_openai_gets_max_completion_tokens_and_learns_to_drop_temperature(brain):
    bodies = []
    server, url = await serve(reasoning_model_handler(bodies))
    try:
        model = openai(brain, url)
        req = lambda: CompletionRequest(messages=MSG, temperature=0.2, max_tokens=99)
        assert (await brain._call_openai_compatible(model, req())).content == "ok"
        assert len(bodies) == 2                                   # one rejection, one success
        assert bodies[-1]["max_completion_tokens"] == 99
        assert "max_tokens" not in bodies[0] and "temperature" not in bodies[-1]
        # learned: the next request is right first time
        await brain._call_openai_compatible(model, req())
        assert len(bodies) == 3 and "temperature" not in bodies[-1]
    finally:
        await brain.close(); await server.close()


async def test_other_providers_learn_the_max_tokens_rename(brain):
    bodies = []
    server, url = await serve(reasoning_model_handler(bodies))
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        resp = await brain._call_openai_compatible(
            brain.models["test/alpha"], CompletionRequest(messages=MSG, temperature=0.2, max_tokens=50))
        assert resp.content == "ok" and len(bodies) == 3
        assert bodies[0]["max_tokens"] == 50 and bodies[-1]["max_completion_tokens"] == 50
    finally:
        await brain.close(); await server.close()


async def test_streaming_adapts_too_and_sends_the_working_request_exactly_once(brain):
    bodies = []
    server, url = await serve(reasoning_model_handler(bodies, stream=True))
    try:
        model = openai(brain, url)
        req = lambda: CompletionRequest(messages=MSG, temperature=0.2)
        assert [c async for c in brain._stream_provider(model, req())] == ["ok"]
        assert len(bodies) == 2
        assert [c async for c in brain._stream_provider(model, req())] == ["ok"]
        assert len(bodies) == 3                                   # no duplicate upstream call
    finally:
        await brain.close(); await server.close()


async def test_a_real_error_is_not_mistaken_for_a_parameter_problem(brain):
    calls = []

    async def handler(request):
        calls.append(1)
        return web.json_response({"error": {"message": "Unsupported parameter: 'messages'"}}, status=400)
    server, url = await serve(handler)
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        with pytest.raises(RuntimeError, match="400"):
            await brain._call_openai_compatible(brain.models["test/alpha"], CompletionRequest(messages=MSG))
        assert len(calls) == 1                                    # no retry loop
    finally:
        await brain.close(); await server.close()


async def test_every_streamed_request_reaches_the_provider_once(brain):
    """Guards against paying for an answer twice."""
    calls = []

    async def handler(request):
        calls.append(await request.json())
        resp = web.StreamResponse()
        await resp.prepare(request)
        await resp.write(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\ndata: [DONE]\n\n')
        return resp
    server, url = await serve(handler)
    try:
        brain.providers[ProviderType.CUSTOM].base_url = url
        for _ in range(3):
            assert [c async for c in brain.complete_stream(
                CompletionRequest(messages=MSG, model="test/alpha"))] == ["x"]
        assert len(calls) == 3
    finally:
        await brain.close(); await server.close()
