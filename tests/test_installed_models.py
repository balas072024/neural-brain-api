"""Only Ollama models that are actually installed get tried."""
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from core.brain import CompletionRequest, ModelConfig, NeuralBrain, ProviderType
from core.ensemble import EnsembleEngine

MSG = [{"role": "user", "content": "hello there"}]
INSTALLED = ["gemma3:27b", "qwen3:14b", "thee:small", "phi4:latest", "nomic-embed-text:latest"]


@pytest.fixture
async def mac(tmp_path, monkeypatch):
    """A full-catalog brain talking to an Ollama that has only a few models."""
    chats = []

    async def tags(request):
        return web.json_response({"models": [{"name": n} for n in request.app["installed"]]})

    async def chat(request):
        body = await request.json()
        chats.append(body["model"])
        if body["model"] not in request.app["installed"]:
            return web.json_response({"error": f"model '{body['model']}' not found"}, status=404)
        return web.json_response({"message": {"content": f"hi from {body['model']}"}, "done": True,
                                  "prompt_eval_count": 1, "eval_count": 1})
    app = web.Application()
    app["installed"] = list(INSTALLED)
    app.router.add_get("/api/tags", tags)
    app.router.add_post("/api/chat", chat)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setenv("OLLAMA_URL", str(server.make_url("")).rstrip("/"))
    monkeypatch.setenv("NEURAL_BRAIN_DATA_DIR", str(tmp_path))
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    brain = NeuralBrain()
    brain.chats, brain.app = chats, app
    yield brain
    await brain.close()
    await server.close()


async def test_request_goes_straight_to_an_installed_model(mac):
    """Before: the top-ranked catalog models were tried first, installed or not,
    and seven misses in a row failed the request."""
    resp = await mac.complete(CompletionRequest(messages=MSG))
    assert resp.content.startswith("hi from")
    assert mac.chats == [resp.model.replace("ollama/", "")]          # one call, no misses
    assert mac.chats[0] in INSTALLED


async def test_availability_rules(mac):
    await mac.discover_ollama_models()
    assert mac.is_available("ollama/qwen3:14b")
    assert mac.is_available("ollama/phi4")                    # catalog id without tag = :latest
    assert not mac.is_available("ollama/qwen3:8b")            # in the catalog, not installed
    assert not mac.is_available("ollama/no-such-model")
    assert "ollama/nomic-embed-text:latest" not in mac.models  # embeddings are not chat models
    other_box = ModelConfig(id="ollama/remote:1b", provider=ProviderType.OLLAMA, name="r",
                            endpoint="http://gpu-box:11434")
    mac.models[other_box.id] = other_box
    assert mac.is_available(other_box.id)                     # another server: not ours to judge


async def test_an_uninstalled_model_asked_for_by_name_is_skipped_not_called(mac):
    resp = await mac.complete(CompletionRequest(messages=MSG, model="ollama/qwen3:8b"))
    assert "qwen3:8b" not in mac.chats and resp.model != "ollama/qwen3:8b"


async def test_nothing_is_ruled_out_before_ollama_has_answered(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_DATA_DIR", str(tmp_path))
    brain = NeuralBrain()
    assert brain.is_available("ollama/qwen3:8b")


async def test_models_pulled_or_removed_later_are_noticed(mac):
    await mac.complete(CompletionRequest(messages=MSG))
    mac.app["installed"].remove("gemma3:27b")
    mac.app["installed"].append("qwen3:8b")
    mac._ollama_checked_at = 0            # as if five minutes had passed
    await mac.complete(CompletionRequest(messages=MSG, temperature=0.1))
    assert mac.is_available("ollama/qwen3:8b") and not mac.is_available("ollama/gemma3:27b")


async def test_ensemble_picks_installed_models_largest_first(mac):
    await mac.discover_ollama_models()
    ensemble = EnsembleEngine(mac)
    c = ensemble.classify_query([{"role": "user", "content": "translate this sentence to French"}])
    picked = [c.specialist] + c.fallbacks
    assert all(mac.is_available(m) for m in picked)
    result = await ensemble.complete(MSG, mode="strongest")
    assert result.model_used != "none" and mac.is_available(result.model_used)
    assert EnsembleEngine._size_rank("ollama/gemma3:27b") < EnsembleEngine._size_rank("ollama/qwen3:14b") \
        < EnsembleEngine._size_rank("ollama/thee:small")
