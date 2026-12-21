"""The completion path: one route for every request, honest learning."""
import asyncio

import pytest

from core.brain import CompletionRequest, ModelConfig, ProviderType

MSG = [{"role": "user", "content": "What is the boiling point of water at sea level?"}]


def perf(brain, model_id, qtype="general"):
    return brain.learning.performance[model_id][qtype]


async def test_fast_long_answer_no_longer_scores_as_high_quality(brain):
    """Old rule: <2s and >100 chars = quality 1.0, whatever the answer said."""
    brain.fake.set("test/alpha", content="Confidently wrong. " * 20, latency_ms=300)
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert perf(brain, "test/alpha").ema_quality == 0.5   # neutral: no evidence


async def test_an_empty_answer_is_a_failed_attempt_and_the_next_model_answers(brain):
    """Streaming already worked this way; the buffered path returned the empty answer."""
    brain.fake.set("test/alpha", content="  ")
    resp = await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert resp.model == "test/beta" and resp.content.strip()
    assert perf(brain, "test/alpha").failures == 1


async def test_only_empty_answers_everywhere_is_an_error(brain):
    brain.fake.set("test/alpha", content=""); brain.fake.set("test/beta", content="")
    with pytest.raises(RuntimeError, match="empty response"):
        await brain.complete(CompletionRequest(messages=MSG))


async def test_explicit_model_requests_are_learned_from_and_counted(brain):
    """Previously the explicit-model path skipped learning and model stats."""
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert perf(brain, "test/alpha").total_requests == 1
    assert brain.models["test/alpha"].total_requests == 1


async def test_explicit_model_requests_respect_the_rate_limit(brain):
    brain.providers[ProviderType.CUSTOM].rate_limit_rpm = 2
    for _ in range(2):
        await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    with pytest.raises(RuntimeError, match="rate limit"):
        await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert len(brain.fake.calls) == 2


async def test_failed_explicit_model_falls_back_and_failure_is_recorded(brain):
    brain.fake.set("test/alpha", error="boom")
    resp = await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert resp.model == "test/beta"
    assert brain.fake.calls == ["test/alpha", "test/beta"]
    assert perf(brain, "test/alpha").failures == 1
    assert perf(brain, "test/beta").successes == 1


async def test_all_models_failing_raises(brain):
    brain.fake.set("test/alpha", error="a down"); brain.fake.set("test/beta", error="b down")
    with pytest.raises(RuntimeError, match="All providers failed"):
        await brain.complete(CompletionRequest(messages=MSG))


async def test_cache_hit_skips_the_provider_and_is_not_billed_twice(brain):
    req = lambda: CompletionRequest(messages=MSG, model="test/alpha", temperature=0)
    first = await brain.complete(req())
    second = await brain.complete(req())
    assert first.cached is False and second.cached is True
    assert len(brain.fake.calls) == 1
    assert brain.usage.get_summary()["total_cost_usd"] == pytest.approx(0.01)


async def test_request_with_tools_does_not_reuse_a_plain_answer(brain):
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha", temperature=0))
    with_tools = CompletionRequest(messages=MSG, model="test/alpha", temperature=0,
                                   tools=[{"name": "lookup", "parameters": {}}])
    resp = await brain.complete(with_tools)
    assert resp.cached is False and len(brain.fake.calls) == 2


async def test_feedback_can_be_tied_to_a_request_id(brain):
    resp = await brain.complete(CompletionRequest(messages=MSG, model="test/beta"))
    assert brain.lookup_request(resp.request_id) == ("test/beta", "general")
    assert brain.lookup_request("unknown") is None


def test_router_actually_uses_learned_rankings(brain):
    """The router used to be built without the learning engine and never got it."""
    assert brain.router.learning is brain.learning
    brain.models["test/gamma"] = ModelConfig(
        id="test/gamma", provider=ProviderType.CUSTOM, name="gamma", is_local=True)
    for mid, ok in (("test/alpha", False), ("test/beta", True), ("test/gamma", True)):
        for _ in range(10):
            brain.learning.record_request(mid, "code", latency_ms=400, success=ok)
    brain.learning.record_quality("test/gamma", "code", 1.0)
    order = [m.id for m in brain.router.select_model(
        CompletionRequest(messages=MSG), query_type="code")]
    assert order == ["test/gamma", "test/beta", "test/alpha"]


# ── optional judge ──

async def test_judge_is_off_by_default(brain):
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert brain.fake.calls == ["test/alpha"] and not brain._judge_tasks


async def test_sampled_judge_grades_the_answering_model(brain, monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_JUDGE_MODEL", "test/beta")
    monkeypatch.setenv("NEURAL_BRAIN_JUDGE_SAMPLE_RATE", "1")
    brain.fake.set("test/beta", content="5")
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    await asyncio.gather(*brain._judge_tasks)
    assert brain.fake.calls == ["test/alpha", "test/beta"]
    assert perf(brain, "test/alpha").ema_quality == pytest.approx(0.6)   # 0.5 -> EMA toward 1.0
    # The judge call itself is not a routed request and is not learned from.
    assert "test/beta" not in brain.learning.performance


async def test_a_model_never_judges_itself(brain, monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_JUDGE_MODEL", "test/alpha")
    monkeypatch.setenv("NEURAL_BRAIN_JUDGE_SAMPLE_RATE", "1")
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    assert brain.fake.calls == ["test/alpha"]


async def test_unparseable_judge_reply_changes_nothing(brain, monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_JUDGE_MODEL", "test/beta")
    monkeypatch.setenv("NEURAL_BRAIN_JUDGE_SAMPLE_RATE", "1")
    brain.fake.set("test/beta", content="I think it was fine")
    await brain.complete(CompletionRequest(messages=MSG, model="test/alpha"))
    await asyncio.gather(*brain._judge_tasks)
    assert perf(brain, "test/alpha").ema_quality == 0.5


def test_ollama_url_setting_applies_to_catalog_models(monkeypatch):
    from core.brain import NeuralBrain
    catalog = ModelConfig(id="ollama/x", provider=ProviderType.OLLAMA, name="x",
                          endpoint="http://localhost:11434")
    custom = ModelConfig(id="ollama/y", provider=ProviderType.OLLAMA, name="y",
                         endpoint="http://gpu-box:11434")
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    assert NeuralBrain._ollama_endpoint(catalog) == "http://ollama:11434"
    assert NeuralBrain._ollama_endpoint(custom) == "http://gpu-box:11434"
