"""Cache correctness: never return an answer that belongs to a different request."""
import pytest

from core.brain import (
    CompletionRequest, CompletionResponse, ModelCapability, PromptCache, RoutingStrategy,
)

MSG = [{"role": "user", "content": "hello"}]


def req(**kw):
    kw.setdefault("temperature", 0)
    return CompletionRequest(messages=MSG, **kw)


def resp(content="hi"):
    return CompletionResponse(id="1", content=content, model="m", provider="p",
                              usage={"total_tokens": 5}, cost=0.02, latency_ms=900)


def test_identical_request_hits():
    c = PromptCache()
    c.set(req(), resp())
    hit = c.get(req())
    assert hit.content == "hi" and hit.cached is True


def test_hit_is_free_and_does_not_mutate_the_stored_entry():
    c = PromptCache()
    c.set(req(), resp())
    first = c.get(req())
    assert first.cost == 0.0
    first.content = "tampered"
    assert c.get(req()).content == "hi"


@pytest.mark.parametrize("other", [
    {"tools": [{"name": "get_weather", "parameters": {}}]},
    {"tool_choice": "none"},
    {"product": "valluvan"},
    {"provider": "openai"},
    {"model": "gpt-x"},
    {"system": "be terse"},
    {"routing_strategy": RoutingStrategy.CHEAPEST},
    {"required_capabilities": [ModelCapability.CODE]},
    {"response_format": {"type": "json_object"}},
    {"stop": ["\n"]},
    {"top_p": 0.5},
    {"max_tokens": 16},
    {"max_cost_per_request": 0.001},
])
def test_anything_that_can_change_the_answer_changes_the_key(other):
    c = PromptCache()
    c.set(req(), resp())
    assert c.get(req(**other)) is None


def test_sampled_requests_are_not_cached_by_default():
    c = PromptCache()
    sampled = req(temperature=0.7)
    c.set(sampled, resp())
    assert c.get(sampled) is None
    assert c.stats()["bypassed"] == 1 and c.stats()["size"] == 0


def test_sampled_requests_can_be_opted_in():
    c = PromptCache(cache_sampled=True)
    sampled = req(temperature=0.7)
    c.set(sampled, resp())
    assert c.get(sampled).cached is True
    assert c.get(req(temperature=0.2)) is None


def test_streaming_and_empty_answers_are_not_cached():
    c = PromptCache()
    c.set(req(stream=True), resp())
    c.set(req(), resp(content="   "))
    assert c.stats()["size"] == 0


def test_entries_expire():
    c = PromptCache(ttl_seconds=60)
    c.set(req(), resp())
    key = next(iter(c.cache))
    stored, ts = c.cache[key]
    c.cache[key] = (stored, ts - 61)
    assert c.get(req()) is None and c.stats()["size"] == 0


def test_least_recently_used_entry_is_evicted():
    c = PromptCache(max_size=2)
    a, b, d = req(system="a"), req(system="b"), req(system="d")
    c.set(a, resp("A")); c.set(b, resp("B"))
    assert c.get(a).content == "A"      # a is now the most recent
    c.set(d, resp("D"))
    assert c.get(b) is None and c.get(a).content == "A" and c.get(d).content == "D"


def test_clear_resets_counters():
    c = PromptCache()
    c.set(req(), resp()); c.get(req()); c.clear()
    assert c.stats()["size"] == 0 and c.stats()["hits"] == 0
