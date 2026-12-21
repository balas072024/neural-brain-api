"""Exact-match response cache."""
import os
import copy
import json
import time
import hashlib
from collections import OrderedDict
from typing import Dict, Optional

from core.types import CompletionRequest, CompletionResponse


# ═══════════════════════════════════════════════════════
# Prompt Cache
# ═══════════════════════════════════════════════════════

def _env_flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class PromptCache:
    """Exact-match response cache.

    The key covers every field that can change the answer or which model
    produces it. Sampled requests (temperature > 0) are not cached unless
    NEURAL_BRAIN_CACHE_SAMPLED=true: replaying one sample for two hours makes
    a non-deterministic request silently deterministic.

    Env: NEURAL_BRAIN_CACHE_TTL (seconds, default 7200),
         NEURAL_BRAIN_CACHE_MAX (entries, default 2000),
         NEURAL_BRAIN_CACHE_SAMPLED (default false).
    """

    def __init__(self, max_size: Optional[int] = None, ttl_seconds: Optional[int] = None,
                 cache_sampled: Optional[bool] = None):
        self.cache: "OrderedDict[str, tuple]" = OrderedDict()
        self.max_size = max_size if max_size is not None else int(os.getenv("NEURAL_BRAIN_CACHE_MAX", "2000"))
        self.ttl = ttl_seconds if ttl_seconds is not None else int(os.getenv("NEURAL_BRAIN_CACHE_TTL", "7200"))
        self.cache_sampled = (cache_sampled if cache_sampled is not None
                              else _env_flag("NEURAL_BRAIN_CACHE_SAMPLED"))
        self.hits = 0
        self.misses = 0
        self.bypassed = 0

    def _cacheable(self, req: CompletionRequest) -> bool:
        if req.stream or self.max_size <= 0 or self.ttl <= 0:
            return False
        return req.temperature == 0 or self.cache_sampled

    def _hash(self, req: CompletionRequest) -> str:
        strategy = req.routing_strategy
        key = json.dumps({
            "messages": req.messages, "model": req.model, "provider": req.provider,
            "system": req.system, "temperature": req.temperature,
            "max_tokens": req.max_tokens, "top_p": req.top_p, "stop": req.stop,
            "tools": req.tools, "tool_choice": req.tool_choice,
            "response_format": req.response_format, "think": req.think, "product": req.product,
            "routing_strategy": getattr(strategy, "value", strategy),
            "required_capabilities": sorted(getattr(c, "value", str(c))
                                            for c in req.required_capabilities),
            "max_cost_per_request": req.max_cost_per_request,
        }, sort_keys=True, default=str)
        return hashlib.sha256(key.encode()).hexdigest()

    def get(self, req: CompletionRequest) -> Optional[CompletionResponse]:
        if not self._cacheable(req):
            self.bypassed += 1
            return None
        h = self._hash(req)
        entry = self.cache.get(h)
        if entry is not None:
            resp, ts = entry
            if time.time() - ts < self.ttl:
                self.hits += 1
                self.cache.move_to_end(h)
                resp_copy = copy.deepcopy(resp)
                resp_copy.cached = True
                resp_copy.cost = 0.0        # a cache hit costs nothing; do not bill it twice
                resp_copy.latency_ms = 0.0
                return resp_copy
            del self.cache[h]
        self.misses += 1
        return None

    def set(self, req: CompletionRequest, resp: CompletionResponse):
        if not self._cacheable(req):
            return
        if not (resp.content or "").strip() and not resp.tool_calls:
            return  # never replay an empty answer
        h = self._hash(req)
        self.cache[h] = (copy.deepcopy(resp), time.time())
        self.cache.move_to_end(h)
        while len(self.cache) > self.max_size:
            self.cache.popitem(last=False)

    def clear(self):
        self.cache.clear()
        self.hits = self.misses = self.bypassed = 0

    def stats(self) -> Dict:
        total = self.hits + self.misses
        return {"size": len(self.cache), "hits": self.hits, "misses": self.misses,
                "bypassed": self.bypassed, "ttl_seconds": self.ttl,
                "caches_sampled_requests": self.cache_sampled,
                "hit_rate": f"{self.hits/total*100:.1f}%" if total > 0 else "0%"}
