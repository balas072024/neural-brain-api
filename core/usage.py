"""Per-product, per-model and per-provider usage accounting."""
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

from core.types import CompletionRequest, CompletionResponse


class UsageTracker:
    def __init__(self):
        self.records: List[Dict] = []
        self.by_product: Dict[str, Dict] = defaultdict(lambda: {
            "requests": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0,
            "errors": 0, "avg_latency_ms": 0.0, "total_latency_ms": 0.0,
        })
        self.by_model: Dict[str, Dict] = defaultdict(lambda: {
            "requests": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0,
            "errors": 0, "avg_latency_ms": 0.0, "total_latency_ms": 0.0,
        })
        self.by_provider: Dict[str, Dict] = defaultdict(lambda: {
            "requests": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0, "errors": 0,
        })

    def record(self, req: CompletionRequest, resp: CompletionResponse):
        product = req.product or "unknown"
        model = resp.model
        provider = resp.provider
        for tracker, key in [(self.by_product, product), (self.by_model, model), (self.by_provider, provider)]:
            t = tracker[key]
            t["requests"] += 1
            t["tokens_in"] += resp.usage.get("prompt_tokens", 0)
            t["tokens_out"] += resp.usage.get("completion_tokens", 0)
            t["cost"] += resp.cost
            t["total_latency_ms"] = t.get("total_latency_ms", 0) + resp.latency_ms
            t["avg_latency_ms"] = t["total_latency_ms"] / t["requests"]
        self.records.append({
            "product": product, "model": model, "provider": provider,
            "tokens": resp.usage.get("total_tokens", 0),
            "cost": resp.cost, "latency_ms": resp.latency_ms,
            "cached": resp.cached, "timestamp": datetime.utcnow().isoformat(),
        })
        if len(self.records) > 10000:
            self.records = self.records[-5000:]

    def record_error(self, req: CompletionRequest, provider: str, model: str, error: str):
        product = req.product or "unknown"
        self.by_product[product]["errors"] += 1
        self.by_model[model]["errors"] += 1
        self.by_provider[provider]["errors"] += 1

    def get_summary(self) -> Dict:
        total_cost = sum(r["cost"] for r in self.records)
        total_tokens = sum(r["tokens"] for r in self.records)
        return {
            "total_requests": len(self.records),
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 4),
            "by_product": dict(self.by_product),
            "by_model": dict(self.by_model),
            "by_provider": dict(self.by_provider),
        }

    def get_product_usage(self, product: str) -> Dict:
        return dict(self.by_product.get(product, {}))
