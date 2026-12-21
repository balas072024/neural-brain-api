"""Model selection: strategy-based ordering, with learned rankings when available."""
from typing import Dict, List

from core.catalog import LOCAL_QUALITY_RANKING, QUALITY_RANKING
from core.types import CompletionRequest, ModelConfig, ProviderType, RoutingStrategy


# ═══════════════════════════════════════════════════════
# Smart Router
# ═══════════════════════════════════════════════════════

class SmartRouter:
    def __init__(self, models: Dict[str, ModelConfig], learning_engine=None):
        self.models = models
        self.learning = learning_engine  # Self-learning engine for adaptive routing

    def select_model(self, req: CompletionRequest, query_type: str = "") -> List[ModelConfig]:
        candidates = [m for m in self.models.values() if m.enabled]
        if req.required_capabilities:
            candidates = [m for m in candidates if
                         all(cap in m.capabilities for cap in req.required_capabilities)]
        if req.max_cost_per_request > 0:
            # content can be None (tool calls) or a list of parts, not just text
            estimated_tokens = req.max_tokens + sum(
                len(m["content"]) if isinstance(m.get("content"), str) else 0
                for m in req.messages) * 1.3
            # an unknown price cannot be shown to fit a budget
            candidates = [m for m in candidates if m.price_known and
                         (m.cost_per_1k_input * estimated_tokens / 1000 +
                          m.cost_per_1k_output * req.max_tokens / 1000) <= req.max_cost_per_request]
        if req.provider:
            try:
                ptype = ProviderType(req.provider)
                candidates = [m for m in candidates if m.provider == ptype]
            except ValueError:
                pass
        if not candidates:
            candidates = [m for m in self.models.values() if m.enabled]

        strategy = req.routing_strategy
        if strategy == RoutingStrategy.CHEAPEST:
            # unknown price is not the same as free: those go last
            candidates.sort(key=lambda m: (not m.price_known,
                                           m.cost_per_1k_input + m.cost_per_1k_output))
        elif strategy == RoutingStrategy.FASTEST:
            candidates.sort(key=lambda m: (m.avg_latency_ms if m.avg_latency_ms > 0 else 999999))
        elif strategy == RoutingStrategy.BEST_QUALITY:
            def quality_rank(m):
                try:
                    return QUALITY_RANKING.index(m.id)
                except ValueError:
                    return 100
            candidates.sort(key=quality_rank)
        elif strategy == RoutingStrategy.ROUND_ROBIN:
            candidates.sort(key=lambda m: m.total_requests)
        elif strategy == RoutingStrategy.CAPABILITY:
            def cap_score(m):
                return sum(1 for cap in req.required_capabilities if cap in m.capabilities)
            candidates.sort(key=cap_score, reverse=True)
        elif strategy == RoutingStrategy.LOCAL_FIRST:
            # Adaptive routing: use learned performance data if available
            if self.learning and query_type:
                available_ids = [m.id for m in candidates if m.is_local]
                learned_ranking = self.learning.get_ranked_models(query_type, available_ids)
                if learned_ranking and len(learned_ranking) >= 3:
                    # Use learned ranking for models with enough data
                    learned_ids = [model_id for model_id, _ in learned_ranking]
                    def adaptive_rank(m):
                        if not m.is_local:
                            return 1000
                        if m.id in learned_ids:
                            return learned_ids.index(m.id)
                        # Fall back to static ranking for unlearned models
                        try:
                            return len(learned_ids) + LOCAL_QUALITY_RANKING.index(m.id)
                        except ValueError:
                            return 500
                    candidates.sort(key=adaptive_rank)
                    return candidates

            def local_quality_rank(m):
                if not m.is_local:
                    return 1000  # Cloud models go last
                try:
                    return LOCAL_QUALITY_RANKING.index(m.id)
                except ValueError:
                    return 500  # Unknown local models before cloud
            candidates.sort(key=local_quality_rank)
        else:  # FALLBACK — also local-first by default
            def fallback_rank(m):
                if not m.is_local:
                    return 1000
                try:
                    return LOCAL_QUALITY_RANKING.index(m.id)
                except ValueError:
                    return 500
            candidates.sort(key=fallback_rank)
        return candidates
