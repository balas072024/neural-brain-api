"""
Keep the model list honest.

The built-in catalog (core/catalog.py) is a snapshot and goes stale. Two ways
to correct it without editing code:

1. ``sync_provider`` asks a configured provider which models it serves now,
   registers the ones the catalog does not know, and reports catalog entries
   the provider no longer lists (optionally disabling them).

2. ``load_models_file`` applies a local JSON file (NEURAL_BRAIN_MODELS_FILE,
   default ./models.json) - add models, correct prices, disable entries.

Discovered models have no price unless the provider publishes one (OpenRouter
does). They are marked ``price_known=False`` so cost-based routing does not
mistake "unknown" for "free".
"""
import json
import logging
import os
from typing import Dict, List, Optional

from core.types import ModelCapability, ModelConfig, ProviderConfig, ProviderType

logger = logging.getLogger("neural-brain.discovery")

# Listed by /models endpoints but not chat models.
_NOT_CHAT = ("embed", "whisper", "tts", "dall-e", "image", "moderation", "audio", "realtime",
             "transcri", "rerank", "guard", "speech", "veo", "imagen", "sora", "aqa")

_OPENAI_STYLE = (ProviderType.OPENAI, ProviderType.GROQ, ProviderType.OPENROUTER,
                 ProviderType.TOGETHER, ProviderType.MISTRAL, ProviderType.XAI,
                 ProviderType.DEEPSEEK, ProviderType.MINIMAX, ProviderType.LM_STUDIO,
                 ProviderType.VLLM, ProviderType.CUSTOM)


def _is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(word in low for word in _NOT_CHAT)


def _per_1k(per_token) -> Optional[float]:
    try:
        value = float(per_token)
    except (TypeError, ValueError):
        return None
    return value * 1000 if value >= 0 else None


def parse_listing(ptype: ProviderType, data: Dict) -> List[Dict]:
    """Provider /models response -> [{upstream_id, name, context_window, max_output,
    cost_in, cost_out}] for chat models only."""
    out = []
    if ptype == ProviderType.GOOGLE:
        for m in data.get("models", []):
            if "generateContent" not in (m.get("supportedGenerationMethods") or []):
                continue
            mid = (m.get("name") or "").split("/", 1)[-1]
            if mid and _is_chat_model(mid):
                out.append({"upstream_id": mid, "name": m.get("displayName") or mid,
                            "context_window": m.get("inputTokenLimit"),
                            "max_output": m.get("outputTokenLimit")})
        return out
    for m in data.get("data", []) if isinstance(data, dict) else data:
        mid = m.get("id") if isinstance(m, dict) else None
        if not mid or not _is_chat_model(mid):
            continue
        pricing = m.get("pricing") or {}
        out.append({
            "upstream_id": mid,
            "name": m.get("display_name") or m.get("name") or mid,
            "context_window": m.get("context_length") or m.get("context_window"),
            "max_output": (m.get("top_provider") or {}).get("max_completion_tokens"),
            "cost_in": _per_1k(pricing.get("prompt")),
            "cost_out": _per_1k(pricing.get("completion")),
        })
    return out


def _listing_request(ptype: ProviderType, provider: ProviderConfig):
    base = (provider.base_url or "").rstrip("/")
    key = provider.api_key
    if ptype == ProviderType.ANTHROPIC:
        return f"{base}/v1/models?limit=1000", {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if ptype == ProviderType.GOOGLE:
        return f"{base}/models?pageSize=1000", {"x-goog-api-key": key}
    if ptype in _OPENAI_STYLE:
        return f"{base}/models", ({"Authorization": f"Bearer {key}"} if key else {})
    raise ValueError(f"{ptype.value} has no model listing this gateway can read")


def _catalog_upstream(model: ModelConfig) -> str:
    if model.upstream_id:
        return model.upstream_id
    if model.provider in (ProviderType.ANTHROPIC, ProviderType.GOOGLE):
        return model.id
    return model.id.split("/")[-1] if "/" in model.id else model.id


async def sync_provider(brain, provider_name: str, disable_missing: bool = False) -> Dict:
    """Ask a provider what it serves and reconcile the catalog with the answer."""
    import aiohttp
    ptype = ProviderType(provider_name)
    provider = brain.providers.get(ptype)
    if not provider or not provider.base_url:
        raise ValueError(f"{provider_name} is not configured")
    url, headers = _listing_request(ptype, provider)
    session = await brain._get_session(ptype.value)
    resp = await session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=20))
    if resp.status != 200:
        raise RuntimeError(f"{provider_name} model listing failed: {resp.status} {(await resp.text())[:200]}")
    listed = parse_listing(ptype, await resp.json())
    served = {m["upstream_id"] for m in listed}

    known = {_catalog_upstream(m): m for m in brain.models.values() if m.provider == ptype}
    added, repriced = [], []
    for m in listed:
        existing = known.get(m["upstream_id"])
        has_price = m.get("cost_in") is not None and m.get("cost_out") is not None
        if existing is not None:
            if has_price and (existing.cost_per_1k_input, existing.cost_per_1k_output) != (m["cost_in"], m["cost_out"]):
                existing.cost_per_1k_input, existing.cost_per_1k_output = m["cost_in"], m["cost_out"]
                existing.price_known = True
                repriced.append(existing.id)
            continue
        bare = ptype in (ProviderType.ANTHROPIC, ProviderType.GOOGLE)
        model_id = m["upstream_id"] if bare else f"{ptype.value}/{m['upstream_id']}"
        if model_id in brain.models:
            continue
        brain.models[model_id] = ModelConfig(
            id=model_id, provider=ptype, name=m["name"], upstream_id=m["upstream_id"],
            context_window=m.get("context_window") or 128000,
            max_output=m.get("max_output") or 4096,
            cost_per_1k_input=m.get("cost_in") or 0.0,
            cost_per_1k_output=m.get("cost_out") or 0.0,
            price_known=has_price, is_local=provider.is_local,
            capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING],
        )
        added.append(model_id)

    not_listed = sorted(m.id for up, m in known.items() if up not in served)
    disabled = []
    if disable_missing:
        for mid in not_listed:
            if brain.models[mid].enabled:
                brain.models[mid].enabled = False
                disabled.append(mid)
    provider.models = [m for m in brain.models.values() if m.provider == ptype]
    logger.info(f"Synced {provider_name}: {len(listed)} served, {len(added)} added, "
                f"{len(not_listed)} catalog entries not listed")
    return {"provider": provider_name, "served": len(listed), "added": sorted(added),
            "repriced": sorted(repriced), "catalog_not_listed": not_listed,
            "disabled": disabled}


def load_models_file(models: Dict[str, ModelConfig], path: Optional[str] = None) -> Dict:
    """Apply a local override file. Unknown fields are ignored; bad entries are
    skipped with a warning rather than stopping the gateway from starting."""
    path = path or os.getenv("NEURAL_BRAIN_MODELS_FILE") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models.json")
    if not os.path.exists(path):
        return {"file": None, "added": [], "updated": [], "disabled": []}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    fields = set(ModelConfig.__dataclass_fields__)
    added, updated, disabled = [], [], []
    for entry in data.get("models", []):
        try:
            mid = entry["id"]
            values = {k: v for k, v in entry.items() if k in fields and k != "id"}
            if "provider" in values:
                values["provider"] = ProviderType(values["provider"])
            if "capabilities" in values:
                values["capabilities"] = [ModelCapability(c) for c in values["capabilities"]]
            if mid in models:
                for k, v in values.items():
                    setattr(models[mid], k, v)
                updated.append(mid)
            else:
                values.setdefault("name", mid)
                models[mid] = ModelConfig(id=mid, **values)
                added.append(mid)
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"models file: skipped entry {entry!r}: {e}")
    for mid in data.get("disable", []):
        if mid in models:
            models[mid].enabled = False
            disabled.append(mid)
    logger.info(f"Models file {path}: {len(added)} added, {len(updated)} updated, {len(disabled)} disabled")
    return {"file": path, "added": added, "updated": updated, "disabled": disabled}
