"""
KaasAI Neural Brain v4.0 — Self-Learning Local-First LLM Gateway
Central LLM endpoint for all Kaashmikhaa products + OpenClaw fallback.
100+ models, 15 providers, 6 categories.

v4.0 FEATURES:
- Self-learning: adapts routing based on real performance data
- Quantization: auto-detects and prefers compressed models for speed
- Distillation: larger models teach smaller ones
- Sub-2-second responses: aggressive caching, warmup, connection pooling
"""
import os
import json
import time
import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from contextlib import asynccontextmanager

# ── Load .env FIRST (before any imports that use env vars) ──
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.exists(env_path):
    with open(env_path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip()
                if key and value:
                    os.environ.setdefault(key, value)

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.brain import (
    NeuralBrain, CompletionRequest, CompletionResponse, EmbeddingRequest,
    ProviderType, ModelCapability, RoutingStrategy, StreamResult, brain
)
from core.ensemble import EnsembleEngine, STREAMABLE_MODES
from api import security
from core.audio import AudioError, MAX_AUDIO_BYTES

logger = logging.getLogger("neural-brain.api")

# ── Initialize Ensemble Engine ──
ensemble = EnsembleEngine(brain)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Discover what's already installed
    try:
        models = await brain.discover_ollama_models()
        if models:
            logger.info(f"Discovered {len(models)} Ollama models")
    except Exception:
        pass

    # Scan model sizes/quantization for optimization recommendations
    if brain.quantization:
        try:
            await brain.quantization.scan_models()
        except Exception:
            pass

    # Auto-pull essential models if not installed (runs in background)
    if os.getenv("AUTO_PULL_MODELS", "true").lower() == "true":
        async def _background_pull():
            pulled = await brain.auto_pull_models()
            if pulled:
                logger.info(f"Auto-pulled {len(pulled)} models: {pulled}")
                await brain.discover_ollama_models()  # Refresh after pull
                # Warm up freshly pulled models for <2s responses
                warmed = await brain.warmup_models()
                if warmed:
                    logger.info(f"Warmed up: {warmed}")
                # Re-scan quantization after pulling
                if brain.quantization:
                    await brain.quantization.scan_models()
        asyncio.create_task(_background_pull())

    # Optional: reconcile the built-in catalog with what providers serve today.
    if os.getenv("NEURAL_BRAIN_SYNC_MODELS", "false").strip().lower() in ("1", "true", "yes", "on"):
        async def _sync_catalog():
            for ptype, cfg in list(brain.providers.items()):
                if cfg.is_local or not cfg.api_key:
                    continue
                try:
                    report = await brain.sync_provider_models(ptype.value)
                    logger.info(f"Catalog sync {ptype.value}: +{len(report['added'])} new, "
                                f"{len(report['catalog_not_listed'])} not listed")
                except Exception as e:
                    logger.warning(f"Catalog sync {ptype.value} failed: {e}")
        asyncio.create_task(_sync_catalog())

    # Background task: periodic learning data save
    async def _periodic_save():
        while True:
            await asyncio.sleep(300)  # Save every 5 minutes
            if brain.learning:
                try:
                    brain.learning.save()
                except Exception:
                    pass
    asyncio.create_task(_periodic_save())

    status = brain.get_status()
    logger.info(f"Neural Brain v4.0 started — {status['total_models']} models, {status['total_providers']} providers")
    logger.info(f"Categories: {status['categories']}")
    v4 = status.get("v4_engines", {})
    logger.info(f"v4.0 engines: learning={v4.get('self_learning')}, quant={v4.get('quantization')}, distill={v4.get('distillation')}")
    logger.info(f"Performance target: <2s quality responses")
    logger.info(f"Access control: {security.auth_mode()}")
    yield
    # Cleanup: save learning data and close connections
    await brain.close()


app = FastAPI(
    title="KaasAI Neural Brain",
    description="Self-Learning Local-First LLM Gateway v4.0 — 100+ models, 15 providers. "
                "Zero API keys needed. Self-learning adaptive routing, model quantization/compression, "
                "knowledge distillation. Sub-2-second quality responses on any hardware.",
    version="4.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def require_api_key(request: Request, call_next):
    """Default-deny access control. Rules live in api/security.py."""
    role = security.required_role(request.method, request.url.path)
    if role is not None:
        try:
            security.authorize(request, role)
        except security.AuthError as e:
            return JSONResponse(
                {"error": {"message": e.detail, "type": "authentication_error"}},
                status_code=e.status_code, headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


# Added after the auth middleware so it wraps it: 401s still carry CORS headers.
app.add_middleware(CORSMiddleware, **security.cors_settings())


# ═══ Request/Response Models ═══

class ChatRequest(BaseModel):
    messages: List[Dict]
    model: str = ""
    provider: str = ""
    system: str = ""
    temperature: float = 0.7
    max_tokens: int = 4096
    stream: bool = False
    tools: List[Dict] = []
    tool_choice: Any = "auto"
    response_format: Optional[Dict] = None
    stop: Union[str, List[str], None] = None
    top_p: float = 1.0
    think: Optional[bool] = None           # false = answer directly, skip the model's "thinking"
    reasoning_effort: Optional[str] = None  # OpenAI's name; "none" or "minimal" means think=false
    product: str = ""
    routing_strategy: str = "local_first"
    required_capabilities: List[str] = []
    max_cost_per_request: float = 0.0
    tags: Dict[str, str] = {}

class EnsembleRequest(BaseModel):
    messages: List[Dict]
    system: str = ""
    temperature: float = 0.7
    max_tokens: int = 8192
    mode: str = "smart"
    verify: bool = False

class EmbedRequest(BaseModel):
    texts: List[str]
    model: str = ""
    provider: str = ""
    dimensions: int = 0
    product: str = ""

class ProviderSetup(BaseModel):
    provider: str
    api_key: str = ""
    base_url: str = ""
    enabled: bool = True

class ModelAdd(BaseModel):
    model_id: str
    provider: str
    name: str
    endpoint: str = ""
    context_window: int = 128000
    max_output: int = 4096
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    capabilities: List[str] = []
    is_local: bool = False
    category: str = "general"

class ProductRegister(BaseModel):
    product_name: str
    default_model: str = ""
    routing_strategy: str = "local_first"
    required_capabilities: List[str] = []
    max_tokens: int = 4096
    temperature: float = 0.7
    description: str = ""

class ModelToggle(BaseModel):
    enabled: bool


# ═══ Health & Status ═══

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "kaasai-neural-brain",
        "version": "4.0.0",
        "providers": sum(1 for p in brain.providers.values() if p.enabled),
        "models": len(brain.models),
        "ensemble": True,
        "self_learning": brain.learning is not None,
        "quantization": brain.quantization is not None,
        "distillation": brain.distillation is not None,
        "performance_target": "<2s",
        "timestamp": datetime.utcnow().isoformat(),
    }

@app.get("/api/status")
async def status():
    base = brain.get_status()
    base["ensemble"] = ensemble.get_stats()
    base["auth"] = security.auth_mode()
    return base

@app.get("/api/usage")
async def usage():
    return brain.usage.get_summary()

@app.get("/api/usage/{product}")
async def product_usage(product: str):
    return brain.usage.get_product_usage(product)


# ═══════════════════════════════════════════════════════════════
#  Core: Chat Completion (OpenAI-compatible) + Ensemble Support
# ═══════════════════════════════════════════════════════════════

LOG_PROMPTS = os.getenv("NEURAL_BRAIN_LOG_PROMPTS", "false").strip().lower() in ("1", "true", "yes", "on")

ENSEMBLE_MODEL_IDS = {
    "ensemble", "ensemble/smart", "ensemble/consensus", "ensemble/chain",
    "ensemble/fastest", "ensemble/strongest",
    "neural-brain-auto", "neural-brain-ensemble",
}

@app.post("/api/v1/chat/completions")
async def chat_completions(request: Request, body: ChatRequest):
    # Metadata only. Prompt text is private: it is logged only when
    # NEURAL_BRAIN_LOG_PROMPTS=true, and then at DEBUG level.
    logger.info(f"[INCOMING] model={body.model!r} msgs={len(body.messages)} stream={body.stream} temp={body.temperature} max_tokens={body.max_tokens} routing={body.routing_strategy}")
    if LOG_PROMPTS:
        logger.debug(f"[INCOMING MSGS] {str(body.messages)[:300]}")
    model_lower = (body.model or "").lower().strip()

    is_ensemble = model_lower in ENSEMBLE_MODEL_IDS or model_lower.startswith("ensemble")
    uses_tools = bool(body.tools) or any(
        m.get("role") == "tool" or m.get("tool_calls") for m in body.messages)
    preferred: List[str] = []
    if is_ensemble and uses_tools:
        # A tool conversation has to stay with one model and keep its tool
        # messages intact, so the ensemble only picks the specialist here.
        qtype, _conf, ranked = ensemble.plan_stream(body.messages, body.system, "smart")
        body.model, preferred = ranked[0], ranked[1:]
        is_ensemble = False
    else:
        qtype = ""

    if is_ensemble:
        if "/" in model_lower:
            mode = model_lower.split("/", 1)[1]
        elif model_lower in ("neural-brain-auto", "neural-brain-ensemble"):
            mode = "smart"
        else:
            mode = "smart"

        # Streaming (OpenClaw sends stream=true by default). Single-model modes
        # stream token by token; consensus and chain must finish before replying.
        if body.stream:
            if mode in STREAMABLE_MODES:
                result = StreamResult()
                chunks = ensemble.stream(
                    messages=body.messages, system=body.system,
                    temperature=body.temperature, max_tokens=body.max_tokens,
                    mode=mode, result=result,
                )
                return _sse(_stream_events(chunks, result, provider="ensemble"))
            return _sse(_buffered_ensemble_events(body, mode))

        try:
            result = await ensemble.complete(
                messages=body.messages, system=body.system,
                temperature=body.temperature, max_tokens=body.max_tokens,
                mode=mode,
            )
            logger.info(f"[ENSEMBLE RESULT] model={result.model_used} type={result.query_type} len={len(result.content)} latency={result.latency_ms:.0f}ms")
            return {
                "id": f"ensemble-{id(result)}", "object": "chat.completion",
                "model": result.model_used,
                "provider": "ensemble",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": result.content},
                    "finish_reason": "stop",
                }],
                "usage": result.usage,
                "cost_usd": result.cost,
                "latency_ms": round(result.latency_ms, 1),
                "cached": False,
                "ensemble_info": {
                    "query_type": result.query_type,
                    "confidence": round(result.confidence, 3),
                    "models_consulted": result.models_consulted,
                    "verified": result.verified,
                },
            }
        except Exception as e:
            raise HTTPException(500, f"Ensemble failed: {str(e)}")

    req = CompletionRequest(
        messages=body.messages, model=body.model, provider=body.provider,
        system=body.system, temperature=body.temperature, max_tokens=body.max_tokens,
        stream=body.stream, tools=body.tools, product=body.product, tags=body.tags,
        tool_choice=body.tool_choice, response_format=body.response_format,
        top_p=body.top_p,
        stop=[body.stop] if isinstance(body.stop, str) else (body.stop or []),
        think=body.think if body.think is not None else (
            False if (body.reasoning_effort or "").lower() in ("none", "minimal") else None),
    )
    if qtype:
        req._query_type = qtype
    try:
        req.routing_strategy = RoutingStrategy(body.routing_strategy)
    except ValueError:
        req.routing_strategy = RoutingStrategy.LOCAL_FIRST
    for cap_str in body.required_capabilities:
        try:
            req.required_capabilities.append(ModelCapability(cap_str))
        except ValueError:
            pass
    req.max_cost_per_request = body.max_cost_per_request

    if body.stream:
        result = StreamResult()
        return _sse(_stream_events(
            brain.complete_stream(req, result=result, preferred=preferred), result))
    try:
        resp = await brain.complete(req, preferred=preferred)
        message: Dict[str, Any] = {"role": "assistant", "content": resp.content}
        if resp.tool_calls:
            message["tool_calls"] = resp.tool_calls
            message["content"] = resp.content or None
        if resp.reasoning:
            message["reasoning_content"] = resp.reasoning
        return {
            "id": resp.id, "object": "chat.completion", "model": resp.model,
            "provider": resp.provider,
            "choices": [{"index": 0, "message": message,
                        "finish_reason": resp.finish_reason}],
            "usage": resp.usage, "cost_usd": resp.cost,
            "latency_ms": round(resp.latency_ms, 1), "cached": resp.cached,
            # Send this back to /api/v1/learning/feedback to rate the answer.
            "request_id": resp.request_id,
        }
    except Exception as e:
        raise HTTPException(500, f"Completion failed: {str(e)}")


def _sse(events):
    return StreamingResponse(
        events, media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _event(payload: Dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _error_events(e: Exception):
    yield _event({"error": {"message": str(e), "type": "upstream_error"}})
    yield "data: [DONE]\n\n"


async def _stream_events(chunks, result: StreamResult, provider: str = ""):
    """OpenAI-style chat.completion.chunk events: content deltas, a final chunk
    with finish_reason, then one usage chunk (tokens, cost, request_id)."""
    created = int(time.time())

    def chunk_event(delta: Dict, finish_reason=None) -> str:
        return _event({
            "id": f"chatcmpl-{result.request_id}", "object": "chat.completion.chunk",
            "created": created, "model": result.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        })

    try:
        first = True
        async for item in chunks:
            # str = text; dict = {"tool_calls": [...]} already in OpenAI delta shape
            delta = dict(item) if isinstance(item, dict) else {"content": item}
            if first:
                delta["role"] = "assistant"
                first = False
            yield chunk_event(delta)
        yield chunk_event({}, finish_reason=result.finish_reason or "stop")
        yield _event({
            "id": f"chatcmpl-{result.request_id}", "object": "chat.completion.chunk",
            "created": created, "model": result.model, "choices": [],
            "usage": result.usage, "provider": provider or result.provider,
            "cost_usd": result.cost, "latency_ms": round(result.latency_ms, 1),
            "ttft_ms": round(result.ttft_ms, 1),
            # Send this back to /api/v1/learning/feedback to rate the answer.
            "request_id": result.request_id,
        })
        yield "data: [DONE]\n\n"
    except Exception as e:
        logger.error(f"[STREAM ERROR] {e}")
        for ev in _error_events(e):
            yield ev


async def _buffered_ensemble_events(body, mode: str):
    """consensus / chain: several models must finish before there is an answer,
    so the reply arrives as one chunk - with real usage attached."""
    try:
        r = await ensemble.complete(
            messages=body.messages, system=body.system,
            temperature=body.temperature, max_tokens=body.max_tokens, mode=mode,
        )
    except Exception as e:
        logger.error(f"[ENSEMBLE STREAM ERROR] {e}")
        for ev in _error_events(e):
            yield ev
        return
    logger.info(f"[ENSEMBLE STREAM] model={r.model_used} type={r.query_type} len={len(r.content)} latency={r.latency_ms:.0f}ms")
    base = {"id": f"ensemble-{id(r)}", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": r.model_used}
    yield _event({**base, "choices": [{"index": 0, "finish_reason": None,
                                       "delta": {"role": "assistant", "content": r.content}}]})
    yield _event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    yield _event({**base, "choices": [], "usage": r.usage, "provider": "ensemble",
                  "cost_usd": r.cost, "latency_ms": round(r.latency_ms, 1)})
    yield "data: [DONE]\n\n"


# ═══ Ensemble-Specific Endpoints ═══

@app.post("/api/v1/ensemble")
async def ensemble_complete(body: EnsembleRequest):
    try:
        result = await ensemble.complete(
            messages=body.messages, system=body.system,
            temperature=body.temperature, max_tokens=body.max_tokens,
            mode=body.mode, verify=body.verify,
        )
        return {
            "content": result.content,
            "model_used": result.model_used,
            "query_type": result.query_type,
            "confidence": round(result.confidence, 3),
            "latency_ms": round(result.latency_ms, 1),
            "models_consulted": result.models_consulted,
            "verified": result.verified,
            "verification_model": result.verification_model,
        }
    except Exception as e:
        raise HTTPException(500, f"Ensemble failed: {str(e)}")

@app.get("/api/v1/ensemble/classify")
async def classify_query(text: str):
    result = ensemble.classify_query([{"role": "user", "content": text}])
    return {
        "query_type": result.query_type,
        "confidence": round(result.confidence, 3),
        "scores": {k: round(v, 2) for k, v in result.scores.items()},
        "specialist": result.specialist,
        "fallbacks": result.fallbacks,
    }

@app.get("/api/v1/ensemble/stats")
async def ensemble_stats():
    return ensemble.get_stats()


# ═══ Embeddings ═══

@app.post("/api/v1/embeddings")
async def embeddings(body: EmbedRequest):
    req = EmbeddingRequest(texts=body.texts, model=body.model,
                          provider=body.provider, dimensions=body.dimensions, product=body.product)
    try:
        resp = await brain.embed(req)
        return {"object": "list",
                "data": [{"object": "embedding", "embedding": emb, "index": i}
                         for i, emb in enumerate(resp.embeddings)],
                "model": resp.model, "usage": resp.usage}
    except Exception as e:
        raise HTTPException(500, str(e))


# ═══ Model Management ═══

@app.get("/api/models")
async def list_models(provider: str = None, capability: str = None,
                      local_only: bool = False, category: str = None,
                      available_only: bool = False):
    """Each entry says whether it is `available`: its provider is configured
    and, for Ollama, the model is installed. available_only=true keeps those."""
    await brain._refresh_ollama_if_stale()
    models = brain.list_models(provider=provider, capability=capability,
                               local_only=local_only, category=category)
    return [m for m in models if m["available"]] if available_only else models

@app.get("/api/models/categories")
async def model_categories():
    categories = {}
    for m in brain.models.values():
        cat = m.category or "general"
        if cat not in categories:
            categories[cat] = []
        categories[cat].append({
            "id": m.id, "name": m.name, "provider": m.provider.value,
            "is_local": m.is_local, "cost": m.cost_per_1k_input + m.cost_per_1k_output,
            "capabilities": [c.value for c in m.capabilities],
        })
    return categories

@app.get("/api/models/{model_id:path}")
async def get_model(model_id: str):
    model = brain.models.get(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    return {
        "id": model.id, "name": model.name, "provider": model.provider.value,
        "enabled": model.enabled, "is_local": model.is_local, "category": model.category,
        "context_window": model.context_window, "max_output": model.max_output,
        "cost_input": model.cost_per_1k_input, "cost_output": model.cost_per_1k_output,
        "capabilities": [c.value for c in model.capabilities],
        "stats": {"total_requests": model.total_requests,
                  "avg_latency_ms": round(model.avg_latency_ms, 1),
                  "success_rate": model.success_rate, "total_cost": round(model.total_cost, 4)},
    }

@app.patch("/api/models/{model_id:path}")
async def toggle_model(model_id: str, body: ModelToggle):
    model = brain.models.get(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    model.enabled = body.enabled
    return {"model": model_id, "enabled": model.enabled}

@app.post("/api/models")
async def add_model(body: ModelAdd):
    caps = []
    for c in body.capabilities:
        try: caps.append(ModelCapability(c))
        except ValueError: pass
    model = brain.add_custom_model(
        model_id=body.model_id, provider=body.provider, name=body.name,
        endpoint=body.endpoint, context_window=body.context_window,
        max_output=body.max_output, cost_per_1k_input=body.cost_per_1k_input,
        cost_per_1k_output=body.cost_per_1k_output, capabilities=caps,
        is_local=body.is_local, category=body.category,
    )
    return {"id": model.id, "name": model.name, "added": True}


# ═══ Provider Management ═══

@app.get("/api/providers")
async def list_providers():
    return {p.value: {"name": c.name, "enabled": c.enabled, "is_local": c.is_local,
                      "models": len(c.models), "base_url": c.base_url}
            for p, c in brain.providers.items()}

@app.post("/api/providers")
async def setup_provider(body: ProviderSetup):
    config = brain.configure_provider(body.provider, api_key=body.api_key, base_url=body.base_url)
    return {"provider": body.provider, "configured": True, "models": len(config.models)}

@app.post("/api/providers/{provider}/sync")
async def sync_provider(provider: str, disable_missing: bool = False):
    """Ask a provider which models it serves now: add new ones, report (or
    disable) catalog entries it no longer lists. Admin only."""
    try:
        return await brain.sync_provider_models(provider, disable_missing=disable_missing)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Sync failed: {e}")

@app.post("/api/providers/ollama/discover")
async def discover_ollama():
    models = await brain.discover_ollama_models()
    return {"discovered": len(models), "models": models}


# ═══ Product Registration ═══

@app.get("/api/products")
async def list_products():
    return brain.product_presets

@app.post("/api/products")
async def register_product(body: ProductRegister):
    preset = {"default_model": body.default_model, "description": body.description,
              "max_tokens": body.max_tokens, "temperature": body.temperature}
    try: preset["routing_strategy"] = RoutingStrategy(body.routing_strategy)
    except ValueError: preset["routing_strategy"] = RoutingStrategy.LOCAL_FIRST
    caps = []
    for c in body.required_capabilities:
        try: caps.append(ModelCapability(c))
        except ValueError: pass
    preset["required_capabilities"] = caps
    brain.register_product(body.product_name, preset)
    return {"product": body.product_name, "registered": True}


# ═══ Cache ═══

@app.get("/api/cache/stats")
async def cache_stats():
    return brain.cache.stats()

@app.post("/api/cache/clear")
async def clear_cache():
    brain.cache.clear()
    return {"cleared": True}


# ═══════════════════════════════════════════════════════════════
#  v4.0: Self-Learning Engine
# ═══════════════════════════════════════════════════════════════

@app.get("/api/v1/learning/insights")
async def learning_insights():
    """Get self-learning performance insights and adaptive rankings."""
    if not brain.learning:
        return {"error": "Self-learning engine not available"}
    return brain.learning.get_insights()

@app.get("/api/v1/learning/model/{model_id:path}")
async def learning_model_report(model_id: str):
    """Get detailed learning report for a specific model."""
    if not brain.learning:
        return {"error": "Self-learning engine not available"}
    return brain.learning.get_model_report(model_id)

@app.get("/api/v1/learning/rankings/{query_type}")
async def learning_rankings(query_type: str):
    """Get learned model rankings for a query type."""
    if not brain.learning:
        return {"error": "Self-learning engine not available"}
    available = [m.id for m in brain.models.values() if m.is_local and m.enabled]
    ranked = brain.learning.get_ranked_models(query_type, available)
    return {"query_type": query_type, "rankings": [{"model": m, "score": round(s, 3)} for m, s in ranked]}

class FeedbackRequest(BaseModel):
    model_id: str = ""          # optional when request_id is given
    query_type: str = "general"
    positive: bool
    request_id: str = ""
    details: str = ""

@app.post("/api/v1/learning/feedback")
async def submit_feedback(body: FeedbackRequest):
    """Submit user feedback to improve model routing."""
    if not brain.learning:
        return {"error": "Self-learning engine not available"}
    model_id, query_type = body.model_id, body.query_type
    known = brain.lookup_request(body.request_id) if body.request_id else None
    if known:
        # The gateway knows which model answered; trust that over the client's guess.
        model_id, query_type = known
    if not model_id:
        raise HTTPException(400, "Send a request_id from a recent completion, or a model_id.")
    brain.learning.record_feedback(
        model_id=model_id, query_type=query_type,
        positive=body.positive, request_id=body.request_id, details=body.details,
    )
    return {"recorded": True, "model": model_id, "query_type": query_type,
            "positive": body.positive}

@app.post("/api/v1/learning/save")
async def save_learning():
    """Persist learning data to disk immediately."""
    if not brain.learning:
        return {"error": "Self-learning engine not available"}
    brain.learning.save()
    return {"saved": True}

@app.post("/api/v1/learning/reset")
async def reset_learning():
    """Reset all learning data (start fresh)."""
    if not brain.learning:
        return {"error": "Self-learning engine not available"}
    brain.learning.reset()
    return {"reset": True}


# ═══════════════════════════════════════════════════════════════
#  v4.0: Quantization & Compression Manager
# ═══════════════════════════════════════════════════════════════

@app.get("/api/v1/quantization/report")
async def quantization_report():
    """Get model space usage and compression recommendations."""
    if not brain.quantization:
        return {"error": "Quantization manager not available"}
    await brain.quantization.scan_models()
    return brain.quantization.get_space_report()

@app.get("/api/v1/quantization/models")
async def quantization_models():
    """List all models with size and quantization info."""
    if not brain.quantization:
        return {"error": "Quantization manager not available"}
    info = await brain.quantization.scan_models()
    return {
        model_id: {
            "size_gb": i.size_gb, "params": i.parameter_count,
            "quant": i.quantization, "family": i.family,
        }
        for model_id, i in info.items()
    }

@app.get("/api/v1/quantization/recommend")
async def quantization_recommend(vram_gb: float = 0):
    """Get quantization recommendations based on available VRAM."""
    if not brain.quantization:
        return {"error": "Quantization manager not available"}
    await brain.quantization.scan_models()
    recs = brain.quantization.get_compression_recommendations(vram_gb)
    return {
        "recommendations": [
            {
                "model": r.model_id,
                "current": f"{r.current_size_gb}GB ({r.current_quant})",
                "recommended": r.recommended_model,
                "new_size": f"{r.estimated_size_gb}GB",
                "savings": f"{r.savings_gb}GB ({r.savings_percent}%)",
                "quality_kept": f"{r.quality_retention*100:.0f}%",
                "reason": r.reason,
            }
            for r in recs
        ]
    }

class CompressRequest(BaseModel):
    model: str
    target_quant: str = "q4_K_M"

@app.post("/api/v1/quantization/compress")
async def compress_model(body: CompressRequest):
    """Pull a quantized version of a model to save space."""
    if not brain.quantization:
        return {"error": "Quantization manager not available"}
    result = await brain.quantization.compress_model(body.model, body.target_quant)
    if result.get("success"):
        # Re-discover after compression
        await brain.discover_ollama_models()
    return result

@app.get("/api/v1/quantization/optimal")
async def optimal_quant(params: str = "8b", vram_gb: float = 8):
    """Get the optimal quantization level for a model size and VRAM."""
    if not brain.quantization:
        return {"error": "Quantization manager not available"}
    optimal = brain.quantization.get_optimal_quant_for_vram(params, vram_gb)
    return {"params": params, "vram_gb": vram_gb, "optimal_quant": optimal}


# ═══════════════════════════════════════════════════════════════
#  v4.0: Knowledge Distillation
# ═══════════════════════════════════════════════════════════════

@app.get("/api/v1/distillation/stats")
async def distillation_stats():
    """Get distillation engine status and dataset info."""
    if not brain.distillation:
        return {"error": "Distillation engine not available"}
    return brain.distillation.get_stats()

class DistillRequest(BaseModel):
    teacher_model: str
    student_model: str
    domain: str = "general"
    num_samples: int = 30

@app.post("/api/v1/distillation/start")
async def start_distillation(body: DistillRequest):
    """Start a distillation job: teacher model teaches student model."""
    if not brain.distillation:
        return {"error": "Distillation engine not available"}
    job = await brain.distillation.start_job(
        teacher_model=body.teacher_model,
        student_model=body.student_model,
        domain=body.domain,
        num_samples=body.num_samples,
    )
    return {"job_id": job.id, "status": job.status, "target": job.target_model_name}

@app.get("/api/v1/distillation/jobs")
async def distillation_jobs():
    """List all distillation jobs."""
    if not brain.distillation:
        return {"error": "Distillation engine not available"}
    return brain.distillation.get_all_jobs()

@app.get("/api/v1/distillation/jobs/{job_id}")
async def distillation_job_status(job_id: str):
    """Get status of a specific distillation job."""
    if not brain.distillation:
        return {"error": "Distillation engine not available"}
    status = brain.distillation.get_job_status(job_id)
    if not status:
        raise HTTPException(404, "Job not found")
    return status

class CollectRequest(BaseModel):
    domain: str = "general"
    num_samples: int = 20
    teacher_model: str = ""

@app.post("/api/v1/distillation/collect")
async def collect_distillation_data(body: CollectRequest):
    """Collect distillation training data from a teacher model."""
    if not brain.distillation:
        return {"error": "Distillation engine not available"}
    collected = await brain.distillation.collect_dataset(
        domain=body.domain, num_samples=body.num_samples,
        teacher_model=body.teacher_model or None,
    )
    return {"domain": body.domain, "samples_collected": collected}

@app.get("/api/v1/distillation/datasets")
async def distillation_datasets():
    """List available distillation datasets."""
    if not brain.distillation:
        return {"error": "Distillation engine not available"}
    return {
        domain: {
            "samples": len(samples),
            "avg_quality": round(sum(s.quality_score for s in samples) / len(samples), 3) if samples else 0,
            "teachers": list(set(s.teacher_model for s in samples)),
        }
        for domain, samples in brain.distillation.datasets.items()
    }


# ═══════════════════════════════════════════════════════════════
#  Voice: speech-to-text and text-to-speech (OpenAI-compatible)
# ═══════════════════════════════════════════════════════════════

class SpeechRequest(BaseModel):
    input: str
    voice: str = ""
    model: str = ""
    response_format: str = "mp3"
    speed: float = 1.0
    language: str = ""     # "ta", "en", "ta-IN" ... empty = work it out from the text
    backend: str = ""      # force one of: local, groq, openai, sarvam

@app.get("/api/v1/audio/capabilities")
async def audio_capabilities():
    """Which speech backends are configured. The chat screen uses this to
    decide between the gateway's voices and the browser's built-in ones."""
    return brain.audio.capabilities()

@app.post("/api/v1/audio/transcriptions")
async def audio_transcriptions(file: UploadFile = File(...), model: str = Form(""),
                               language: str = Form(""), prompt: str = Form(""),
                               response_format: str = Form("json"), backend: str = Form("")):
    """Speech to text. Same shape as OpenAI's endpoint, so its SDK works."""
    data = await file.read(MAX_AUDIO_BYTES + 1)
    try:
        result = await brain.audio.transcribe(
            data, filename=file.filename or "audio.webm",
            content_type=file.content_type or "application/octet-stream",
            language=language, model=model, prompt=prompt, backend=backend)
    except AudioError as e:
        raise HTTPException(400 if "configured" in str(e) or "empty" in str(e)
                            or "larger" in str(e) else 502, str(e)) from e
    if response_format == "text":
        return Response(result["text"], media_type="text/plain; charset=utf-8")
    return result

@app.post("/api/v1/audio/speech")
async def audio_speech(body: SpeechRequest):
    """Text to speech. Returns the audio itself."""
    try:
        result = await brain.audio.speak(
            body.input, voice=body.voice, model=body.model, fmt=body.response_format,
            language=body.language, speed=body.speed, backend=body.backend)
    except AudioError as e:
        raise HTTPException(400 if "configured" in str(e) or "no text" in str(e)
                            or "longer" in str(e) else 502, str(e)) from e
    return Response(result["audio"], media_type=result["content_type"], headers={
        "X-Neural-Brain-Backend": result["backend"], "X-Neural-Brain-Model": result["model"],
        "Cache-Control": "no-store"})


# ═══ WebSocket ═══

@app.websocket("/ws")
async def websocket_chat(ws: WebSocket):
    # HTTP middleware does not see WebSockets. Browsers cannot set headers on
    # the handshake, so ?api_key= is accepted here (and only here).
    try:
        security.authorize(ws, "client", allow_query=True)
    except security.AuthError:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            data = json.loads(await ws.receive_text())
            if data.get("type") == "chat":
                req = CompletionRequest(
                    messages=data.get("messages", []), model=data.get("model", ""),
                    product=data.get("product", ""), system=data.get("system", ""),
                    temperature=data.get("temperature", 0.7),
                    max_tokens=data.get("max_tokens", 4096), stream=True,
                    tools=data.get("tools", []), tool_choice=data.get("tool_choice", "auto"),
                )
                result = StreamResult()
                try:
                    async for chunk in brain.complete_stream(req, result=result):
                        if isinstance(chunk, dict):
                            await ws.send_text(json.dumps({"type": "tool_calls", **chunk}))
                        else:
                            await ws.send_text(json.dumps({"type": "chunk", "content": chunk}))
                except WebSocketDisconnect:
                    raise
                except Exception as e:
                    await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
                    continue
                await ws.send_text(json.dumps({
                    "type": "done", "model": result.model, "usage": result.usage,
                    "cost_usd": result.cost, "request_id": result.request_id,
                    "finish_reason": result.finish_reason,
                    "tool_calls": result.tool_calls}))
            elif data.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        pass


# ═══ Serve Frontend ═══
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
# The screen loads nothing from other sites and runs no inline script, so the
# policy can be strict. Microphone only for this origin.
FRONTEND_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; "
                                "img-src 'self' data:; media-src 'self' blob:; "
                                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"),
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}

if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")
    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(frontend_dir, "index.html"), headers=FRONTEND_HEADERS)


if __name__ == "__main__":
    import uvicorn
    # Loopback by default. Set NEURAL_BRAIN_HOST=0.0.0.0 to serve the network,
    # and set NEURAL_BRAIN_API_KEYS first - without keys only loopback is served.
    uvicorn.run(app, host=os.getenv("NEURAL_BRAIN_HOST", "127.0.0.1"),
                port=int(os.getenv("NEURAL_BRAIN_PORT", "8200")), log_level="info")
