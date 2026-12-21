"""
KaasAI Neural Brain v4.0 — Self-Learning Local-First LLM Gateway
Central AI backbone — zero API keys needed. 100% functional with just Ollama.

v4.0 FEATURES:
- SELF-LEARNING: Adapts routing based on real performance data (latency, quality, feedback)
- QUANTIZATION: Auto-detects and prefers compressed model variants for speed + space savings
- DISTILLATION: Larger models teach smaller ones — local AI gets smarter over time
- SUB-2-SECOND RESPONSES: Aggressive caching, model warmup, connection pooling, fast routing
- 45+ local Ollama models across all categories (code, reasoning, vision, audio, embedding)
- Tiered model selection: auto-picks best model for your hardware (2GB → 48GB VRAM)

PERFORMANCE TARGET: Quality responses in <1-2 seconds via:
- Warm model pool (pre-loaded in GPU memory)
- Connection pooling (zero TCP handshake overhead)
- Prompt caching (instant repeat responses)
- Adaptive routing (learned fast+good models first)
- Quantized models (smaller = faster inference)

MODEL TIERS (Local):
- Tier 1 (1-4B): Qwen3 1.7B/4B, Phi4-Mini, Llama 3.2 1B/3B — any hardware, <0.5s
- Tier 2 (7-8B): Qwen3 8B, Gemma 3 12B, Qwen 2.5 Coder 7B — 4GB VRAM, <1s
- Tier 3 (14B): Phi4, Qwen3 14B, DeepSeek R1 14B — 8GB VRAM, <2s
- Tier 4 (27-32B): Qwen3 32B, Gemma 3 27B, DeepSeek R1 32B — 16-24GB VRAM, <3s

CLOUD PROVIDERS (optional, for users with API keys):
- Anthropic, OpenAI, Google, Groq, Ollama, OpenRouter, Together,
  HuggingFace, Mistral, xAI, DeepSeek, LM Studio, vLLM, Custom
"""
import os
import copy
import json
import time
import uuid
import random
import asyncio
import hashlib
import logging
from enum import Enum
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, AsyncGenerator, Union
from collections import defaultdict, OrderedDict

from core import quality as quality_signals

logger = logging.getLogger("neural-brain")

# The engine's parts live in their own modules. They are re-exported here so
# existing imports (`from core.brain import CompletionRequest, PromptCache ...`)
# keep working.
from core.types import (  # noqa: F401
    ProviderType, ModelCapability, RoutingStrategy, ModelConfig, ProviderConfig,
    CompletionRequest, CompletionResponse, StreamResult, EmbeddingRequest, EmbeddingResponse,
)
from core.catalog import DEFAULT_MODELS, QUALITY_RANKING, LOCAL_QUALITY_RANKING  # noqa: F401
from core.cache import PromptCache, _env_flag  # noqa: F401
from core.usage import UsageTracker  # noqa: F401
from core.router import SmartRouter  # noqa: F401
from core.presets import PRODUCT_PRESETS  # noqa: F401


# ═══════════════════════════════════════════════════════
# Neural Brain — Main Engine (same as v1, full code)
# ═══════════════════════════════════════════════════════

class NeuralBrain:
    def __init__(self):
        self.models: Dict[str, ModelConfig] = dict(DEFAULT_MODELS)
        self.providers: Dict[ProviderType, ProviderConfig] = {}
        self.router = SmartRouter(self.models)
        self.cache = PromptCache()
        self.usage = UsageTracker()
        self.product_presets = dict(PRODUCT_PRESETS)
        self._rate_counters: Dict[str, List[float]] = defaultdict(list)
        self._sessions: Dict[str, Any] = {}  # Connection pool: provider → aiohttp.ClientSession
        self._installed_ollama_models: set = set()  # Track what's actually installed
        # request_id -> (model_id, query_type), so feedback can name a request instead of a model
        self._recent_requests: "OrderedDict[str, tuple]" = OrderedDict()
        self._judge_tasks: set = set()

        # v4.0: Self-learning, quantization, distillation
        self.learning = None      # Initialized lazily
        self.quantization = None  # Initialized lazily
        self.distillation = None  # Initialized lazily
        self._init_v4_engines()
        # The router was built before the learning engine existed; without this
        # line learned rankings were recorded but never used for routing.
        self.router.learning = self.learning
        self._auto_configure()

    def _init_v4_engines(self):
        """Initialize v4.0 engines: self-learning, quantization, distillation."""
        try:
            from core.learning import SelfLearningEngine
            self.learning = SelfLearningEngine()
            logger.info("Self-learning engine initialized")
        except Exception as e:
            logger.warning(f"Self-learning engine init failed: {e}")

        try:
            from core.quantization import QuantizationManager
            self.quantization = QuantizationManager(brain=self)
            logger.info("Quantization manager initialized")
        except Exception as e:
            logger.warning(f"Quantization manager init failed: {e}")

        try:
            from core.distillation import DistillationEngine
            self.distillation = DistillationEngine(brain=self)
            logger.info("Distillation engine initialized")
        except Exception as e:
            logger.warning(f"Distillation engine init failed: {e}")

    async def _get_session(self, provider: str = "default") -> Any:
        """Reuse aiohttp sessions per provider for connection pooling.
        Optimized for sub-2-second response times with aggressive keep-alive."""
        import aiohttp
        session = self._sessions.get(provider)
        if session is None or session.closed:
            connector = aiohttp.TCPConnector(
                limit=200, limit_per_host=50,   # More concurrent connections
                ttl_dns_cache=600,               # Cache DNS 10 minutes
                enable_cleanup_closed=True,      # Auto-cleanup closed connections
                keepalive_timeout=300,            # Keep connections alive 5 minutes
            )
            timeout = aiohttp.ClientTimeout(
                total=120, connect=5,            # Fast connect timeout
                sock_connect=5, sock_read=120,
            )
            session = aiohttp.ClientSession(connector=connector, timeout=timeout)
            self._sessions[provider] = session
        return session

    async def close(self):
        """Cleanup all sessions and persist learning data on shutdown."""
        # Save learning data before shutdown
        if self.learning:
            try:
                self.learning.save()
                logger.info("Learning data persisted to disk")
            except Exception as e:
                logger.warning(f"Failed to save learning data: {e}")

        for session in self._sessions.values():
            if session and not session.closed:
                await session.close()
        self._sessions.clear()

    def _auto_configure(self):
        env_map = {
            ProviderType.ANTHROPIC: ("ANTHROPIC_API_KEY", "https://api.anthropic.com"),
            ProviderType.OPENAI: ("OPENAI_API_KEY", "https://api.openai.com/v1"),
            ProviderType.GOOGLE: ("GOOGLE_API_KEY", "https://generativelanguage.googleapis.com/v1beta"),
            ProviderType.GROQ: ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
            ProviderType.OPENROUTER: ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
            ProviderType.TOGETHER: ("TOGETHER_API_KEY", "https://api.together.xyz/v1"),
            ProviderType.HUGGINGFACE: ("HF_API_KEY", "https://api-inference.huggingface.co"),
            ProviderType.MISTRAL: ("MISTRAL_API_KEY", "https://api.mistral.ai/v1"),
            ProviderType.XAI: ("XAI_API_KEY", "https://api.x.ai/v1"),
            ProviderType.DEEPSEEK: ("DEEPSEEK_API_KEY", "https://api.deepseek.com"),
            ProviderType.MINIMAX: ("MINIMAX_API_KEY", "https://api.minimax.io/v1"),
        }
        for ptype, (env_var, base_url) in env_map.items():
            key = os.getenv(env_var, "")
            if key:
                self.configure_provider(ptype.value, api_key=key, base_url=base_url)

        # Auto-detect Ollama
        ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.providers[ProviderType.OLLAMA] = ProviderConfig(
            type=ProviderType.OLLAMA, name="Ollama (Local)",
            base_url=ollama_url, is_local=True,
            models=[m for m in self.models.values() if m.provider == ProviderType.OLLAMA],
        )
        # Auto-detect LM Studio
        self.providers[ProviderType.LM_STUDIO] = ProviderConfig(
            type=ProviderType.LM_STUDIO, name="LM Studio (Local)",
            base_url=os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1"),
            is_local=True,
            models=[m for m in self.models.values() if m.provider == ProviderType.LM_STUDIO],
        )

    def configure_provider(self, provider: str, api_key: str = "",
                          base_url: str = "", **kwargs) -> ProviderConfig:
        ptype = ProviderType(provider)
        config = ProviderConfig(
            type=ptype, name=ptype.value.replace("_", " ").title(),
            base_url=base_url, api_key=api_key,
            is_local=ptype in (ProviderType.OLLAMA, ProviderType.LM_STUDIO, ProviderType.VLLM),
            models=[m for m in self.models.values() if m.provider == ptype], **kwargs,
        )
        self.providers[ptype] = config
        for m in self.models.values():
            if m.provider == ptype:
                m.enabled = True
        logger.info(f"Configured provider: {ptype.value} ({len(config.models)} models)")
        return config

    def add_custom_model(self, model_id: str, provider: str, name: str,
                        endpoint: str = "", **kwargs) -> ModelConfig:
        ptype = ProviderType(provider) if provider in [p.value for p in ProviderType] else ProviderType.CUSTOM
        model = ModelConfig(id=model_id, provider=ptype, name=name, endpoint=endpoint, **kwargs)
        self.models[model_id] = model
        self.router = SmartRouter(self.models, learning_engine=self.learning)
        return model

    def register_product(self, product_name: str, preset: Dict):
        self.product_presets[product_name] = preset

    def _apply_preset(self, req: CompletionRequest):
        if req.product and req.product in self.product_presets:
            preset = self.product_presets[req.product]
            if not req.model:
                req.model = preset.get("default_model", "")
            if not req.required_capabilities:
                req.required_capabilities = preset.get("required_capabilities", [])
            if req.routing_strategy == RoutingStrategy.LOCAL_FIRST:
                req.routing_strategy = preset.get("routing_strategy", RoutingStrategy.LOCAL_FIRST)

    def _candidates(self, req: CompletionRequest, preferred: Optional[List[str]] = None):
        """Models to try, in order: the requested model, any caller-preferred
        fallbacks, then the router's picks. Returns (models, pinned) where
        pinned models are tried even if their provider is not configured."""
        ordered: List[ModelConfig] = []
        for mid in [req.model] + list(preferred or []):
            m = self.models.get(mid) if mid else None
            if m is not None and m.enabled and m not in ordered:
                ordered.append(m)
        pinned = list(ordered)
        for m in self.router.select_model(req, query_type=getattr(req, '_query_type', ''))[:7]:
            if m not in ordered:
                ordered.append(m)
        return ordered, pinned

    def _admit(self, model: ModelConfig, pinned: List[ModelConfig]) -> Optional[str]:
        """None if the model may be called now, else the reason it may not."""
        provider = self.providers.get(model.provider)
        if model not in pinned and (not provider or not provider.enabled):
            return "provider not configured"
        if provider and not self._check_rate_limit(model.provider.value, provider.rate_limit_rpm):
            return f"rate limit reached for {model.provider.value}"
        return None

    def _record_failure(self, req: CompletionRequest, model: ModelConfig,
                        query_type: str, error: Exception):
        logger.warning(f"Provider {model.provider.value}/{model.id} failed: {error}")
        self.usage.record_error(req, model.provider.value, model.id, str(error))
        model.success_rate = max(0, model.success_rate - 5)
        if self.learning:
            self.learning.record_request(
                model_id=model.id, query_type=query_type, latency_ms=0, success=False)

    def _record_success(self, req: CompletionRequest, model: ModelConfig,
                        resp: CompletionResponse, query_type: str):
        """Usage, model stats and learning for one answered request.
        Shared by the buffered and the streaming path."""
        self.usage.record(req, resp)
        model.total_requests += 1
        model.total_tokens += resp.usage.get("total_tokens", 0)
        model.total_cost += resp.cost
        model.success_rate = min(100.0, model.success_rate + 1)
        model.avg_latency_ms = (model.avg_latency_ms * 0.9 + resp.latency_ms * 0.1) if model.avg_latency_ms > 0 else resp.latency_ms

        self._remember_request(resp.request_id, model.id, query_type)
        if self.learning:
            # Quality comes from evidence only (see core/quality.py). None means
            # "no signal": latency is scored separately and is not quality.
            score = quality_signals.assess_response(
                resp.content, finish_reason=resp.finish_reason, query_type=query_type,
                tool_calls=resp.tool_calls,
                wants_json=quality_signals.wants_json(req.response_format),
            )
            self.learning.record_request(
                model_id=model.id, query_type=query_type,
                latency_ms=resp.latency_ms, success=True,
                tokens=resp.usage.get("total_tokens", 0),
                quality_score=-1 if score is None else score,
            )
            if score is None:
                self._maybe_judge(req, resp, model, query_type)

    async def complete(self, req: CompletionRequest) -> CompletionResponse:
        self._apply_preset(req)

        cached = self.cache.get(req)
        if cached:
            self.usage.record(req, cached)
            return cached

        query_type = getattr(req, '_query_type', '') or 'general'

        # One path for every request: the explicitly requested model goes first,
        # then the router's picks. Rate limits, usage and learning apply to all.
        candidates, pinned = self._candidates(req)
        last_error = None
        for model in candidates:
            refused = self._admit(model, pinned)
            if refused:
                if "rate limit" in refused:
                    last_error = RuntimeError(refused)
                continue
            try:
                resp = await self._call_provider(model, req)
            except Exception as e:
                last_error = e
                self._record_failure(req, model, query_type, e)
                continue
            self.cache.set(req, resp)
            self._record_success(req, model, resp, query_type)
            return resp
        raise RuntimeError(f"All providers failed. Last error: {last_error}")

    def _remember_request(self, request_id: str, model_id: str, query_type: str):
        if not request_id:
            return
        self._recent_requests[request_id] = (model_id, query_type)
        while len(self._recent_requests) > 5000:
            self._recent_requests.popitem(last=False)

    def lookup_request(self, request_id: str) -> Optional[tuple]:
        """(model_id, query_type) for a recent request id, or None."""
        return self._recent_requests.get(request_id)

    # ─── Optional sampled LLM judge (off by default) ───

    def _maybe_judge(self, req: CompletionRequest, resp: CompletionResponse,
                     model: ModelConfig, query_type: str):
        """Grade a sample of answers with a judge model, in the background.

        NEURAL_BRAIN_JUDGE_MODEL: a model id from the catalog (unset = off).
        NEURAL_BRAIN_JUDGE_SAMPLE_RATE: 0..1 share of answers to grade (default 0).
        Pick a local judge to keep prompts on this machine.
        """
        judge_id = os.getenv("NEURAL_BRAIN_JUDGE_MODEL", "").strip()
        if not judge_id or judge_id == model.id or judge_id not in self.models:
            return
        try:
            rate = float(os.getenv("NEURAL_BRAIN_JUDGE_SAMPLE_RATE", "0"))
        except ValueError:
            return
        if rate <= 0 or random.random() >= rate:
            return
        question = quality_signals.last_user_text(req.messages)
        if not question or not (resp.content or "").strip():
            return
        task = asyncio.create_task(
            self._judge(judge_id, question, resp.content, model.id, query_type))
        self._judge_tasks.add(task)
        task.add_done_callback(self._judge_tasks.discard)

    async def _judge(self, judge_id: str, question: str, answer: str,
                     model_id: str, query_type: str) -> Optional[float]:
        try:
            judge_req = CompletionRequest(
                messages=[{"role": "user",
                           "content": quality_signals.build_judge_prompt(question, answer)}],
                model=judge_id, temperature=0, max_tokens=8,
            )
            # Direct provider call: no fallback, no cache, no learning, no recursion.
            verdict = await self._call_provider(self.models[judge_id], judge_req)
            score = quality_signals.parse_judge_score(verdict.content)
            if score is not None and self.learning:
                self.learning.record_quality(model_id, query_type, score, source="judge")
            return score
        except Exception as e:
            logger.debug(f"Judge {judge_id} failed: {e}")
            return None

    async def complete_stream(self, req: CompletionRequest,
                              result: Optional[StreamResult] = None,
                              preferred: Optional[List[str]] = None) -> AsyncGenerator[str, None]:
        """Stream text chunks, with the same routing, failover, rate limits,
        usage tracking and learning as complete().

        Failover happens only before the first chunk: once text has reached the
        caller, switching models would splice two answers together, so a
        mid-stream failure is raised instead. Pass ``result`` to learn which
        model answered and what it cost. Streams are not cached.
        """
        req.stream = True
        self._apply_preset(req)
        query_type = getattr(req, '_query_type', '') or 'general'
        result = result if result is not None else StreamResult()

        candidates, pinned = self._candidates(req, preferred)
        last_error = None
        for model in candidates:
            refused = self._admit(model, pinned)
            if refused:
                if "rate limit" in refused:
                    last_error = RuntimeError(refused)
                continue

            result.model, result.provider = model.id, model.provider.value
            result.request_id = req.request_id or uuid.uuid4().hex[:16]
            result.usage, result.finish_reason = {}, "stop"
            result.models_tried.append(model.id)
            start = time.time()
            parts: List[str] = []
            try:
                async for chunk in self._stream_provider(model, req, result):
                    if not chunk:
                        continue
                    if not parts:
                        result.ttft_ms = (time.time() - start) * 1000
                    parts.append(chunk)
                    yield chunk
                if not parts:
                    raise RuntimeError("empty response")
            except Exception as e:
                self._record_failure(req, model, query_type, e)
                if parts:
                    raise  # the caller already has part of this model's answer
                last_error = e
                continue

            usage = dict(result.usage)
            usage.setdefault("prompt_tokens", 0)
            usage.setdefault("completion_tokens", 0)
            usage["total_tokens"] = usage.get("total_tokens") or (
                usage["prompt_tokens"] + usage["completion_tokens"])
            result.usage = usage
            result.latency_ms = (time.time() - start) * 1000
            result.cost = self._calculate_cost(model, usage)
            self._record_success(req, model, CompletionResponse(
                id=result.request_id, content="".join(parts), model=model.id,
                provider=model.provider.value, usage=usage, cost=result.cost,
                latency_ms=result.latency_ms, finish_reason=result.finish_reason,
                request_id=result.request_id,
            ), query_type)
            return
        raise RuntimeError(f"All providers failed. Last error: {last_error}")

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        import aiohttp
        model_id = req.model

        # Local-first: try Ollama embedding models before cloud
        local_embed_models = ["ollama/qwen3-embedding", "ollama/nomic-embed-text", "ollama/mxbai-embed-large"]
        if not model_id or model_id in local_embed_models or model_id.startswith("ollama/"):
            ollama_model = model_id.replace("ollama/", "") if model_id else "qwen3-embedding"
            ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
            try:
                session = await self._get_session("ollama")
                all_embeddings = []
                for text in req.texts:
                    resp = await session.post(
                        f"{ollama_url}/api/embed",
                        json={"model": ollama_model, "input": text},
                        timeout=aiohttp.ClientTimeout(total=60),
                    )
                    data = await resp.json()
                    if "embeddings" in data and data["embeddings"]:
                        all_embeddings.append(data["embeddings"][0])
                    elif "embedding" in data:
                        all_embeddings.append(data["embedding"])
                    else:
                        raise RuntimeError(f"Ollama embed failed: {data}")
                return EmbeddingResponse(
                    embeddings=all_embeddings,
                    model=f"ollama/{ollama_model}", provider="ollama", usage={},
                    dimensions=len(all_embeddings[0]) if all_embeddings else 0,
                )
            except Exception as e:
                if model_id and model_id.startswith("ollama/"):
                    raise
                logger.warning(f"Local embedding failed, falling back to cloud: {e}")

        # Fallback to OpenAI embeddings
        model_id = model_id or "text-embedding-3-small"
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("No local embedding model available and no OPENAI_API_KEY set. "
                             "Install an Ollama embedding model: ollama pull nomic-embed-text")
        session = await self._get_session("openai")
        resp = await session.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model_id, "input": req.texts},
            timeout=aiohttp.ClientTimeout(total=60),
        )
        data = await resp.json()
        return EmbeddingResponse(
            embeddings=[d["embedding"] for d in data.get("data", [])],
            model=model_id, provider="openai", usage=data.get("usage", {}),
            dimensions=len(data["data"][0]["embedding"]) if data.get("data") else 0,
        )

    async def _call_provider(self, model: ModelConfig, req: CompletionRequest) -> CompletionResponse:
        start = time.time()
        request_id = req.request_id or uuid.uuid4().hex[:16]
        if model.provider == ProviderType.ANTHROPIC:
            resp = await self._call_anthropic(model, req)
        elif model.provider == ProviderType.GOOGLE:
            resp = await self._call_google(model, req)
        elif model.provider in (ProviderType.OLLAMA, ProviderType.LM_STUDIO, ProviderType.VLLM):
            resp = await self._call_local(model, req)
        else:
            # OpenAI-compatible: OpenAI, Groq, Mistral, xAI, DeepSeek, MiniMax, OpenRouter, Together
            resp = await self._call_openai_compatible(model, req)
        resp.latency_ms = (time.time() - start) * 1000
        resp.request_id = request_id
        resp.cost = self._calculate_cost(model, resp.usage)
        return resp

    async def _call_anthropic(self, model: ModelConfig, req: CompletionRequest) -> CompletionResponse:
        import aiohttp
        provider = self.providers.get(ProviderType.ANTHROPIC)
        key = provider.api_key if provider else os.getenv("ANTHROPIC_API_KEY", "")
        body = {"model": model.id, "max_tokens": req.max_tokens,
                "temperature": req.temperature, "messages": req.messages}
        if req.system: body["system"] = req.system
        if req.tools: body["tools"] = req.tools
        if req.stop: body["stop_sequences"] = req.stop
        session = await self._get_session("anthropic")
        resp = await session.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json=body, timeout=aiohttp.ClientTimeout(total=120),
        )
        data = await resp.json()
        if resp.status != 200:
            raise RuntimeError(f"Anthropic error {resp.status}: {data.get('error', {}).get('message', str(data))}")
        content = ""
        tool_calls = []
        for block in data.get("content", []):
            if block["type"] == "text": content += block["text"]
            elif block["type"] == "tool_use": tool_calls.append(block)
        return CompletionResponse(
            id=data.get("id", ""), content=content, model=model.id, provider="anthropic",
            usage={"prompt_tokens": data.get("usage", {}).get("input_tokens", 0),
                   "completion_tokens": data.get("usage", {}).get("output_tokens", 0),
                   "total_tokens": data.get("usage", {}).get("input_tokens", 0) + data.get("usage", {}).get("output_tokens", 0)},
            finish_reason=data.get("stop_reason", "end_turn"), tool_calls=tool_calls,
        )

    async def _call_google(self, model: ModelConfig, req: CompletionRequest) -> CompletionResponse:
        import aiohttp
        key = os.getenv("GOOGLE_API_KEY", "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model.id}:generateContent?key={key}"
        contents = [{"role": "user" if msg["role"] == "user" else "model",
                     "parts": [{"text": msg["content"]}]} for msg in req.messages]
        body = {"contents": contents, "generationConfig": {"temperature": req.temperature, "maxOutputTokens": req.max_tokens}}
        if req.system: body["systemInstruction"] = {"parts": [{"text": req.system}]}
        session = await self._get_session("google")
        resp = await session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=120))
        data = await resp.json()
        if "error" in data:
            raise RuntimeError(f"Google error: {data['error'].get('message', str(data))}")
        content = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        return CompletionResponse(
            id="", content=content, model=model.id, provider="google",
            usage={"prompt_tokens": usage.get("promptTokenCount", 0),
                   "completion_tokens": usage.get("candidatesTokenCount", 0),
                   "total_tokens": usage.get("totalTokenCount", 0)},
        )

    async def _call_local(self, model: ModelConfig, req: CompletionRequest) -> CompletionResponse:
        import aiohttp
        if model.provider == ProviderType.OLLAMA:
            endpoint = self._ollama_endpoint(model)
            model_name = model.id.replace("ollama/", "")
            messages = []
            if req.system: messages.append({"role": "system", "content": req.system})
            messages.extend(req.messages)
            # Performance: keep_alive=300s keeps model loaded in GPU for fast subsequent calls
            body = {"model": model_name, "messages": messages, "stream": False,
                    "keep_alive": "5m",
                    "options": {"temperature": req.temperature, "num_predict": req.max_tokens,
                                "num_thread": 0}}  # 0 = auto-detect optimal threads
            session = await self._get_session("ollama")
            resp = await session.post(f"{endpoint}/api/chat", json=body,
                                     timeout=aiohttp.ClientTimeout(total=120))
            data = await resp.json()
            if resp.status != 200 or "error" in data:
                raise RuntimeError(f"Ollama error {resp.status}: {data.get('error', data)}")
            return CompletionResponse(
                id="", content=data.get("message", {}).get("content", ""),
                model=model.id, provider="ollama",
                usage={"prompt_tokens": data.get("prompt_eval_count", 0),
                       "completion_tokens": data.get("eval_count", 0),
                       "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0)},
                finish_reason=data.get("done_reason", "stop") or "stop",
            )
        else:
            return await self._call_openai_compatible(model, req)

    async def _call_openai_compatible(self, model: ModelConfig, req: CompletionRequest) -> CompletionResponse:
        import aiohttp
        provider = self.providers.get(model.provider)
        base_url = model.endpoint or (provider.base_url if provider else "")
        key = (provider.api_key if provider else "") or os.getenv(model.api_key_env, "")
        messages = []
        if req.system: messages.append({"role": "system", "content": req.system})
        messages.extend(req.messages)
        model_id = model.id.split("/")[-1] if "/" in model.id else model.id
        body = {"model": model_id, "messages": messages,
                "temperature": req.temperature, "max_tokens": req.max_tokens}
        if req.tools:
            body["tools"] = [{"type": "function", "function": t} for t in req.tools]
        headers = {"Content-Type": "application/json"}
        if key: headers["Authorization"] = f"Bearer {key}"
        if provider and provider.headers: headers.update(provider.headers)
        session = await self._get_session(model.provider.value)
        resp = await session.post(f"{base_url}/chat/completions", headers=headers, json=body,
                                 timeout=aiohttp.ClientTimeout(total=provider.timeout_seconds if provider else 120))
        data = await resp.json()
        if resp.status != 200:
            raise RuntimeError(f"{model.provider.value} error: {data}")
        choice = data["choices"][0]
        return CompletionResponse(
            id=data.get("id", ""), content=choice["message"].get("content", ""),
            model=model.id, provider=model.provider.value,
            usage=data.get("usage", {}), finish_reason=choice.get("finish_reason", "stop"),
        )

    # Providers known to accept OpenAI's stream_options.include_usage. Others
    # are not sent the field (some reject unknown fields); usage is still read
    # if they volunteer it.
    _STREAM_USAGE_PROVIDERS = (ProviderType.OPENAI, ProviderType.GROQ, ProviderType.OPENROUTER,
                               ProviderType.DEEPSEEK, ProviderType.TOGETHER, ProviderType.XAI)

    @staticmethod
    async def _raise_for_stream_status(resp, label: str):
        if resp.status != 200:
            body = (await resp.text())[:300]
            raise RuntimeError(f"{label} error {resp.status}: {body}")

    async def _stream_provider(self, model: ModelConfig, req: CompletionRequest,
                               meta: Optional[StreamResult] = None) -> AsyncGenerator[str, None]:
        """Yield text chunks from one provider. Raises on HTTP or provider
        errors (they used to end the stream silently, looking like an empty
        answer). Token usage and finish reason are written to ``meta``."""
        import aiohttp
        meta = meta if meta is not None else StreamResult()

        if model.provider == ProviderType.ANTHROPIC:
            provider = self.providers.get(ProviderType.ANTHROPIC)
            key = provider.api_key if provider else os.getenv("ANTHROPIC_API_KEY", "")
            base = (provider.base_url if provider and provider.base_url
                    else "https://api.anthropic.com").rstrip("/")
            body = {"model": model.id, "max_tokens": req.max_tokens,
                    "temperature": req.temperature, "messages": req.messages, "stream": True}
            if req.system: body["system"] = req.system
            if req.stop: body["stop_sequences"] = req.stop
            session = await self._get_session("anthropic")
            async with session.post(
                f"{base}/v1/messages",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json=body,
            ) as resp:
                await self._raise_for_stream_status(resp, "Anthropic")
                async for line in resp.content:
                    text = line.decode("utf-8").strip()
                    if not text.startswith("data: "):
                        continue
                    try:
                        event = json.loads(text[6:])
                    except json.JSONDecodeError:
                        continue
                    etype = event.get("type")
                    if etype == "content_block_delta":
                        yield event.get("delta", {}).get("text", "")
                    elif etype == "message_start":
                        u = event.get("message", {}).get("usage", {})
                        meta.usage["prompt_tokens"] = u.get("input_tokens", 0)
                    elif etype == "message_delta":
                        u = event.get("usage", {})
                        if "output_tokens" in u:
                            meta.usage["completion_tokens"] = u["output_tokens"]
                        stop = event.get("delta", {}).get("stop_reason")
                        if stop:
                            meta.finish_reason = "length" if stop == "max_tokens" else stop
                    elif etype == "error":
                        raise RuntimeError(f"Anthropic stream error: {event.get('error', {}).get('message', event)}")

        elif model.provider == ProviderType.OLLAMA:
            # Native Ollama streaming — faster than OpenAI-compatible format
            endpoint = self._ollama_endpoint(model)
            model_name = model.id.replace("ollama/", "")
            messages = []
            if req.system: messages.append({"role": "system", "content": req.system})
            messages.extend(req.messages)
            body = {"model": model_name, "messages": messages, "stream": True,
                    "keep_alive": "5m",
                    "options": {"temperature": req.temperature, "num_predict": req.max_tokens,
                                "num_thread": 0}}
            session = await self._get_session("ollama")
            async with session.post(f"{endpoint}/api/chat", json=body,
                                    timeout=aiohttp.ClientTimeout(total=300)) as resp:
                await self._raise_for_stream_status(resp, "Ollama")
                async for line in resp.content:
                    text = line.decode("utf-8").strip()
                    if not text:
                        continue
                    try:
                        chunk = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(f"Ollama stream error: {chunk['error']}")
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done", False):
                        meta.usage["prompt_tokens"] = chunk.get("prompt_eval_count", 0)
                        meta.usage["completion_tokens"] = chunk.get("eval_count", 0)
                        meta.finish_reason = chunk.get("done_reason") or "stop"
                        break

        elif model.provider == ProviderType.GOOGLE:
            # Gemini has its own streaming protocol, which this gateway does not
            # speak yet (the OpenAI-style call below used a wrong URL and never
            # worked). Answer in one piece rather than fail.
            full = await self._call_google(model, req)
            meta.usage.update(full.usage)
            meta.finish_reason = full.finish_reason
            yield full.content

        else:
            provider = self.providers.get(model.provider)
            base_url = model.endpoint or (provider.base_url if provider else "https://api.openai.com/v1")
            key = (provider.api_key if provider else "") or os.getenv(model.api_key_env, "")
            messages = []
            if req.system: messages.append({"role": "system", "content": req.system})
            messages.extend(req.messages)
            model_id = model.id.split("/")[-1] if "/" in model.id else model.id
            body = {"model": model_id, "messages": messages, "temperature": req.temperature,
                    "max_tokens": req.max_tokens, "stream": True}
            if model.provider in self._STREAM_USAGE_PROVIDERS:
                body["stream_options"] = {"include_usage": True}
            headers = {"Content-Type": "application/json"}
            if key: headers["Authorization"] = f"Bearer {key}"
            if provider and provider.headers: headers.update(provider.headers)
            session = await self._get_session(model.provider.value)
            async with session.post(f"{base_url}/chat/completions", headers=headers, json=body) as resp:
                await self._raise_for_stream_status(resp, model.provider.value)
                async for line in resp.content:
                    text = line.decode("utf-8").strip()
                    if not text.startswith("data: ") or text == "data: [DONE]":
                        continue
                    try:
                        chunk = json.loads(text[6:])
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        err = chunk["error"]
                        raise RuntimeError(f"{model.provider.value} stream error: "
                                           f"{err.get('message', err) if isinstance(err, dict) else err}")
                    if chunk.get("usage"):
                        u = chunk["usage"]
                        meta.usage.update({k: u[k] for k in
                                           ("prompt_tokens", "completion_tokens", "total_tokens")
                                           if isinstance(u.get(k), int)})
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        meta.finish_reason = choices[0]["finish_reason"]
                    delta = (choices[0].get("delta") or {}).get("content", "")
                    if delta:
                        yield delta

    @staticmethod
    def _ollama_endpoint(model: ModelConfig) -> str:
        """OLLAMA_URL applies to catalog models too. They carry the default
        localhost endpoint, which used to override the setting (and broke the
        Docker Compose setup, where Ollama is another container)."""
        default = "http://localhost:11434"
        if model.endpoint and model.endpoint != default:
            return model.endpoint
        return os.getenv("OLLAMA_URL", default)

    def _calculate_cost(self, model: ModelConfig, usage: Dict) -> float:
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        return (model.cost_per_1k_input * input_tokens / 1000 +
                model.cost_per_1k_output * output_tokens / 1000)

    def _check_rate_limit(self, provider: str, rpm: int) -> bool:
        now = time.time()
        self._rate_counters[provider] = [t for t in self._rate_counters[provider] if now - t < 60]
        if len(self._rate_counters[provider]) >= rpm:
            return False
        self._rate_counters[provider].append(now)
        return True

    async def discover_ollama_models(self) -> List[str]:
        import aiohttp
        url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        try:
            session = await self._get_session("ollama")
            resp = await session.get(f"{url}/api/tags", timeout=aiohttp.ClientTimeout(total=5))
            data = await resp.json()
            models = []
            for m in data.get("models", []):
                name = m["name"]
                model_id = f"ollama/{name}"
                self._installed_ollama_models.add(model_id)
                if model_id not in self.models:
                    self.add_custom_model(
                        model_id=model_id, provider="ollama", name=f"{name} (Local)",
                        endpoint=url, is_local=True,
                        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.CHEAP],
                    )
                models.append(model_id)
            logger.info(f"Ollama: {len(models)} models installed")
            return models
        except Exception as e:
            logger.warning(f"Ollama discovery failed: {e}")
            return []

    async def auto_pull_models(self, models: List[str] = None) -> List[str]:
        """Auto-pull essential Ollama models that aren't installed yet."""
        import aiohttp
        url = os.getenv("OLLAMA_URL", "http://localhost:11434")

        # Default: pull the most efficient models for each tier
        if not models:
            models = [
                "qwen3:8b",        # Best general 8B — sweet spot
                "qwen3:4b",        # Fast lightweight
                "qwen2.5-coder:7b",# Code specialist
                "deepseek-r1:8b",  # Reasoning
                "nomic-embed-text", # Embeddings
            ]

        pulled = []
        for model_name in models:
            model_id = f"ollama/{model_name}"
            if model_id in self._installed_ollama_models:
                continue
            try:
                logger.info(f"Auto-pulling model: {model_name}")
                session = await self._get_session("ollama")
                resp = await session.post(
                    f"{url}/api/pull",
                    json={"name": model_name, "stream": False},
                    timeout=aiohttp.ClientTimeout(total=1800),  # 30 min for large models
                )
                if resp.status == 200:
                    self._installed_ollama_models.add(model_id)
                    pulled.append(model_name)
                    logger.info(f"Pulled: {model_name}")
                else:
                    logger.warning(f"Failed to pull {model_name}: HTTP {resp.status}")
            except Exception as e:
                logger.warning(f"Auto-pull {model_name} failed: {e}")
        return pulled

    async def warmup_models(self, models: List[str] = None) -> List[str]:
        """Send tiny requests concurrently to pre-load models into GPU memory for <2s response times."""
        if not models:
            # Warm up the most commonly used models
            models = ["ollama/qwen3:8b", "ollama/qwen3:4b"]

        # Filter to only installed models
        to_warm = [m for m in models if m in self._installed_ollama_models or m not in self.models]

        async def _warm_one(model_id: str) -> Optional[str]:
            try:
                req = CompletionRequest(
                    messages=[{"role": "user", "content": "hi"}],
                    model=model_id, max_tokens=1, temperature=0,
                )
                await self.complete(req)
                logger.info(f"Warmed up: {model_id}")
                return model_id
            except Exception:
                return None

        # Warm up concurrently (max 2 at a time to avoid VRAM issues)
        warmed = []
        for i in range(0, len(to_warm), 2):
            batch = to_warm[i:i+2]
            results = await asyncio.gather(*[_warm_one(m) for m in batch], return_exceptions=True)
            for r in results:
                if isinstance(r, str):
                    warmed.append(r)

        return warmed

    async def periodic_save(self):
        """Periodically save learning data (call this from a background task)."""
        while True:
            await asyncio.sleep(300)  # Save every 5 minutes
            if self.learning:
                try:
                    self.learning.save()
                except Exception:
                    pass

    def get_status(self) -> Dict:
        status = {
            "version": "4.0.0",
            "total_models": len(self.models),
            "total_providers": len(self.providers),
            "performance_target": "<2s quality responses",
            "categories": {
                "general": len([m for m in self.models.values() if m.category == "general"]),
                "code": len([m for m in self.models.values() if m.category == "code"]),
                "reasoning": len([m for m in self.models.values() if m.category == "reasoning"]),
                "vision": len([m for m in self.models.values() if m.category == "vision"]),
                "audio": len([m for m in self.models.values() if m.category == "audio"]),
                "embedding": len([m for m in self.models.values() if m.category == "embedding"]),
            },
            "v4_engines": {
                "self_learning": self.learning is not None,
                "quantization": self.quantization is not None,
                "distillation": self.distillation is not None,
            },
            "providers": {
                p.value: {"name": c.name, "enabled": c.enabled, "is_local": c.is_local,
                          "models": len(c.models), "base_url": c.base_url}
                for p, c in self.providers.items() if c.enabled
            },
            "models": {
                m.id: {"name": m.name, "provider": m.provider.value, "enabled": m.enabled,
                       "is_local": m.is_local, "category": m.category,
                       "context_window": m.context_window,
                       "cost_input": m.cost_per_1k_input, "cost_output": m.cost_per_1k_output,
                       "requests": m.total_requests,
                       "capabilities": [c.value for c in m.capabilities]}
                for m in self.models.values() if m.enabled
            },
            "products": {k: v.get("description", "") for k, v in self.product_presets.items()},
            "cache": self.cache.stats(),
            "usage_summary": self.usage.get_summary(),
        }

        # Add learning insights if available
        if self.learning:
            status["learning_insights"] = self.learning.get_insights()
        # Add distillation stats if available
        if self.distillation:
            status["distillation"] = self.distillation.get_stats()

        return status

    def list_models(self, provider: str = None, capability: str = None,
                    local_only: bool = False, category: str = None) -> List[Dict]:
        models = list(self.models.values())
        if provider: models = [m for m in models if m.provider.value == provider]
        if capability:
            cap = ModelCapability(capability)
            models = [m for m in models if cap in m.capabilities]
        if local_only: models = [m for m in models if m.is_local]
        if category: models = [m for m in models if m.category == category]
        return [{"id": m.id, "name": m.name, "provider": m.provider.value,
                 "is_local": m.is_local, "category": m.category,
                 "cost": m.cost_per_1k_input + m.cost_per_1k_output,
                 "capabilities": [c.value for c in m.capabilities]} for m in models]


# Singleton
brain = NeuralBrain()
