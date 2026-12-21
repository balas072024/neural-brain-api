"""Shared data types: providers, capabilities, requests and responses."""
from enum import Enum
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ═══════════════════════════════════════════════════════
# Provider & Model Registry
# ═══════════════════════════════════════════════════════

class ProviderType(Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"
    OLLAMA = "ollama"
    LM_STUDIO = "lm_studio"
    VLLM = "vllm"
    HUGGINGFACE = "huggingface"
    OPENROUTER = "openrouter"
    GROQ = "groq"
    TOGETHER = "together"
    MISTRAL = "mistral"
    XAI = "xai"
    DEEPSEEK = "deepseek"
    MINIMAX = "minimax"
    CUSTOM = "custom"


class ModelCapability(Enum):
    CHAT = "chat"
    CODE = "code"
    VISION = "vision"
    AUDIO = "audio"
    VIDEO = "video"
    FUNCTION_CALLING = "function_calling"
    STREAMING = "streaming"
    EMBEDDING = "embedding"
    LONG_CONTEXT = "long_context"
    REASONING = "reasoning"
    FAST = "fast"
    CHEAP = "cheap"
    OMNI = "omni"          # Multi-modal: text+image+audio+video
    SPEECH_IN = "speech_in"   # Can accept audio input
    SPEECH_OUT = "speech_out" # Can generate speech output


class RoutingStrategy(Enum):
    CHEAPEST = "cheapest"
    FASTEST = "fastest"
    BEST_QUALITY = "best_quality"
    ROUND_ROBIN = "round_robin"
    FALLBACK = "fallback"
    CAPABILITY = "capability"
    LOCAL_FIRST = "local_first"
    CUSTOM = "custom"


@dataclass
class ModelConfig:
    id: str
    provider: ProviderType
    name: str
    context_window: int = 128000
    max_output: int = 4096
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    capabilities: List[ModelCapability] = field(default_factory=list)
    is_local: bool = False
    endpoint: str = ""
    api_key_env: str = ""
    enabled: bool = True
    avg_latency_ms: float = 0.0
    success_rate: float = 100.0
    total_requests: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    category: str = "general"  # general, code, vision, audio, reasoning, embedding
    upstream_id: str = ""      # the provider's own name for the model, when it differs from id
    price_known: bool = True   # False for discovered models whose price nobody published


@dataclass
class ProviderConfig:
    type: ProviderType
    name: str
    base_url: str
    api_key: str = ""
    api_key_env: str = ""
    models: List[ModelConfig] = field(default_factory=list)
    enabled: bool = True
    is_local: bool = False
    max_retries: int = 3
    timeout_seconds: int = 120
    rate_limit_rpm: int = 60
    headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class CompletionRequest:
    messages: List[Dict[str, str]]
    model: str = ""
    provider: str = ""
    system: str = ""
    temperature: float = 0.7
    max_tokens: int = 4096
    top_p: float = 1.0
    stop: List[str] = field(default_factory=list)
    stream: bool = False
    tools: List[Dict] = field(default_factory=list)
    tool_choice: Any = "auto"   # "auto" | "none" | "required" | {"type": "function", ...}
    response_format: Optional[Dict] = None
    # Reasoning ("thinking") for models that have it. None = the model's own default,
    # False = answer directly (much faster), True = think first.
    think: Optional[bool] = None
    routing_strategy: RoutingStrategy = RoutingStrategy.LOCAL_FIRST
    required_capabilities: List[ModelCapability] = field(default_factory=list)
    max_cost_per_request: float = 0.0
    product: str = ""
    request_id: str = ""
    user_id: str = ""
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class CompletionResponse:
    id: str
    content: str
    model: str
    provider: str
    usage: Dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    tool_calls: List[Dict] = field(default_factory=list)
    cached: bool = False
    request_id: str = ""
    reasoning: str = ""        # the model's thinking, when it produced any
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class StreamResult:
    """Filled in while a stream runs, so the caller can report what happened.

    ``model`` and ``provider`` are set before the first chunk is yielded; the
    rest is final once the generator is exhausted."""
    model: str = ""
    provider: str = ""
    request_id: str = ""
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: str = "stop"
    cost: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float = 0.0          # time to first token
    tool_calls: List[Dict] = field(default_factory=list)   # complete calls, OpenAI shape
    models_tried: List[str] = field(default_factory=list)


@dataclass
class EmbeddingRequest:
    texts: List[str]
    model: str = ""
    provider: str = ""
    dimensions: int = 0
    product: str = ""


@dataclass
class EmbeddingResponse:
    embeddings: List[List[float]]
    model: str
    provider: str
    usage: Dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    dimensions: int = 0
