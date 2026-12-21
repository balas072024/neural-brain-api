"""Per-product routing presets for the Kaashmikhaa apps."""
from typing import Dict

from core.types import ModelCapability, RoutingStrategy


# ═══════════════════════════════════════════════════════
# Product Presets — Every Kaashmikhaa Product
# ═══════════════════════════════════════════════════════

PRODUCT_PRESETS: Dict[str, Dict] = {
    "opswatch": {
        "default_model": "ollama/qwen3:8b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT, ModelCapability.REASONING],
        "max_tokens": 2048, "temperature": 0.3,
        "description": "OpsWatch Unified - Monitoring AI Analyst (Local)",
    },
    "opshiftpro": {
        "default_model": "ollama/qwen3:8b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT],
        "max_tokens": 2048, "temperature": 0.4,
        "description": "OpsShiftPro - L2 Support AI Assistant (Local)",
    },
    "opshiftpro-mobile": {
        "default_model": "ollama/qwen3:4b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT, ModelCapability.FAST],
        "max_tokens": 1024, "temperature": 0.3,
        "description": "OpsShiftPro Mobile - Quick AI responses (Local)",
    },
    "valluvan": {
        "default_model": "ollama/qwen3:8b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT, ModelCapability.REASONING],
        "max_tokens": 4096, "temperature": 0.6,
        "description": "Valluvan Astrologer - Vedic AI predictions (Local)",
    },
    "vault-browser": {
        "default_model": "ollama/qwen3:4b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT, ModelCapability.CHEAP],
        "max_tokens": 1024, "temperature": 0.3,
        "description": "Vault Browser - Privacy AI (100% local, zero data leaves device)",
    },
    "kaasai-agent": {
        "default_model": "ollama/qwen3:8b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT, ModelCapability.CODE],
        "max_tokens": 4096, "temperature": 0.3,
        "description": "KaasAI Agent - Autonomous task execution (Local)",
    },
    "kaasai-ide": {
        "default_model": "ollama/qwen2.5-coder:7b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT, ModelCapability.CODE],
        "max_tokens": 4096, "temperature": 0.3,
        "description": "KaasAI IDE - Multi-agent development (Local)",
    },
    "openclaw": {
        "default_model": "ollama/qwen3:8b",
        "routing_strategy": RoutingStrategy.LOCAL_FIRST,
        "required_capabilities": [ModelCapability.CHAT],
        "max_tokens": 8192, "temperature": 0.7,
        "description": "OpenClaw - Routes to best available local model automatically",
    },
}
