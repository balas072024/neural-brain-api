"""Built-in model catalog and static quality rankings.

This list is a starting point, not the source of truth: it goes stale as
providers ship and retire models. See core/discovery.py for loading what a
provider actually serves, and NEURAL_BRAIN_MODELS_FILE for local overrides."""
from core.types import ModelCapability, ModelConfig, ProviderType


# ═══════════════════════════════════════════════════════
# COMPREHENSIVE 2026 MODEL CATALOG
# Every major LLM organized by category
# ═══════════════════════════════════════════════════════

DEFAULT_MODELS = {

    # ══════════════════════════════════════════════
    # CATEGORY 1: FRONTIER TEXT/REASONING (Cloud)
    # Similar or superior to MiniMax M2.5
    # ══════════════════════════════════════════════

    # ─── Anthropic Claude ───
    "claude-opus-4-6": ModelConfig(
        id="claude-opus-4-6", provider=ProviderType.ANTHROPIC,
        name="Claude Opus 4.6 (Frontier)", context_window=200000, max_output=32000,
        cost_per_1k_input=0.015, cost_per_1k_output=0.075,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING],
        api_key_env="ANTHROPIC_API_KEY", category="general",
    ),
    "claude-sonnet-4-5-20250929": ModelConfig(
        id="claude-sonnet-4-5-20250929", provider=ProviderType.ANTHROPIC,
        name="Claude Sonnet 4.5", context_window=200000, max_output=16000,
        cost_per_1k_input=0.003, cost_per_1k_output=0.015,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING],
        api_key_env="ANTHROPIC_API_KEY", category="general",
    ),
    "claude-haiku-4-5-20251001": ModelConfig(
        id="claude-haiku-4-5-20251001", provider=ProviderType.ANTHROPIC,
        name="Claude Haiku 4.5 (Fast)", context_window=200000, max_output=8192,
        cost_per_1k_input=0.0008, cost_per_1k_output=0.004,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.STREAMING,
                      ModelCapability.FAST, ModelCapability.CHEAP],
        api_key_env="ANTHROPIC_API_KEY", category="general",
    ),

    # ─── OpenAI GPT ───
    "gpt-5.2": ModelConfig(
        id="gpt-5.2", provider=ProviderType.OPENAI,
        name="GPT-5.2 (Frontier)", context_window=400000, max_output=32768,
        cost_per_1k_input=0.00175, cost_per_1k_output=0.014,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.FUNCTION_CALLING,
                      ModelCapability.STREAMING, ModelCapability.LONG_CONTEXT,
                      ModelCapability.REASONING, ModelCapability.OMNI],
        api_key_env="OPENAI_API_KEY", category="general",
    ),
    "gpt-4.1": ModelConfig(
        id="gpt-4.1", provider=ProviderType.OPENAI,
        name="GPT-4.1", context_window=1000000, max_output=32768,
        cost_per_1k_input=0.002, cost_per_1k_output=0.008,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT],
        api_key_env="OPENAI_API_KEY", category="general",
    ),
    "gpt-4o": ModelConfig(
        id="gpt-4o", provider=ProviderType.OPENAI,
        name="GPT-4o (Omni)", context_window=128000, max_output=16384,
        cost_per_1k_input=0.0025, cost_per_1k_output=0.01,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.FUNCTION_CALLING,
                      ModelCapability.STREAMING, ModelCapability.OMNI,
                      ModelCapability.SPEECH_IN, ModelCapability.SPEECH_OUT],
        api_key_env="OPENAI_API_KEY", category="general",
    ),
    "gpt-4o-mini": ModelConfig(
        id="gpt-4o-mini", provider=ProviderType.OPENAI,
        name="GPT-4o Mini (Cheap)", context_window=128000, max_output=16384,
        cost_per_1k_input=0.00015, cost_per_1k_output=0.0006,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.STREAMING,
                      ModelCapability.FAST, ModelCapability.CHEAP, ModelCapability.VISION],
        api_key_env="OPENAI_API_KEY", category="general",
    ),

    # ─── OpenAI Reasoning ───
    "o4-mini": ModelConfig(
        id="o4-mini", provider=ProviderType.OPENAI,
        name="o4-mini (Reasoning)", context_window=200000, max_output=100000,
        cost_per_1k_input=0.0011, cost_per_1k_output=0.0044,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.FUNCTION_CALLING],
        api_key_env="OPENAI_API_KEY", category="reasoning",
    ),
    "o3": ModelConfig(
        id="o3", provider=ProviderType.OPENAI,
        name="o3 (Deep Reasoning)", context_window=200000, max_output=100000,
        cost_per_1k_input=0.01, cost_per_1k_output=0.04,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.VISION],
        api_key_env="OPENAI_API_KEY", category="reasoning",
    ),

    # ─── OpenAI Codex ───
    "gpt-5.2-codex": ModelConfig(
        id="gpt-5.2-codex", provider=ProviderType.OPENAI,
        name="GPT-5.2 Codex (Code)", context_window=200000, max_output=16384,
        cost_per_1k_input=0.002, cost_per_1k_output=0.008,
        capabilities=[ModelCapability.CODE, ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING,
                      ModelCapability.STREAMING],
        api_key_env="OPENAI_API_KEY", category="code",
    ),

    # ─── Google Gemini (Complete Flash + Pro Family) ───
    "gemini-3-flash": ModelConfig(
        id="gemini-3-flash-preview", provider=ProviderType.GOOGLE,
        name="Gemini 3 Flash ⚡ (NEWEST - Pro intelligence at Flash speed)", context_window=1000000, max_output=65536,
        cost_per_1k_input=0.00015, cost_per_1k_output=0.0006,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.VIDEO,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING,
                      ModelCapability.OMNI, ModelCapability.FAST],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),
    "gemini-3.1-pro": ModelConfig(
        id="gemini-3.1-pro-preview", provider=ProviderType.GOOGLE,
        name="Gemini 3.1 Pro (Latest Frontier)", context_window=1000000, max_output=65536,
        cost_per_1k_input=0.00125, cost_per_1k_output=0.005,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.VIDEO,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING,
                      ModelCapability.OMNI],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),
    "gemini-3.0-pro": ModelConfig(
        id="gemini-3.0-pro", provider=ProviderType.GOOGLE,
        name="Gemini 3 Pro (Frontier)", context_window=2000000, max_output=65536,
        cost_per_1k_input=0.00125, cost_per_1k_output=0.005,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.VIDEO,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING,
                      ModelCapability.OMNI, ModelCapability.SPEECH_IN],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),
    "gemini-2.5-pro": ModelConfig(
        id="gemini-2.5-pro", provider=ProviderType.GOOGLE,
        name="Gemini 2.5 Pro", context_window=1000000, max_output=65536,
        cost_per_1k_input=0.00125, cost_per_1k_output=0.01,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.VIDEO,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING, ModelCapability.OMNI],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),
    "gemini-2.5-flash": ModelConfig(
        id="gemini-2.5-flash", provider=ProviderType.GOOGLE,
        name="Gemini 2.5 Flash (Fast+Cheap)", context_window=1000000, max_output=65536,
        cost_per_1k_input=0.000075, cost_per_1k_output=0.0003,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.AUDIO, ModelCapability.VIDEO,
                      ModelCapability.STREAMING, ModelCapability.FAST, ModelCapability.CHEAP,
                      ModelCapability.LONG_CONTEXT, ModelCapability.OMNI],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),
    "gemini-2.5-flash-lite": ModelConfig(
        id="gemini-2.5-flash-lite", provider=ProviderType.GOOGLE,
        name="Gemini 2.5 Flash Lite (Ultra-Cheap)", context_window=1000000, max_output=65536,
        cost_per_1k_input=0.000025, cost_per_1k_output=0.0001,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP, ModelCapability.LONG_CONTEXT],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),
    "gemini-2.5-flash-tts": ModelConfig(
        id="gemini-2.5-flash-tts-preview", provider=ProviderType.GOOGLE,
        name="Gemini 2.5 Flash TTS (Text-to-Speech)", context_window=32000, max_output=8192,
        cost_per_1k_input=0.00015, cost_per_1k_output=0.0006,
        capabilities=[ModelCapability.CHAT, ModelCapability.AUDIO, ModelCapability.SPEECH_OUT,
                      ModelCapability.STREAMING, ModelCapability.FAST],
        api_key_env="GOOGLE_API_KEY", category="audio",
    ),
    "gemini-2.5-flash-native-audio": ModelConfig(
        id="gemini-live-2.5-flash-native-audio", provider=ProviderType.GOOGLE,
        name="Gemini 2.5 Flash Native Audio (Real-time Bidirectional)", context_window=128000, max_output=8192,
        cost_per_1k_input=0.0004, cost_per_1k_output=0.0016,
        capabilities=[ModelCapability.CHAT, ModelCapability.AUDIO, ModelCapability.SPEECH_IN,
                      ModelCapability.SPEECH_OUT, ModelCapability.STREAMING,
                      ModelCapability.FAST, ModelCapability.OMNI],
        api_key_env="GOOGLE_API_KEY", category="audio",
    ),
    "gemini-2.0-flash": ModelConfig(
        id="gemini-2.0-flash", provider=ProviderType.GOOGLE,
        name="Gemini 2.0 Flash (Retiring Mar 2026)", context_window=1000000, max_output=8192,
        cost_per_1k_input=0.0001, cost_per_1k_output=0.0004,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.STREAMING, ModelCapability.FAST, ModelCapability.CHEAP,
                      ModelCapability.LONG_CONTEXT],
        api_key_env="GOOGLE_API_KEY", category="general",
    ),

    # ─── xAI Grok ───
    "grok-4.1": ModelConfig(
        id="grok-4.1", provider=ProviderType.XAI,
        name="Grok 4.1 (Cheapest Frontier)", context_window=2000000, max_output=32768,
        cost_per_1k_input=0.0002, cost_per_1k_output=0.001,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.REASONING,
                      ModelCapability.CHEAP],
        api_key_env="XAI_API_KEY", category="general",
    ),
    "grok-3": ModelConfig(
        id="grok-3", provider=ProviderType.XAI,
        name="Grok 3", context_window=131072, max_output=16384,
        cost_per_1k_input=0.003, cost_per_1k_output=0.015,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.REASONING],
        api_key_env="XAI_API_KEY", category="general",
    ),

    # ─── DeepSeek ───
    "deepseek-v3.2": ModelConfig(
        id="deepseek-v3.2", provider=ProviderType.DEEPSEEK,
        name="DeepSeek V3.2 (MoE, Near-Free)", context_window=128000, max_output=16384,
        cost_per_1k_input=0.00027, cost_per_1k_output=0.0011,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.FUNCTION_CALLING,
                      ModelCapability.STREAMING, ModelCapability.REASONING, ModelCapability.CHEAP],
        api_key_env="DEEPSEEK_API_KEY", category="general",
    ),
    "deepseek-r1": ModelConfig(
        id="deepseek-r1", provider=ProviderType.DEEPSEEK,
        name="DeepSeek R1 (Reasoning)", context_window=128000, max_output=16384,
        cost_per_1k_input=0.00055, cost_per_1k_output=0.0022,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING],
        api_key_env="DEEPSEEK_API_KEY", category="reasoning",
    ),

    # ─── Mistral ───
    "mistral-large-3": ModelConfig(
        id="mistral-large-3", provider=ProviderType.MISTRAL,
        name="Mistral Large 3", context_window=128000, max_output=16384,
        cost_per_1k_input=0.002, cost_per_1k_output=0.006,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING],
        api_key_env="MISTRAL_API_KEY", category="general",
    ),
    "codestral-latest": ModelConfig(
        id="codestral-latest", provider=ProviderType.MISTRAL,
        name="Codestral (Code Specialist)", context_window=256000, max_output=16384,
        cost_per_1k_input=0.0003, cost_per_1k_output=0.0009,
        capabilities=[ModelCapability.CODE, ModelCapability.CHAT, ModelCapability.STREAMING,
                      ModelCapability.FAST],
        api_key_env="MISTRAL_API_KEY", category="code",
    ),

    # ─── MiniMax ───
    "MiniMax-M2.5": ModelConfig(
        id="MiniMax-M2.5", provider=ProviderType.MINIMAX,
        name="MiniMax M2.5 (Standard 50 TPS)", context_window=200000, max_output=131072,
        cost_per_1k_input=0.00015, cost_per_1k_output=0.0012,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT],
        api_key_env="MINIMAX_API_KEY", category="general",
    ),
    "MiniMax-M2.5-Lightning": ModelConfig(
        id="MiniMax-M2.5-Lightning", provider=ProviderType.MINIMAX,
        name="MiniMax M2.5 Lightning (100 TPS)", context_window=200000, max_output=131072,
        cost_per_1k_input=0.0003, cost_per_1k_output=0.0024,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.FAST],
        api_key_env="MINIMAX_API_KEY", category="general",
    ),

    # ─── Groq (Ultra-Fast Inference) ───
    "llama-3.3-70b-versatile": ModelConfig(
        id="llama-3.3-70b-versatile", provider=ProviderType.GROQ,
        name="Llama 3.3 70B via Groq (Ultra-Fast)", context_window=128000, max_output=32768,
        cost_per_1k_input=0.00059, cost_per_1k_output=0.00079,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.STREAMING,
                      ModelCapability.FAST],
        api_key_env="GROQ_API_KEY", category="general",
    ),
    "deepseek-r1-distill-llama-70b": ModelConfig(
        id="deepseek-r1-distill-llama-70b", provider=ProviderType.GROQ,
        name="DeepSeek R1 70B via Groq (Fast Reasoning)", context_window=128000, max_output=16384,
        cost_per_1k_input=0.00075, cost_per_1k_output=0.00099,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.FAST],
        api_key_env="GROQ_API_KEY", category="reasoning",
    ),
    "gemma2-9b-it": ModelConfig(
        id="gemma2-9b-it", provider=ProviderType.GROQ,
        name="Gemma 2 9B via Groq (Free Tier)", context_window=8192, max_output=4096,
        cost_per_1k_input=0.0002, cost_per_1k_output=0.0002,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        api_key_env="GROQ_API_KEY", category="general",
    ),

    # ══════════════════════════════════════════════
    # CATEGORY 2: AUDIO / SPEECH MODELS
    # Best for voice, music, transcription
    # ══════════════════════════════════════════════

    "gpt-4o-audio": ModelConfig(
        id="gpt-4o-audio-preview", provider=ProviderType.OPENAI,
        name="GPT-4o Audio (Voice AI)", context_window=128000, max_output=16384,
        cost_per_1k_input=0.01, cost_per_1k_output=0.02,
        capabilities=[ModelCapability.CHAT, ModelCapability.AUDIO, ModelCapability.SPEECH_IN,
                      ModelCapability.SPEECH_OUT, ModelCapability.OMNI, ModelCapability.STREAMING],
        api_key_env="OPENAI_API_KEY", category="audio",
    ),
    "whisper-large-v3": ModelConfig(
        id="whisper-large-v3", provider=ProviderType.GROQ,
        name="Whisper v3 via Groq (STT, Ultra-Fast)", context_window=0, max_output=0,
        cost_per_1k_input=0.000111, cost_per_1k_output=0.0,
        capabilities=[ModelCapability.AUDIO, ModelCapability.SPEECH_IN, ModelCapability.FAST],
        api_key_env="GROQ_API_KEY", category="audio",
    ),

    # ══════════════════════════════════════════════
    # CATEGORY 3: VIDEO UNDERSTANDING MODELS
    # ══════════════════════════════════════════════

    # Gemini 3 Pro, Gemini 2.5 Pro (already listed above — best for video)
    # They accept video input natively with 1M+ token context

    # ══════════════════════════════════════════════
    # CATEGORY 4: EMBEDDING MODELS
    # ══════════════════════════════════════════════

    "text-embedding-3-small": ModelConfig(
        id="text-embedding-3-small", provider=ProviderType.OPENAI,
        name="OpenAI Embedding Small", context_window=8191, max_output=0,
        cost_per_1k_input=0.00002, cost_per_1k_output=0.0,
        capabilities=[ModelCapability.EMBEDDING, ModelCapability.CHEAP],
        api_key_env="OPENAI_API_KEY", category="embedding",
    ),
    "text-embedding-3-large": ModelConfig(
        id="text-embedding-3-large", provider=ProviderType.OPENAI,
        name="OpenAI Embedding Large", context_window=8191, max_output=0,
        cost_per_1k_input=0.00013, cost_per_1k_output=0.0,
        capabilities=[ModelCapability.EMBEDDING],
        api_key_env="OPENAI_API_KEY", category="embedding",
    ),

    # ══════════════════════════════════════════════
    # CATEGORY 5: LOCAL MODELS (Ollama — FREE)
    # Optimized for maximum efficiency on any hardware
    # Tiered: Tiny (1-3B) → Small (7-8B) → Medium (14B) → Large (27-32B)
    # ══════════════════════════════════════════════

    # ─── TIER 1: ULTRA-LIGHT (1-4B, runs on anything, <3GB VRAM) ───
    "ollama/qwen3:1.7b": ModelConfig(
        id="ollama/qwen3:1.7b", provider=ProviderType.OLLAMA,
        name="Qwen 3 1.7B (Ultra-Light, Hybrid Thinking)", context_window=40960, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/qwen3:4b": ModelConfig(
        id="ollama/qwen3:4b", provider=ProviderType.OLLAMA,
        name="Qwen 3 4B (Light, Beats 7B Models)", context_window=40960, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.FAST, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/phi4-mini": ModelConfig(
        id="ollama/phi4-mini", provider=ProviderType.OLLAMA,
        name="Phi 4 Mini 3.8B (Microsoft, Strong STEM)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.FAST, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/llama3.2:3b": ModelConfig(
        id="ollama/llama3.2:3b", provider=ProviderType.OLLAMA,
        name="Llama 3.2 3B (Meta, Ultra-Fast)", context_window=128000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/llama3.2:1b": ModelConfig(
        id="ollama/llama3.2:1b", provider=ProviderType.OLLAMA,
        name="Llama 3.2 1B (Instant Responses, 700MB)", context_window=128000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/gemma3:4b": ModelConfig(
        id="ollama/gemma3:4b", provider=ProviderType.OLLAMA,
        name="Gemma 3 4B (Google, Vision+Text)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.VISION, ModelCapability.STREAMING,
                      ModelCapability.FAST, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/granite4": ModelConfig(
        id="ollama/granite4", provider=ProviderType.OLLAMA,
        name="IBM Granite 4 3B (Hybrid Mamba, Tool Calling)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.CHEAP, ModelCapability.FAST],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/smollm2:1.7b": ModelConfig(
        id="ollama/smollm2:1.7b", provider=ProviderType.OLLAMA,
        name="SmolLM2 1.7B (HuggingFace, Tiny+Fast)", context_window=8192, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),

    # ─── TIER 2: EFFICIENT (7-8B, sweet spot, 4-5GB VRAM) ───
    "ollama/qwen3:8b": ModelConfig(
        id="ollama/qwen3:8b", provider=ProviderType.OLLAMA,
        name="Qwen 3 8B (Best 8B Model, Hybrid Thinking)", context_window=40960, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/gemma3": ModelConfig(
        id="ollama/gemma3", provider=ProviderType.OLLAMA,
        name="Gemma 3 12B (Google, Vision+Text, Strong)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/llama3.3": ModelConfig(
        id="ollama/llama3.3", provider=ProviderType.OLLAMA,
        name="Llama 3.3 70B (Q4 runs on 48GB)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/mistral": ModelConfig(
        id="ollama/mistral", provider=ProviderType.OLLAMA,
        name="Mistral 7B (Stable Classic, 4GB)", context_window=32000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/phi3:mini": ModelConfig(
        id="ollama/phi3:mini", provider=ProviderType.OLLAMA,
        name="Phi3 Mini 3.8B (Legacy, 2.2GB)", context_window=128000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/qwen2.5": ModelConfig(
        id="ollama/qwen2.5", provider=ProviderType.OLLAMA,
        name="Qwen 2.5 7B (Solid All-Around)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/qwen3": ModelConfig(
        id="ollama/qwen3", provider=ProviderType.OLLAMA,
        name="Qwen 3 8B (Latest, Hybrid Thinking)", context_window=40960, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/llama3": ModelConfig(
        id="ollama/llama3", provider=ProviderType.OLLAMA,
        name="Llama 3 8B (Meta Foundation)", context_window=8192, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING,
                      ModelCapability.CHEAP, ModelCapability.FAST],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),

    # ─── TIER 3: MEDIUM (14B, great quality, 8GB VRAM) ───
    "ollama/phi4": ModelConfig(
        id="ollama/phi4", provider=ProviderType.OLLAMA,
        name="Phi 4 14B (Microsoft, Excellent Reasoning)", context_window=200000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/qwen3:14b": ModelConfig(
        id="ollama/qwen3:14b", provider=ProviderType.OLLAMA,
        name="Qwen 3 14B (Near-Frontier Local Quality)", context_window=40960, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/deepseek-r1:14b": ModelConfig(
        id="ollama/deepseek-r1:14b", provider=ProviderType.OLLAMA,
        name="DeepSeek R1 14B (Strong Reasoning, 8GB)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="reasoning",
    ),

    # ─── TIER 4: LARGE (27-32B, top local quality, 16-20GB VRAM) ───
    "ollama/gemma3:27b": ModelConfig(
        id="ollama/gemma3:27b", provider=ProviderType.OLLAMA,
        name="Gemma 3 27B (Google, Near-GPT-4 Quality)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.REASONING, ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/qwen3:32b": ModelConfig(
        id="ollama/qwen3:32b", provider=ProviderType.OLLAMA,
        name="Qwen 3 32B (Best Open Model, Frontier-Class)", context_window=40960, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/qwen2.5-coder:32b": ModelConfig(
        id="ollama/qwen2.5-coder:32b", provider=ProviderType.OLLAMA,
        name="Qwen 2.5 Coder 32B (Best Local Coding)", context_window=131072, max_output=8192,
        capabilities=[ModelCapability.CODE, ModelCapability.CHAT, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),
    "ollama/deepseek-r1:32b": ModelConfig(
        id="ollama/deepseek-r1:32b", provider=ProviderType.OLLAMA,
        name="DeepSeek R1 32B (Best Local Reasoning)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="reasoning",
    ),
    "ollama/glm-4.7-flash": ModelConfig(
        id="ollama/glm-4.7-flash", provider=ProviderType.OLLAMA,
        name="GLM-4.7-Flash (30B MoE, Best-in-30B-class)", context_window=200000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),

    # ─── Code Specialists (Local) ───
    "ollama/qwen2.5-coder:7b": ModelConfig(
        id="ollama/qwen2.5-coder:7b", provider=ProviderType.OLLAMA,
        name="Qwen 2.5 Coder 7B (Efficient Code)", context_window=131072, max_output=8192,
        capabilities=[ModelCapability.CODE, ModelCapability.CHAT, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),
    "ollama/qwen2.5-coder:14b": ModelConfig(
        id="ollama/qwen2.5-coder:14b", provider=ProviderType.OLLAMA,
        name="Qwen 2.5 Coder 14B (Strong Code)", context_window=131072, max_output=8192,
        capabilities=[ModelCapability.CODE, ModelCapability.CHAT, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),
    "ollama/devstral": ModelConfig(
        id="ollama/devstral", provider=ProviderType.OLLAMA,
        name="Devstral 24B (Mistral, SWE Agent)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CODE, ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),
    "ollama/deepseek-coder-v2": ModelConfig(
        id="ollama/deepseek-coder-v2", provider=ProviderType.OLLAMA,
        name="DeepSeek Coder V2 16B (MoE)", context_window=128000, max_output=4096,
        capabilities=[ModelCapability.CODE, ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),
    "ollama/starcoder2:7b": ModelConfig(
        id="ollama/starcoder2:7b", provider=ProviderType.OLLAMA,
        name="StarCoder2 7B (BigCode, 600+ Languages)", context_window=16384, max_output=4096,
        capabilities=[ModelCapability.CODE, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),

    # ─── Reasoning Specialists (Local) ───
    "ollama/deepseek-r1:8b": ModelConfig(
        id="ollama/deepseek-r1:8b", provider=ProviderType.OLLAMA,
        name="DeepSeek R1 8B (Efficient Reasoning)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="reasoning",
    ),
    "ollama/deepseek-r1:1.5b": ModelConfig(
        id="ollama/deepseek-r1:1.5b", provider=ProviderType.OLLAMA,
        name="DeepSeek R1 1.5B (Tiny Reasoner, 1GB)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.FAST, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="reasoning",
    ),
    "ollama/phi4-reasoning": ModelConfig(
        id="ollama/phi4-reasoning", provider=ProviderType.OLLAMA,
        name="Phi 4 Reasoning 14B (Microsoft)", context_window=200000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.REASONING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="reasoning",
    ),

    # ─── Vision/Multimodal (Local) ───
    "ollama/llama4:scout": ModelConfig(
        id="ollama/llama4:scout", provider=ProviderType.OLLAMA,
        name="Llama 4 Scout (Vision+Text, 512K Context)", context_window=512000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.CODE, ModelCapability.VISION,
                      ModelCapability.STREAMING, ModelCapability.LONG_CONTEXT, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="vision",
    ),
    "ollama/qwen3-vl": ModelConfig(
        id="ollama/qwen3-vl", provider=ProviderType.OLLAMA,
        name="Qwen3-VL 8B (Best Open VLM, Vision+Video)", context_window=256000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.VISION, ModelCapability.VIDEO,
                      ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.LONG_CONTEXT, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="vision",
    ),
    "ollama/mistral-small3.1": ModelConfig(
        id="ollama/mistral-small3.1", provider=ProviderType.OLLAMA,
        name="Mistral Small 3.1 24B (Vision+Text, Strong)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.VISION, ModelCapability.FUNCTION_CALLING,
                      ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="vision",
    ),
    "ollama/llava": ModelConfig(
        id="ollama/llava", provider=ProviderType.OLLAMA,
        name="LLaVA 1.6 7B (Lightweight Vision)", context_window=4096, max_output=2048,
        capabilities=[ModelCapability.CHAT, ModelCapability.VISION, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="vision",
    ),
    "ollama/llama3.2-vision": ModelConfig(
        id="ollama/llama3.2-vision", provider=ProviderType.OLLAMA,
        name="Llama 3.2 Vision 11B (Meta, Efficient VLM)", context_window=128000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.VISION, ModelCapability.STREAMING,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="vision",
    ),

    # ─── Omni/Audio (Local) ───
    "ollama/minicpm-o": ModelConfig(
        id="ollama/minicpm-o", provider=ProviderType.OLLAMA,
        name="MiniCPM-o 2.6 (Omni: Vision+Audio+Speech)", context_window=32000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.VISION, ModelCapability.AUDIO,
                      ModelCapability.SPEECH_IN, ModelCapability.SPEECH_OUT,
                      ModelCapability.OMNI, ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="audio",
    ),

    # ─── Specialist Models (Local) ───
    "ollama/glm-ocr": ModelConfig(
        id="ollama/glm-ocr", provider=ProviderType.OLLAMA,
        name="GLM-OCR 0.9B (#1 Document OCR)", context_window=8192, max_output=8192,
        capabilities=[ModelCapability.VISION, ModelCapability.STREAMING, ModelCapability.FAST,
                      ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="vision",
    ),
    "ollama/translategemma": ModelConfig(
        id="ollama/translategemma", provider=ProviderType.OLLAMA,
        name="TranslateGemma 4B (55 Languages)", context_window=128000, max_output=8192,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="general",
    ),
    "ollama/functiongemma": ModelConfig(
        id="ollama/functiongemma", provider=ProviderType.OLLAMA,
        name="FunctionGemma 270M (Ultra-Tiny Tool Calling)", context_window=8192, max_output=2048,
        capabilities=[ModelCapability.FUNCTION_CALLING, ModelCapability.STREAMING,
                      ModelCapability.FAST, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="code",
    ),

    # ─── Embedding Models (Local) ───
    "ollama/qwen3-embedding": ModelConfig(
        id="ollama/qwen3-embedding", provider=ProviderType.OLLAMA,
        name="Qwen3-Embedding 0.6B (#1 MTEB Multilingual)", context_window=32000, max_output=0,
        capabilities=[ModelCapability.EMBEDDING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="embedding",
    ),
    "ollama/nomic-embed-text": ModelConfig(
        id="ollama/nomic-embed-text", provider=ProviderType.OLLAMA,
        name="Nomic Embed Text 137M (Fast Embeddings)", context_window=8192, max_output=0,
        capabilities=[ModelCapability.EMBEDDING, ModelCapability.FAST, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="embedding",
    ),
    "ollama/mxbai-embed-large": ModelConfig(
        id="ollama/mxbai-embed-large", provider=ProviderType.OLLAMA,
        name="MxBAI Embed Large 335M (High Quality Embeddings)", context_window=512, max_output=0,
        capabilities=[ModelCapability.EMBEDDING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:11434", category="embedding",
    ),

    # ─── LM Studio ───
    "lm-studio/default": ModelConfig(
        id="lm-studio/default", provider=ProviderType.LM_STUDIO,
        name="LM Studio Model", context_window=32000, max_output=4096,
        capabilities=[ModelCapability.CHAT, ModelCapability.STREAMING, ModelCapability.CHEAP],
        is_local=True, endpoint="http://localhost:1234/v1", category="general",
    ),
}


# ═══════════════════════════════════════════════════════
# Quality Ranking — used by BEST_QUALITY router
# ═══════════════════════════════════════════════════════

QUALITY_RANKING = [
    "claude-opus-4-6",           # 1. Best overall reasoning
    "gemini-3.1-pro",            # 2. Latest Gemini frontier
    "gemini-3.0-pro",            # 3. Best multimodal + 2M context
    "gpt-5.2",                   # 4. Best omni-modal
    "gemini-3-flash",            # 5. Pro intelligence at Flash speed
    "grok-4.1",                  # 6. Cheapest frontier
    "o3",                        # 7. Deepest reasoning
    "claude-sonnet-4-5-20250929",# 8. Great balance
    "gemini-2.5-pro",            # 9. Strong multimodal
    "gpt-4.1",                   # 10. 1M context
    "deepseek-v3.2",             # 11. Best value reasoning
    "mistral-large-3",           # 12. Good European option
    "MiniMax-M2.5",              # 13. Great value
    "MiniMax-M2.5-Lightning",    # 14. Fast inference
    "gpt-4o",                    # 15. Proven omni-modal
    "deepseek-r1",               # 16. Open reasoning
    "llama-3.3-70b-versatile",   # 17. Fast via Groq
    "claude-haiku-4-5-20251001", # 18. Fast Anthropic
    "gemini-2.5-flash",          # 19. Best value Flash
    "gpt-4o-mini",               # 20. Cheapest OpenAI
    "gemini-2.5-flash-lite",     # 21. Ultra-cheap Google
    "gemini-2.0-flash",          # 22. Legacy
]


# ═══════════════════════════════════════════════════════
# Local Quality Ranking — used by LOCAL_FIRST router
# Best-to-good ordering for local Ollama models
# ═══════════════════════════════════════════════════════

LOCAL_QUALITY_RANKING = [
    # Tier 4: Large — best quality available locally
    "ollama/qwen3:32b",         # 1. Best open model overall
    "ollama/gemma3:27b",        # 2. Near-GPT-4 quality, vision
    "ollama/deepseek-r1:32b",   # 3. Best local reasoning
    "ollama/qwen2.5-coder:32b", # 4. Best local coding
    "ollama/glm-4.7-flash",     # 5. 30B MoE, great efficiency
    "ollama/devstral",          # 6. 24B SWE agent
    "ollama/mistral-small3.1",  # 7. 24B vision+text

    # Tier 3: Medium — great quality, fits 8GB VRAM
    "ollama/qwen3:14b",         # 8. Near-frontier quality
    "ollama/phi4",              # 9. Excellent reasoning
    "ollama/deepseek-r1:14b",   # 10. Strong reasoning
    "ollama/qwen2.5-coder:14b", # 11. Strong coding
    "ollama/phi4-reasoning",    # 12. Dedicated reasoner

    # Tier 2: Efficient — sweet spot, runs on 4GB VRAM
    "ollama/qwen3:8b",          # 13. Best 8B model
    "ollama/gemma3",            # 14. Google 12B, vision
    "ollama/qwen3",             # 15. Qwen3 default
    "ollama/qwen2.5",           # 16. Solid all-around
    "ollama/deepseek-r1:8b",    # 17. Efficient reasoning
    "ollama/qwen2.5-coder:7b",  # 18. Efficient coding
    "ollama/llama3.3",          # 19. Meta 70B (if hardware allows)

    # Tier 1: Ultra-light — instant responses, any hardware
    "ollama/qwen3:4b",          # 20. Beats 7B models
    "ollama/phi4-mini",         # 21. Strong STEM at 3.8B
    "ollama/gemma3:4b",         # 22. Vision at 4B
    "ollama/llama3.2:3b",       # 23. Ultra-fast
    "ollama/granite4",          # 24. Tool calling at 3B
    "ollama/qwen3:1.7b",        # 25. Ultra-light
    "ollama/llama3.2:1b",       # 26. Instant, 700MB
    "ollama/smollm2:1.7b",      # 27. Tiny+fast
]
