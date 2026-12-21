# 🧠 Neural Brain API

**Unified LLM Gateway & Smart Router — 84+ models, 15 providers, one API.**

Drop-in OpenAI-compatible API that routes your requests to the best model for the job. Local-first, cost-aware, with built-in ensemble orchestration.

```
POST /api/v1/chat/completions  ←  same as OpenAI
```

Neural Brain handles the rest: provider failover, cost optimization, specialist routing, caching, and usage tracking.

---

## Why Neural Brain?

| Problem | Neural Brain Solution |
|---|---|
| Locked into one provider | 15 providers, automatic failover |
| Paying too much | Cost-aware routing, local model priority |
| Wrong model for the task | Ensemble engine classifies query → routes to specialist |
| No visibility into costs | Per-request cost tracking, per-product usage dashboards |
| Complex multi-provider setup | One config, one endpoint, all providers |

## Quick Start

```bash
# Clone
git clone https://github.com/balas072024/neural-brain-api.git
cd neural-brain-api

# Install
pip install -r requirements.txt

# Configure (add your API keys)
cp .env.example .env

# Run
python -m uvicorn api.main:app --host 127.0.0.1 --port 8200
```

That's it. Hit `http://localhost:8200/api/v1/chat/completions` with any OpenAI-compatible client.

### Zero-Config Local Mode

No API keys? No problem. Install [Ollama](https://ollama.com), pull a model, and Neural Brain auto-discovers it:

```bash
ollama pull phi4
python -m uvicorn api.main:app --port 8200
# Neural Brain auto-detects local models — no config needed
```

---

## Features

### 🔀 Smart Routing

Route requests by strategy:

```python
import requests

# Cheapest available model
requests.post("http://localhost:8200/api/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "Hello"}],
    "routing_strategy": "cheapest"
})

# Best quality (ranked by benchmark performance)
requests.post("http://localhost:8200/api/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "Analyze this architecture..."}],
    "routing_strategy": "best_quality"
})

# Fastest response time
requests.post("http://localhost:8200/api/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "Quick question"}],
    "routing_strategy": "fastest"
})
```

**Available strategies:** `cheapest`, `fastest`, `best_quality`, `round_robin`, `fallback`, `capability`

### 🎯 Ensemble Engine

Multi-model orchestration that classifies your query and routes to the right specialist:

```python
# Ensemble auto-routes: code → code model, reasoning → reasoning model
requests.post("http://localhost:8200/api/v1/chat/completions", json={
    "model": "ensemble/smart",
    "messages": [{"role": "user", "content": "Write a Python FastAPI endpoint"}]
})
# → Routes to code specialist (Qwen Coder, Codestral, etc.)

# Consensus mode: multiple models answer, judge picks best
requests.post("http://localhost:8200/api/v1/chat/completions", json={
    "model": "ensemble/consensus",
    "messages": [{"role": "user", "content": "Should I use PostgreSQL or MongoDB?"}]
})
```

**Ensemble modes:**
| Mode | What it does | Best for |
|---|---|---|
| `smart` | Classify → route to specialist | Default, fast |
| `consensus` | 2 models answer → judge picks best | Important decisions |
| `chain` | Specialist answers → refiner improves | Quality-critical tasks |
| `fastest` | Smallest available model | Latency-sensitive |
| `strongest` | Largest available model | Complex reasoning |

**Query classification:** The engine detects code, reasoning, math, vision, translation, OCR, creative, and general queries — each routed to purpose-built models.

### 📦 Product Presets

Register your apps with pre-configured routing:

```python
# Register a product
requests.post("http://localhost:8200/api/products", json={
    "product_name": "my-chatbot",
    "default_model": "claude-sonnet-4-5-20250929",
    "routing_strategy": "fallback",
    "required_capabilities": ["chat", "function_calling"],
    "max_tokens": 2048,
    "temperature": 0.4
})

# Use it — automatically applies all presets
requests.post("http://localhost:8200/api/v1/chat/completions", json={
    "messages": [{"role": "user", "content": "Help me debug this"}],
    "product": "my-chatbot"
})
```

### 💰 Usage Tracking

Per-request cost calculation, per-model and per-product breakdowns:

```bash
# Overall usage
GET /api/usage

# Per-product usage
GET /api/usage/my-chatbot

# Cache hit rates
GET /api/cache/stats
```

### 🔌 Provider Support

| Provider | Models | Type | Key Required |
|---|---|---|---|
| **Ollama** | 20+ local models | Local | No |
| **LM Studio** | Any GGUF model | Local | No |
| **Anthropic** | Claude Opus/Sonnet/Haiku | Cloud | Yes |
| **OpenAI** | GPT-5.2, GPT-4o, o3/o4 | Cloud | Yes |
| **Google** | Gemini 3, 2.5 Pro/Flash | Cloud | Yes |
| **Groq** | Llama, DeepSeek (ultra-fast) | Cloud | Yes |
| **DeepSeek** | V3.2, R1 | Cloud | Yes |
| **Mistral** | Large 3, Codestral | Cloud | Yes |
| **xAI** | Grok 4.1, Grok 3 | Cloud | Yes |
| **MiniMax** | M2.5, M2.5 Lightning | Cloud | Yes |
| **OpenRouter** | 100+ models | Cloud | Yes |
| **Together** | Open-source models | Cloud | Yes |
| **HuggingFace** | Inference API | Cloud | Yes |
| **vLLM** | Self-hosted | Local | No |
| **Custom** | Any OpenAI-compatible | Either | Varies |

### Model Categories

Neural Brain organizes 84+ models into 6 categories:

- **General** — Chat, instruction following, general tasks
- **Code** — Code generation, debugging, review
- **Reasoning** — Complex analysis, math, logic
- **Vision** — Image understanding, OCR, diagrams
- **Audio** — Speech-to-text, text-to-speech, voice
- **Embedding** — Vector embeddings for search/RAG

---

## API Reference

### Chat Completion (OpenAI-compatible)

```
POST /api/v1/chat/completions
```

```json
{
  "messages": [{"role": "user", "content": "Hello"}],
  "model": "claude-sonnet-4-5-20250929",
  "temperature": 0.7,
  "max_tokens": 4096,
  "stream": false,
  "routing_strategy": "fallback",
  "required_capabilities": ["chat", "code"],
  "product": "my-app",
  "max_cost_per_request": 0.05
}
```

### Ensemble

```
POST /api/v1/ensemble
```

```json
{
  "messages": [{"role": "user", "content": "Explain quantum computing"}],
  "mode": "consensus",
  "verify": true
}
```

### Embeddings

```
POST /api/v1/embeddings
```

```json
{
  "texts": ["Hello world", "Neural Brain is cool"],
  "model": "text-embedding-3-small"
}
```

### Management

```
GET  /health                          # Health check
GET  /api/status                      # Full system status
GET  /api/models                      # List all models
GET  /api/models?category=code        # Filter by category
GET  /api/models?local_only=true      # Local models only
GET  /api/providers                   # List providers
POST /api/providers                   # Configure provider
POST /api/providers/ollama/discover   # Auto-discover Ollama models
GET  /api/products                    # List product presets
POST /api/products                    # Register product
GET  /api/usage                       # Usage summary
GET  /api/cache/stats                 # Cache statistics
WS   /ws                              # WebSocket chat
```

---

## Security

Neural Brain holds your provider keys and can pull models, so it is closed by default.

| Setup | Who can call it |
|---|---|
| No keys set (default) | Only direct connections from the same machine. Requests that arrive through a tunnel or reverse proxy are refused. |
| `NEURAL_BRAIN_API_KEYS` set | Anyone with a key: `Authorization: Bearer <key>` (works with the OpenAI SDK's `api_key`) or `x-api-key`. |
| `NEURAL_BRAIN_ADMIN_KEY` set | Required for anything that changes state. |

Two roles:

- **client**: read endpoints, chat completions, ensemble, embeddings, feedback.
- **admin**: everything that changes state - providers, models, products, cache clear, learning save/reset, model pulls, distillation jobs.

Any new non-GET endpoint is admin-only until it is added to `CLIENT_WRITE_PATHS` in `api/security.py`.

Keyless local mode also refuses browser-borne requests: pages from other sites calling `localhost` (CSRF, cross-site WebSocket) and DNS-rebinding hostnames. curl, SDKs and local apps are unaffected. To let a browser app on another origin use it without keys, list that origin in `NEURAL_BRAIN_CORS_ORIGINS`.

```bash
# Serve your network
python -c "import secrets; print(secrets.token_urlsafe(32))"   # make a key
export NEURAL_BRAIN_API_KEYS=<client-key>
export NEURAL_BRAIN_ADMIN_KEY=<admin-key>
python -m uvicorn api.main:app --host 0.0.0.0 --port 8200
```

Other defaults: CORS allows localhost origins only (`NEURAL_BRAIN_CORS_ORIGINS` to change), prompt text is not logged (`NEURAL_BRAIN_LOG_PROMPTS=true` to enable at DEBUG), and `/health` is the only public route.

## Caching

Exact-match cache keyed on everything that can change the answer: messages, system, model, provider, product, routing strategy, tools, `response_format`, stop, temperature, `top_p`, `max_tokens`. Only `temperature=0` requests are cached; set `NEURAL_BRAIN_CACHE_SAMPLED=true` to also cache sampled requests. Cache hits report `cached: true` and zero cost.

## Streaming

`"stream": true` returns OpenAI-style `chat.completion.chunk` events: content deltas, a final chunk with `finish_reason`, then one chunk with `usage`, `cost_usd`, `ttft_ms` and `request_id`, then `[DONE]`.

- Streams get the same routing, rate limits, usage tracking and learning as normal requests.
- If a model fails before sending anything, the next candidate takes over. Once text has been sent, a failure is reported as an `error` event instead - switching models mid-answer would splice two answers together.
- `ensemble/smart`, `ensemble/fastest` and `ensemble/strongest` stream token by token. `ensemble/consensus` and `ensemble/chain` need complete answers first, so they arrive as one chunk.
- Streams are not cached. Tool calls stream as OpenAI-style `tool_calls` deltas. Gemini streams natively.

## Chat and voice screen

Open `http://localhost:8200/` for a chat screen served by the gateway itself: no install, no build step, nothing loaded from other sites.

- **Chat**: streams answers, lets you pick any model that is actually usable right now (installed locally, or behind a provider key you set), and shows which model answered, whether it ran on this machine, tokens, cost and time. "Good answer / Poor answer" feeds the router.
- **Voice**: tap the kolam and talk. Your speech is transcribed, the model answers, and the reply is spoken sentence by sentence while it is still being written. Tap again to interrupt. With "Keep listening after each reply" on, it is a hands-free conversation and you can talk over it.
- From another device, open it over https and enter your access key under Settings. Browsers only allow the microphone on `localhost` or https.

Voice uses whichever speech backends are configured:

| Backend | Set | Listens | Speaks |
|---|---|---|---|
| Local server (any OpenAI-compatible one) | `NEURAL_BRAIN_STT_URL`, `NEURAL_BRAIN_TTS_URL` | yes | yes |
| Groq | `GROQ_API_KEY` | yes | if `NEURAL_BRAIN_GROQ_TTS_MODEL` is set |
| OpenAI | `OPENAI_API_KEY` | yes | yes |
| Sarvam | `SARVAM_API_KEY` | yes | yes |

Local goes first, then cloud; if one fails the next is tried. Tamil and other Indian languages go to Sarvam first when its key is set. With no backend at all, the screen uses the browser's built-in speech recognition and voice.

### Fully local listening with whisper.cpp

If you have [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (`brew install whisper-cpp`), its server can stand in for a cloud speech-to-text service. Nothing you say leaves the machine.

```bash
# 1. start whisper.cpp's server on the path Neural Brain calls
whisper-server -m models/ggml-large-v3-turbo.bin -l auto \
    --host 127.0.0.1 --port 8178 \
    --inference-path /v1/audio/transcriptions --convert --tmp-dir /tmp

# 2. tell Neural Brain where it is (in .env)
NEURAL_BRAIN_STT_URL=http://127.0.0.1:8178/v1
```

- `--inference-path` puts the server on the OpenAI-style path.
- `--convert` lets it accept what browsers record (WebM, MP4); it needs `ffmpeg` installed.
- `-l auto` detects the language. Without it the server assumes English.
- Use a multilingual model (no `.en` in the name) for Tamil and other languages; `large-v3-turbo` is the accurate choice, `small` the quick one.

The same thing is available to your own apps, in OpenAI's shape:

```bash
curl http://localhost:8200/api/v1/audio/transcriptions -F file=@question.webm -F language=ta
curl http://localhost:8200/api/v1/audio/speech -H "Content-Type: application/json" \
     -d '{"input": "வணக்கம்"}' --output reply.mp3
```

`GET /api/v1/audio/capabilities` lists what is configured. Conversations on the screen are kept in memory only and are gone when the page reloads.

## Thinking models

Models such as qwen3 and deepseek-r1 "think" before they answer, which costs time and tokens.

- Send `"think": false` (or OpenAI's `"reasoning_effort": "none"`) to get the answer directly. On a simple question this took qwen3:14b from about 2.5 s to 0.3 s.
- Leave it out and the model decides. If it then spends its whole `max_tokens` budget on thinking and never reaches the answer, the gateway asks once more with thinking off instead of returning nothing.
- When a model did think, its reasoning comes back as `reasoning_content` on the message.
- Voice mode always sends `think: false`, so replies start at once.

## Checking a running gateway

```bash
python scripts/smoke_test.py                         # against http://127.0.0.1:8200
python scripts/smoke_test.py --model ollama/qwen3:14b --audio clip.webm --expect "some words"
python scripts/smoke_test.py --url https://brain.example.com --key YOUR_KEY
```

Sends real requests to your real models and prints PASS, FAIL or SKIP for each: answers, cache, streaming, tool calls, ensemble, feedback, usage, access control, the chat screen and speech. Standard library only, so it runs anywhere Python does.

## Tool calling

Send tools the OpenAI way (`tools`, `tool_choice`, then `role: "tool"` results) and get `tool_calls` back in the OpenAI shape, whichever provider answers. Neural Brain translates for Anthropic and Ollama. Bare `{name, description, parameters}` and Anthropic-style `input_schema` definitions are accepted too.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8200/api/v1", api_key="your-access-key")  # with no keys configured, any placeholder works locally
resp = client.chat.completions.create(
    model="ollama/qwen3:8b",
    messages=[{"role": "user", "content": "Weather in Abu Dhabi?"}],
    tools=[{"type": "function", "function": {
        "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
)
print(resp.choices[0].message.tool_calls)
```

Gemini models do not take tools through this gateway yet; a tool request skips them and goes to the next model. With an `ensemble/*` model and tools, the ensemble picks the specialist and that one model handles the whole tool conversation.

## Keeping the model list current

The built-in catalog is a snapshot and goes stale. Two ways to correct it without touching code:

- **Sync from the provider** (admin): `POST /api/providers/{provider}/sync` asks the provider what it serves now, adds models the catalog lacks, and lists catalog entries the provider no longer offers. Add `?disable_missing=true` to switch those off. Set `NEURAL_BRAIN_SYNC_MODELS=true` to run this for every configured provider at startup.
- **Local override file**: copy `models.example.json` to `models.json` to add models, correct prices or disable entries.

Synced models have a price only when the provider publishes one (OpenRouter does). The rest are marked `price_known: false`, so `cheapest` routing and cost caps never mistake "unknown" for "free".

## How the router learns

Routing weight per model and query type = success rate (30%) + quality (30%) + latency (20%) + user feedback (20%). Quality comes only from evidence:

1. **Structural checks** catch failures: empty output, runaway repetition, invalid JSON when JSON was requested, Python that does not parse, truncated answers. Passing these earns nothing - it is not proof of a good answer.
2. **Feedback**: every completion returns a `request_id`; post it to `/api/v1/learning/feedback` with `positive: true|false`.
3. **Optional judge**: set `NEURAL_BRAIN_JUDGE_MODEL` and `NEURAL_BRAIN_JUDGE_SAMPLE_RATE` to have a model grade a sample of answers in the background. Use a local judge to keep prompts on your machine.

Speed is scored once, under latency. It is not counted as quality.

## Configuration

Copy `.env.example` to `.env` and add keys for providers you want:

```bash
# Local (always works, no key needed)
OLLAMA_URL=http://localhost:11434

# Add any cloud providers you want
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...
GROQ_API_KEY=gsk_...
```

You only need keys for providers you want to use. Local models (Ollama, LM Studio) work without any configuration.

---

## Architecture

```
┌─────────────────────────────────────────────┐
│              Your Application                │
│         (any OpenAI-compatible client)       │
└──────────────────┬──────────────────────────┘
                   │
         POST /api/v1/chat/completions
                   │
┌──────────────────▼──────────────────────────┐
│            Neural Brain API                  │
│  ┌─────────┐ ┌──────────┐ ┌──────────────┐  │
│  │  Cache   │ │  Router  │ │   Ensemble   │  │
│  │         │ │          │ │   Engine     │  │
│  │ SHA-256 │ │ Strategy │ │ Classify →   │  │
│  │ TTL 1hr │ │ Selector │ │ Route →      │  │
│  │         │ │          │ │ (Verify)     │  │
│  └─────────┘ └──────────┘ └──────────────┘  │
│  ┌──────────────────────────────────────┐    │
│  │          Usage Tracker               │    │
│  │   Per-request cost · Per-product     │    │
│  │   Per-model · Per-provider           │    │
│  └──────────────────────────────────────┘    │
└──────────────────┬──────────────────────────┘
                   │
    ┌──────────────┼──────────────┐
    │              │              │
┌───▼───┐   ┌─────▼─────┐  ┌────▼────┐
│ Local │   │   Cloud   │  │  Cloud  │
│Ollama │   │ Anthropic │  │  OpenAI │  ... (15 providers)
│LMStudio│  │  Google   │  │  Groq   │
└───────┘   └───────────┘  └─────────┘
```

---

## Use with OpenClaw / LiteLLM / Any Client

Neural Brain is OpenAI-compatible. Point any client at it:

```python
# OpenAI Python SDK
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8200/api/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="ensemble/smart",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

```bash
# cURL
curl http://localhost:8200/api/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "ensemble/smart", "messages": [{"role": "user", "content": "Hello"}]}'
```

---

## Roadmap

- [ ] Persistent usage analytics (SQLite/PostgreSQL)
- [ ] Web dashboard for monitoring
- [ ] Plugin system for custom routing logic
- [ ] Rate limiting per API key
- [ ] Prompt template registry
- [ ] A/B testing across models
- [ ] Webhook notifications on errors/budget alerts

---

## License

MIT — use it however you want.

---

## Contributing

PRs welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

Built by [Balamurugan](https://github.com/balas072024) — part of the Kaashmikhaa AI ecosystem.
