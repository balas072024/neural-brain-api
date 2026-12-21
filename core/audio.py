"""
Speech in and speech out, routed like chat completions are.

  transcribe()  audio -> text   (speech-to-text, STT)
  speak()       text  -> audio  (text-to-speech, TTS)

Backends, each used only when it is configured:

  local    any OpenAI-compatible audio server you run yourself
           (NEURAL_BRAIN_STT_URL / NEURAL_BRAIN_TTS_URL), e.g. a faster-whisper
           or Kokoro server. Audio never leaves the machine.
  groq     Whisper on Groq          (GROQ_API_KEY)      - STT; TTS if
           NEURAL_BRAIN_GROQ_TTS_MODEL names a model
  openai   OpenAI audio models      (OPENAI_API_KEY)    - STT and TTS
  sarvam   Sarvam Saaras / Bulbul   (SARVAM_API_KEY)    - STT and TTS, built
           for Tamil and other Indian languages

Order: local first, then cloud, like the rest of the gateway. Text or speech
in an Indian language goes to Sarvam first when it is configured, because
general-purpose voices read Tamil poorly. NEURAL_BRAIN_STT_ORDER and
NEURAL_BRAIN_TTS_ORDER override the order. If a backend fails, the next one
is tried.
"""
import base64
import logging
import os
import re
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("neural-brain.audio")

MAX_AUDIO_BYTES = 25 * 1024 * 1024      # what the hosted STT APIs accept
MAX_TTS_CHARS = 4096
SARVAM_TTS_CHARS = 2400                 # REST limit is 2500 per request

AUDIO_TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/ogg",
               "aac": "audio/aac", "flac": "audio/flac"}

# Unicode blocks of the Indian scripts Sarvam speaks, with its language codes.
_INDIC_SCRIPTS = [
    ("ta-IN", 0x0B80, 0x0BFF), ("hi-IN", 0x0900, 0x097F), ("bn-IN", 0x0980, 0x09FF),
    ("te-IN", 0x0C00, 0x0C7F), ("kn-IN", 0x0C80, 0x0CFF), ("ml-IN", 0x0D00, 0x0D7F),
    ("gu-IN", 0x0A80, 0x0AFF), ("pa-IN", 0x0A00, 0x0A7F), ("od-IN", 0x0B00, 0x0B7F),
]
_INDIC_CODES = {code.split("-")[0] for code, _, _ in _INDIC_SCRIPTS} | {"mr"}


def detect_indic(text: str) -> str:
    """Sarvam language code for the dominant Indian script in the text, or ''."""
    counts: Dict[str, int] = defaultdict(int)
    for ch in text or "":
        cp = ord(ch)
        for code, lo, hi in _INDIC_SCRIPTS:
            if lo <= cp <= hi:
                counts[code] += 1
                break
    return max(counts, key=counts.get) if counts else ""


def is_indic_language(language: str) -> bool:
    return (language or "").lower().split("-")[0] in _INDIC_CODES


def to_sarvam_language(language: str, text: str = "") -> str:
    lang = (language or "").strip()
    if lang and lang.lower() != "auto":
        base = lang.split("-")[0].lower()
        return lang if "-" in lang else f"{base}-IN"
    return detect_indic(text) or "en-IN"


def split_for_speech(text: str, limit: int) -> List[str]:
    """Break text at sentence ends so that no piece exceeds limit characters."""
    text = (text or "").strip()
    if len(text) <= limit:
        return [text] if text else []
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?।\n])\s+", text):
        while len(sentence) > limit:            # one very long sentence
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            pieces.append((current + " " + sentence[:cut]).strip() if current else sentence[:cut])
            current, sentence = "", sentence[cut:].strip()
        if len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [p for p in pieces if p]


class AudioError(RuntimeError):
    pass


class AudioRouter:
    DEFAULT_ORDER = ["local", "groq", "openai", "sarvam"]

    def __init__(self, brain):
        self.brain = brain
        self.stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # ── what is configured ──

    def _provider_key(self, name: str, env: str) -> Tuple[str, str]:
        """(api key, base url) for a chat provider that also serves audio."""
        from core.types import ProviderType
        cfg = self.brain.providers.get(ProviderType(name))
        key = (cfg.api_key if cfg else "") or os.getenv(env, "")
        base = (cfg.base_url if cfg and cfg.base_url else "")
        return key, base.rstrip("/")

    def _backend(self, name: str, kind: str) -> Optional[Dict]:
        """Connection details for one backend, or None when it is not configured."""
        if name == "local":
            url = os.getenv(f"NEURAL_BRAIN_{kind.upper()}_URL", "").rstrip("/")
            if not url:
                return None
            return {"id": "local", "label": "this machine", "style": "openai", "base": url,
                    "key": os.getenv(f"NEURAL_BRAIN_{kind.upper()}_KEY", ""),
                    "model": os.getenv(f"NEURAL_BRAIN_{kind.upper()}_MODEL",
                                       "whisper-1" if kind == "stt" else "tts-1"),
                    "voice": os.getenv("NEURAL_BRAIN_TTS_VOICE", "alloy"), "local": True}
        if name == "groq":
            key, base = self._provider_key("groq", "GROQ_API_KEY")
            if not key:
                return None
            model = ("whisper-large-v3-turbo" if kind == "stt"
                     else os.getenv("NEURAL_BRAIN_GROQ_TTS_MODEL", ""))
            if not model:
                return None   # Groq's TTS model names change; opt in by naming one
            return {"id": "groq", "label": "Groq", "style": "openai",
                    "base": base or "https://api.groq.com/openai/v1", "key": key, "model": model,
                    "voice": os.getenv("NEURAL_BRAIN_GROQ_TTS_VOICE", ""), "local": False}
        if name == "openai":
            key, base = self._provider_key("openai", "OPENAI_API_KEY")
            if not key:
                return None
            return {"id": "openai", "label": "OpenAI", "style": "openai",
                    "base": base or "https://api.openai.com/v1", "key": key,
                    "model": "gpt-4o-mini-transcribe" if kind == "stt" else "gpt-4o-mini-tts",
                    "voice": "alloy", "local": False}
        if name == "sarvam":
            key = os.getenv("SARVAM_API_KEY", "")
            if not key:
                return None
            return {"id": "sarvam", "label": "Sarvam (Indian languages)", "style": "sarvam",
                    "base": os.getenv("SARVAM_API_URL", "https://api.sarvam.ai").rstrip("/"),
                    "key": key,
                    "model": os.getenv("NEURAL_BRAIN_SARVAM_STT_MODEL", "saaras:v3") if kind == "stt"
                    else os.getenv("NEURAL_BRAIN_SARVAM_TTS_MODEL", "bulbul:v3"),
                    "voice": os.getenv("NEURAL_BRAIN_SARVAM_VOICE", "shreya"), "local": False}
        return None

    def backends(self, kind: str, prefer_indic: bool = False, only: str = "") -> List[Dict]:
        order = [o.strip() for o in os.getenv(f"NEURAL_BRAIN_{kind.upper()}_ORDER", "").split(",")
                 if o.strip()] or list(self.DEFAULT_ORDER)
        if only:
            order = [only]
        found = [b for b in (self._backend(name, kind) for name in order) if b]
        if prefer_indic and not only:
            found.sort(key=lambda b: (not b["local"], b["id"] != "sarvam"))
            # local stays first (your choice to run it); Sarvam leads the cloud ones
        return found

    def capabilities(self) -> Dict:
        def public(b):
            return {"id": b["id"], "label": b["label"], "model": b["model"], "local": b["local"]}
        return {"stt": [public(b) for b in self.backends("stt")],
                "tts": [public(b) for b in self.backends("tts")],
                "limits": {"max_audio_bytes": MAX_AUDIO_BYTES, "max_tts_chars": MAX_TTS_CHARS},
                "usage": {k: dict(v) for k, v in self.stats.items()}}

    # ── speech to text ──

    async def transcribe(self, audio: bytes, filename: str = "audio.webm",
                         content_type: str = "audio/webm", language: str = "",
                         model: str = "", prompt: str = "", backend: str = "") -> Dict:
        if not audio:
            raise AudioError("The audio file is empty.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise AudioError(f"Audio is larger than {MAX_AUDIO_BYTES // (1024 * 1024)} MB.")
        language = "" if language.lower() == "auto" else language
        candidates = self.backends("stt", prefer_indic=is_indic_language(language), only=backend)
        if not candidates:
            raise AudioError("No speech-to-text backend is configured. Set NEURAL_BRAIN_STT_URL "
                             "for a local server, or GROQ_API_KEY, OPENAI_API_KEY or SARVAM_API_KEY.")
        last = None
        for b in candidates:
            start = time.time()
            try:
                if b["style"] == "sarvam":
                    out = await self._sarvam_stt(b, audio, filename, content_type, language, model)
                else:
                    out = await self._openai_stt(b, audio, filename, content_type, language,
                                                 model, prompt)
            except Exception as e:
                last = e
                self.stats[b["id"]]["stt_errors"] += 1
                logger.warning(f"Speech-to-text via {b['id']} failed: {e}")
                continue
            self.stats[b["id"]]["stt_requests"] += 1
            self.stats[b["id"]]["stt_audio_bytes"] += len(audio)
            return {**out, "backend": b["id"], "model": model or b["model"],
                    "latency_ms": round((time.time() - start) * 1000, 1)}
        raise AudioError(f"Speech-to-text failed on every backend. Last error: {last}")

    async def _openai_stt(self, b, audio, filename, content_type, language, model, prompt) -> Dict:
        import aiohttp
        form = aiohttp.FormData()
        form.add_field("file", audio, filename=filename, content_type=content_type)
        form.add_field("model", model or b["model"])
        form.add_field("response_format", "json")
        if language:
            form.add_field("language", language.split("-")[0])      # ISO 639-1
        if prompt:
            form.add_field("prompt", prompt)
        headers = {"Authorization": f"Bearer {b['key']}"} if b["key"] else {}
        session = await self.brain._get_session(f"audio-{b['id']}")
        resp = await session.post(f"{b['base']}/audio/transcriptions", data=form, headers=headers,
                                  timeout=aiohttp.ClientTimeout(total=120))
        if resp.status != 200:
            raise AudioError(f"{b['id']} error {resp.status}: {(await resp.text())[:300]}")
        data = await resp.json()
        return {"text": (data.get("text") or "").strip(), "language": data.get("language") or language}

    async def _sarvam_stt(self, b, audio, filename, content_type, language, model) -> Dict:
        import aiohttp
        form = aiohttp.FormData()
        form.add_field("file", audio, filename=filename, content_type=content_type)
        form.add_field("model", model or b["model"])
        form.add_field("mode", "transcribe")
        if language:
            form.add_field("language_code", to_sarvam_language(language))
        session = await self.brain._get_session("audio-sarvam")
        resp = await session.post(f"{b['base']}/speech-to-text", data=form,
                                  headers={"api-subscription-key": b["key"]},
                                  timeout=aiohttp.ClientTimeout(total=60))
        if resp.status != 200:
            raise AudioError(f"sarvam error {resp.status}: {(await resp.text())[:300]}")
        data = await resp.json()
        return {"text": (data.get("transcript") or "").strip(),
                "language": data.get("language_code") or language}

    # ── text to speech ──

    async def speak(self, text: str, voice: str = "", model: str = "", fmt: str = "mp3",
                    language: str = "", speed: float = 1.0, backend: str = "") -> Dict:
        text = (text or "").strip()
        if not text:
            raise AudioError("There is no text to speak.")
        if len(text) > MAX_TTS_CHARS:
            raise AudioError(f"Text is longer than {MAX_TTS_CHARS} characters; send it in parts.")
        fmt = fmt if fmt in AUDIO_TYPES else "mp3"
        language = "" if language.lower() == "auto" else language
        indic = is_indic_language(language) or bool(detect_indic(text))
        candidates = self.backends("tts", prefer_indic=indic, only=backend)
        if not candidates:
            raise AudioError("No text-to-speech backend is configured. Set NEURAL_BRAIN_TTS_URL "
                             "for a local server, or OPENAI_API_KEY or SARVAM_API_KEY.")
        last = None
        for b in candidates:
            start = time.time()
            try:
                if b["style"] == "sarvam":
                    audio = await self._sarvam_tts(b, text, voice, model, fmt, language, speed)
                else:
                    audio = await self._openai_tts(b, text, voice, model, fmt, speed)
                if not audio:
                    raise AudioError("empty audio")
            except Exception as e:
                last = e
                self.stats[b["id"]]["tts_errors"] += 1
                logger.warning(f"Text-to-speech via {b['id']} failed: {e}")
                continue
            self.stats[b["id"]]["tts_requests"] += 1
            self.stats[b["id"]]["tts_chars"] += len(text)
            return {"audio": audio, "content_type": AUDIO_TYPES[fmt], "backend": b["id"],
                    "model": model or b["model"],
                    "latency_ms": round((time.time() - start) * 1000, 1)}
        raise AudioError(f"Text-to-speech failed on every backend. Last error: {last}")

    async def _openai_tts(self, b, text, voice, model, fmt, speed) -> bytes:
        import aiohttp
        body = {"model": model or b["model"], "input": text,
                "voice": voice or b["voice"] or "alloy", "response_format": fmt}
        if speed and speed != 1.0:
            body["speed"] = speed
        headers = {"Content-Type": "application/json"}
        if b["key"]:
            headers["Authorization"] = f"Bearer {b['key']}"
        session = await self.brain._get_session(f"audio-{b['id']}")
        resp = await session.post(f"{b['base']}/audio/speech", json=body, headers=headers,
                                  timeout=aiohttp.ClientTimeout(total=120))
        if resp.status != 200:
            raise AudioError(f"{b['id']} error {resp.status}: {(await resp.text())[:300]}")
        return await resp.read()

    async def _sarvam_tts(self, b, text, voice, model, fmt, language, speed) -> bytes:
        import aiohttp
        lang = to_sarvam_language(language, text)
        session = await self.brain._get_session("audio-sarvam")
        out = b""
        for piece in split_for_speech(text, SARVAM_TTS_CHARS):
            base = {"text": piece, "speaker": (voice or b["voice"]).lower(),
                    "model": model or b["model"], "output_audio_codec": fmt}
            if speed and speed != 1.0:
                base["pace"] = speed
            # Sarvam's docs name the language field two ways across versions.
            data, error = None, ""
            for field in ("language_code", "target_language_code"):
                resp = await session.post(f"{b['base']}/text-to-speech", json={**base, field: lang},
                                          headers={"api-subscription-key": b["key"]},
                                          timeout=aiohttp.ClientTimeout(total=60))
                if resp.status == 200:
                    data = await resp.json()
                    break
                error = f"{resp.status}: {(await resp.text())[:300]}"
                if resp.status not in (400, 422):
                    break
            if data is None:
                raise AudioError(f"sarvam error {error}")
            for chunk in data.get("audios") or []:
                out += base64.b64decode(chunk)
        return out
