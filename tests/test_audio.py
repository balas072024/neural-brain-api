"""Voice: speech-to-text and text-to-speech routing."""
import base64
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from starlette.testclient import TestClient

import api.main as main
from api import security
from core import audio as au
from core.brain import ProviderConfig, ProviderType

CLIP = b"RIFF....WAVEfmt fake-audio-bytes"
ENV = ("NEURAL_BRAIN_STT_URL", "NEURAL_BRAIN_TTS_URL", "NEURAL_BRAIN_STT_ORDER", "NEURAL_BRAIN_TTS_ORDER",
       "NEURAL_BRAIN_GROQ_TTS_MODEL", "SARVAM_API_KEY", "SARVAM_API_URL", "OPENAI_API_KEY", "GROQ_API_KEY")


@pytest.fixture(autouse=True)
def _no_audio_env(monkeypatch):
    for var in ENV:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
async def services(brain, monkeypatch):
    """One fake server playing an OpenAI-style audio API and Sarvam's API."""
    seen = {"stt": [], "tts": [], "sarvam_stt": [], "sarvam_tts": []}
    state = {"openai_fails": False, "sarvam_language_field": "language_code"}

    async def stt(request):
        form = await request.post()
        seen["stt"].append({"model": form.get("model"), "language": form.get("language"),
                            "bytes": len(form["file"].file.read()), "auth": request.headers.get("Authorization")})
        if state["openai_fails"]:
            return web.json_response({"error": "overloaded"}, status=503)
        return web.json_response({"text": " hello world ", "language": "en"})

    async def tts(request):
        body = await request.json()
        seen["tts"].append(body)
        if state["openai_fails"]:
            return web.json_response({"error": "overloaded"}, status=503)
        return web.Response(body=b"MP3:" + body["input"].encode(), content_type="audio/mpeg")

    async def sarvam_stt(request):
        form = await request.post()
        seen["sarvam_stt"].append({"model": form.get("model"), "language_code": form.get("language_code"),
                                   "key": request.headers.get("api-subscription-key")})
        return web.json_response({"transcript": "வணக்கம்", "language_code": "ta-IN"})

    async def sarvam_tts(request):
        body = await request.json()
        seen["sarvam_tts"].append(body)
        if state["sarvam_language_field"] not in body:
            return web.json_response({"error": "language field missing"}, status=422)
        return web.json_response({"audios": [base64.b64encode(b"SARVAM:" + body["text"].encode()).decode()]})

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", stt)
    app.router.add_post("/v1/audio/speech", tts)
    app.router.add_post("/speech-to-text", sarvam_stt)
    app.router.add_post("/text-to-speech", sarvam_tts)
    server = TestServer(app)
    await server.start_server()
    url = str(server.make_url("")).rstrip("/")
    monkeypatch.setenv("SARVAM_API_URL", url)
    yield {"url": url, "seen": seen, "state": state, "brain": brain}
    await brain.close()
    await server.close()


def use_openai(s, name=ProviderType.OPENAI):
    s["brain"].providers[name] = ProviderConfig(type=name, name=name.value, base_url=s["url"] + "/v1", api_key="k-1")


# ── helpers ──

def test_script_detection_and_language_codes():
    assert au.detect_indic("வணக்கம் Bala") == "ta-IN"
    assert au.detect_indic("नमस्ते") == "hi-IN" and au.detect_indic("hello") == ""
    assert au.to_sarvam_language("ta") == "ta-IN" and au.to_sarvam_language("", "வணக்கம்") == "ta-IN"
    assert au.to_sarvam_language("", "hello") == "en-IN" and au.to_sarvam_language("en-IN") == "en-IN"
    assert au.is_indic_language("ta-IN") and not au.is_indic_language("en")


def test_long_text_is_split_at_sentence_ends():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    pieces = au.split_for_speech(text, 200)
    assert all(len(p) <= 200 for p in pieces) and " ".join(pieces) == text
    assert all(p.endswith(".") for p in pieces)
    assert all(len(p) <= 50 for p in au.split_for_speech("x" * 240, 50))
    assert au.split_for_speech("short", 200) == ["short"] and au.split_for_speech("  ", 200) == []


# ── what is configured ──

async def test_nothing_configured_is_a_clear_error(services):
    b = services["brain"]
    assert b.audio.capabilities()["stt"] == [] and b.audio.capabilities()["tts"] == []
    with pytest.raises(au.AudioError, match="No speech-to-text backend"):
        await b.audio.transcribe(CLIP)
    with pytest.raises(au.AudioError, match="No text-to-speech backend"):
        await b.audio.speak("hello")


async def test_capabilities_list_backends_without_their_keys(services, monkeypatch):
    use_openai(services)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    caps = services["brain"].audio.capabilities()
    assert [b["id"] for b in caps["stt"]] == ["openai", "sarvam"]
    assert "k-1" not in json.dumps(caps) and "sk-sarvam" not in json.dumps(caps)


# ── speech to text ──

async def test_transcribe_through_an_openai_style_backend(services):
    use_openai(services, ProviderType.GROQ)
    out = await services["brain"].audio.transcribe(CLIP, language="en-US")
    assert out["text"] == "hello world" and out["backend"] == "groq"
    call = services["seen"]["stt"][0]
    assert call == {"model": "whisper-large-v3-turbo", "language": "en", "bytes": len(CLIP), "auth": "Bearer k-1"}


async def test_a_local_speech_server_goes_first_and_needs_no_key(services, monkeypatch):
    use_openai(services)
    monkeypatch.setenv("NEURAL_BRAIN_STT_URL", services["url"] + "/v1")
    out = await services["brain"].audio.transcribe(CLIP)
    assert out["backend"] == "local" and services["seen"]["stt"][0]["auth"] is None


async def test_tamil_speech_goes_to_sarvam_first(services, monkeypatch):
    use_openai(services)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    out = await services["brain"].audio.transcribe(CLIP, language="ta")
    assert out == {**out, "text": "வணக்கம்", "backend": "sarvam", "language": "ta-IN"}
    assert services["seen"]["sarvam_stt"][0] == {"model": "saaras:v3", "language_code": "ta-IN", "key": "sk-sarvam"}
    assert not services["seen"]["stt"]
    assert (await services["brain"].audio.transcribe(CLIP, language="en"))["backend"] == "openai"


async def test_transcription_falls_back_when_a_backend_fails(services, monkeypatch):
    use_openai(services)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    services["state"]["openai_fails"] = True
    out = await services["brain"].audio.transcribe(CLIP)
    assert out["backend"] == "sarvam"
    assert services["brain"].audio.stats["openai"]["stt_errors"] == 1


async def test_empty_and_oversized_audio_are_refused(services):
    use_openai(services)
    with pytest.raises(au.AudioError, match="empty"):
        await services["brain"].audio.transcribe(b"")
    with pytest.raises(au.AudioError, match="larger"):
        await services["brain"].audio.transcribe(b"x" * (au.MAX_AUDIO_BYTES + 1))
    assert not services["seen"]["stt"]


# ── text to speech ──

async def test_speak_through_openai(services):
    use_openai(services)
    out = await services["brain"].audio.speak("Good morning.", voice="nova", speed=1.2)
    assert out["audio"] == b"MP3:Good morning." and out["content_type"] == "audio/mpeg"
    assert services["seen"]["tts"][0] == {"model": "gpt-4o-mini-tts", "input": "Good morning.",
                                          "voice": "nova", "response_format": "mp3", "speed": 1.2}


async def test_tamil_text_is_spoken_by_sarvam_and_english_by_openai(services, monkeypatch):
    use_openai(services)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    ta = await services["brain"].audio.speak("வணக்கம், எப்படி இருக்கீங்க?")
    assert ta["backend"] == "sarvam" and ta["audio"].startswith(b"SARVAM:")
    sent = services["seen"]["sarvam_tts"][0]
    assert sent["language_code"] == "ta-IN" and sent["speaker"] == "shreya" and sent["model"] == "bulbul:v3"
    assert (await services["brain"].audio.speak("Good morning."))["backend"] == "openai"


async def test_sarvam_language_field_name_is_tried_both_ways(services, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    services["state"]["sarvam_language_field"] = "target_language_code"
    out = await services["brain"].audio.speak("வணக்கம்")
    assert out["audio"] == b"SARVAM:" + "வணக்கம்".encode()
    assert len(services["seen"]["sarvam_tts"]) == 2


async def test_long_tamil_text_is_sent_to_sarvam_in_parts(services, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    text = " ".join(["இது ஒரு வாக்கியம்."] * 200)
    assert au.SARVAM_TTS_CHARS < len(text) <= au.MAX_TTS_CHARS
    await services["brain"].audio.speak(text)
    sent = services["seen"]["sarvam_tts"]
    assert len(sent) == 2 and all(len(s["text"]) <= au.SARVAM_TTS_CHARS for s in sent)


async def test_speech_falls_back_and_refuses_bad_input(services, monkeypatch):
    use_openai(services)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sarvam")
    services["state"]["openai_fails"] = True
    assert (await services["brain"].audio.speak("Good morning."))["backend"] == "sarvam"
    with pytest.raises(au.AudioError, match="no text"):
        await services["brain"].audio.speak("   ")
    with pytest.raises(au.AudioError, match="longer"):
        await services["brain"].audio.speak("x" * (au.MAX_TTS_CHARS + 1))


async def test_groq_speaks_only_when_a_model_is_named(services, monkeypatch):
    use_openai(services, ProviderType.GROQ)
    assert services["brain"].audio.capabilities()["tts"] == []
    monkeypatch.setenv("NEURAL_BRAIN_GROQ_TTS_MODEL", "some-tts-model")
    assert services["brain"].audio.capabilities()["tts"][0]["model"] == "some-tts-model"


# ── HTTP layer and the screen ──

LOCAL = ("127.0.0.1", 50000)


@pytest.fixture
def http(monkeypatch):
    class FakeAudio:
        def capabilities(self):
            return {"stt": [{"id": "groq"}], "tts": []}

        async def transcribe(self, data, **kw):
            self.got = (data, kw)
            return {"text": "hello", "language": "en", "backend": "groq", "model": "m"}

        async def speak(self, text, **kw):
            if text == "fail":
                raise au.AudioError("Text-to-speech failed on every backend. Last error: boom")
            return {"audio": b"AUDIO", "content_type": "audio/mpeg", "backend": "openai", "model": "m"}
    fake = FakeAudio()
    monkeypatch.setattr(main.brain, "audio", fake)
    c = TestClient(main.app, client=LOCAL, base_url="http://127.0.0.1:8200")
    c.fake = fake
    return c


def test_transcription_endpoint_matches_the_openai_shape(http):
    r = http.post("/api/v1/audio/transcriptions", files={"file": ("a.webm", CLIP, "audio/webm")},
                  data={"language": "ta", "model": "whisper-1"})
    assert r.status_code == 200 and r.json()["text"] == "hello"
    data, kw = http.fake.got
    assert data == CLIP and kw["language"] == "ta" and kw["content_type"] == "audio/webm"
    as_text = http.post("/api/v1/audio/transcriptions", files={"file": ("a.webm", CLIP, "audio/webm")},
                        data={"response_format": "text"})
    assert as_text.text == "hello" and as_text.headers["content-type"].startswith("text/plain")


def test_speech_endpoint_returns_audio_and_maps_errors(http):
    r = http.post("/api/v1/audio/speech", json={"input": "hi", "voice": "alloy"})
    assert r.content == b"AUDIO" and r.headers["content-type"] == "audio/mpeg"
    assert r.headers["x-neural-brain-backend"] == "openai"
    assert http.post("/api/v1/audio/speech", json={"input": "fail"}).status_code == 502
    assert http.get("/api/v1/audio/capabilities").json()["stt"] == [{"id": "groq"}]


def test_voice_endpoints_need_a_client_key_not_an_admin_key(monkeypatch, http):
    assert security.required_role("POST", "/api/v1/audio/speech") == "client"
    assert security.required_role("POST", "/api/v1/audio/transcriptions") == "client"
    monkeypatch.setenv("NEURAL_BRAIN_API_KEYS", "client-one")
    remote = TestClient(main.app, client=("203.0.113.7", 1), base_url="https://brain.example.com")
    assert remote.post("/api/v1/audio/speech", json={"input": "hi"}).status_code == 401
    ok = remote.post("/api/v1/audio/speech", json={"input": "hi"}, headers={"Authorization": "Bearer client-one"})
    assert ok.status_code == 200


def test_the_screen_is_served_with_a_strict_content_policy():
    remote = TestClient(main.app, client=("203.0.113.7", 1), base_url="https://brain.example.com")
    page = remote.get("/")
    assert page.status_code == 200 and "Neural Brain" in page.text
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
    assert "<script>" not in page.text and "style=" not in page.text          # nothing inline to allow
    for asset in ("/static/app.js", "/static/app.css"):
        assert remote.get(asset).status_code == 200
    # the page is public; the data behind it is not
    assert remote.get("/api/models").status_code == 401


def test_the_screen_never_writes_model_output_as_html():
    js = open(main.frontend_dir + "/app.js", encoding="utf-8").read()
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert risky not in js
    assert "http://" not in js and "https://" not in js                         # loads nothing from elsewhere


def test_model_list_says_what_is_actually_usable(http):
    models = http.get("/api/models").json()
    assert all("available" in m and "price_known" in m for m in models)
    usable = http.get("/api/models?available_only=true").json()
    assert all(m["available"] for m in usable) and len(usable) <= len(models)
    # no cloud key is set in tests, so no cloud model may claim to be usable
    assert not [m for m in usable if not m["is_local"]]


async def test_requests_suit_a_whisper_cpp_server(brain, monkeypatch):
    """whisper.cpp's server (run with --inference-path /v1/audio/transcriptions) reads
    `file`, `language` and `response_format`, needs no key, and answers {"text": ...}."""
    seen = {}

    async def inference(request):
        form = await request.post()
        seen.update({k: (v if isinstance(v, str) else "<file>") for k, v in form.items()})
        seen["auth"] = request.headers.get("Authorization")
        return web.json_response({"text": " வணக்கம்\n"})
    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", inference)
    server = TestServer(app)
    await server.start_server()
    try:
        monkeypatch.setenv("NEURAL_BRAIN_STT_URL", str(server.make_url("")).rstrip("/") + "/v1")
        out = await brain.audio.transcribe(CLIP, filename="speech.webm", content_type="audio/webm",
                                           language="ta")
        assert out["text"] == "வணக்கம்" and out["backend"] == "local"
        assert seen["file"] == "<file>" and seen["language"] == "ta" and seen["response_format"] == "json"
        assert seen["auth"] is None
        seen.clear()
        await brain.audio.transcribe(CLIP)                    # no language: let the server detect it
        assert "language" not in seen
    finally:
        await brain.close(); await server.close()
