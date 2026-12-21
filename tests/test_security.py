"""Access control: who may call what."""
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api import security
from api.main import app

REMOTE = ("203.0.113.7", 50000)
LOCAL = ("127.0.0.1", 50000)


def client(peer):
    return TestClient(app, client=peer, base_url="http://127.0.0.1:8200")


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


# ── no keys configured: loopback only ──

def test_health_is_public():
    assert client(REMOTE).get("/health").status_code == 200


def test_remote_caller_is_refused_without_keys():
    r = client(REMOTE).get("/api/status")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_remote_caller_cannot_change_providers_without_keys():
    r = client(REMOTE).post("/api/providers", json={
        "provider": "openai", "api_key": "stolen", "base_url": "http://evil.example"})
    assert r.status_code == 401


@pytest.mark.parametrize("path", [
    "/api/cache/clear", "/api/v1/learning/reset", "/api/v1/learning/save",
])
def test_remote_caller_cannot_run_admin_actions(path):
    assert client(REMOTE).post(path).status_code == 401


def test_loopback_works_with_zero_config():
    c = client(LOCAL)
    assert c.get("/api/status").status_code == 200
    assert c.post("/api/cache/clear").status_code == 200


@pytest.mark.parametrize("header", ["cf-connecting-ip", "x-forwarded-for", "forwarded", "x-real-ip"])
def test_tunnelled_request_is_not_treated_as_local(header):
    """cloudflared / nginx connect from 127.0.0.1 but the caller is remote."""
    c = client(LOCAL)
    assert c.get("/api/status", headers={header: "198.51.100.9"}).status_code == 401
    assert c.post("/api/cache/clear", headers={header: "198.51.100.9"}).status_code == 401


# ── keys configured ──

@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_API_KEYS", "client-one, client-two")
    monkeypatch.setenv("NEURAL_BRAIN_ADMIN_KEY", "the-admin-key")


def test_client_key_reads_but_cannot_administer(keys):
    c = client(REMOTE)
    assert c.get("/api/status", headers=bearer("client-two")).status_code == 200
    assert c.post("/api/cache/clear", headers=bearer("client-one")).status_code == 403


def test_admin_key_can_administer(keys):
    c = client(REMOTE)
    assert c.post("/api/cache/clear", headers=bearer("the-admin-key")).status_code == 200
    assert c.get("/api/status", headers=bearer("the-admin-key")).status_code == 200


def test_x_api_key_header_is_accepted(keys):
    assert client(REMOTE).get("/api/status", headers={"x-api-key": "client-one"}).status_code == 200


def test_wrong_or_missing_key_is_refused(keys):
    c = client(REMOTE)
    assert c.get("/api/status", headers=bearer("nope")).status_code == 401
    assert c.get("/api/status").status_code == 401
    assert c.get("/api/status", headers=bearer("")).status_code == 401


def test_loopback_needs_a_key_once_keys_are_configured(keys):
    c = client(LOCAL)
    assert c.get("/api/status").status_code == 401
    assert c.post("/api/cache/clear").status_code == 401


def test_key_in_query_string_is_ignored_for_http(keys):
    assert client(REMOTE).get("/api/status?api_key=client-one").status_code == 401


def test_admin_stays_local_when_only_client_keys_exist(monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_API_KEYS", "client-one")
    assert client(LOCAL).post("/api/cache/clear").status_code == 200
    assert client(REMOTE).post("/api/cache/clear", headers=bearer("client-one")).status_code == 403
    assert client(REMOTE).post("/api/cache/clear").status_code == 401


# ── default-deny shape ──

def test_every_mutating_route_is_admin_unless_allowlisted():
    for route in app.routes:
        methods = getattr(route, "methods", None) or set()
        for method in methods - {"GET", "HEAD", "OPTIONS"}:
            role = security.required_role(method, route.path)
            if route.path in security.CLIENT_WRITE_PATHS:
                assert role == "client", route.path
            else:
                assert role == "admin", f"{method} {route.path} is not admin-only"


def test_only_health_and_the_screen_itself_are_public():
    public = sorted(r.path for r in app.routes
                    if "GET" in (getattr(r, "methods", None) or set())
                    and security.required_role("GET", r.path) is None)
    assert public == ["/", "/health"]
    assert security.required_role("GET", "/static/app.js") is None
    # the screen's files are readable; nothing can be written or called through them
    assert security.required_role("POST", "/") == "admin"
    assert security.required_role("POST", "/static/app.js") == "admin"
    assert security.required_role("GET", "/staticx/secret") == "client"


# ── CORS ──

def test_cors_allows_localhost_and_not_other_sites():
    c = client(REMOTE)
    pre = {"Access-Control-Request-Method": "POST"}
    ok = c.options("/api/v1/chat/completions", headers={**pre, "Origin": "http://localhost:3000"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-credentials" not in ok.headers
    bad = c.options("/api/v1/chat/completions", headers={**pre, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


# ── WebSocket ──

def test_websocket_refuses_remote_caller_without_key():
    with pytest.raises(WebSocketDisconnect):
        with client(REMOTE).websocket_connect("ws://127.0.0.1:8200/ws"):
            pass


def test_websocket_accepts_key_in_query(keys):
    with client(REMOTE).websocket_connect("ws://127.0.0.1:8200/ws?api_key=client-one") as ws:
        ws.send_text('{"type": "ping"}')
        assert ws.receive_json() == {"type": "pong"}


def test_websocket_accepts_loopback_with_zero_config():
    with client(LOCAL).websocket_connect("ws://127.0.0.1:8200/ws") as ws:
        ws.send_text('{"type": "ping"}')
        assert ws.receive_json() == {"type": "pong"}


# ── browser-borne attacks on zero-config local mode ──

EVIL = {"Origin": "https://evil.example"}


@pytest.mark.parametrize("path", ["/api/v1/learning/reset", "/api/cache/clear", "/api/v1/learning/save"])
def test_a_web_page_cannot_fire_admin_actions_at_localhost(path):
    """CSRF: these POSTs need no body, so a page can send them without a preflight."""
    assert client(LOCAL).post(path, headers=EVIL).status_code == 401


def test_a_web_page_cannot_read_or_use_the_local_gateway():
    c = client(LOCAL)
    assert c.get("/api/usage", headers=EVIL).status_code == 401
    assert c.get("/api/usage", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("ws://127.0.0.1:8200/ws", headers=EVIL):
            pass


def test_dns_rebinding_is_refused():
    """The attacker's hostname resolves to 127.0.0.1, so the browser sees same-origin."""
    rebound = TestClient(app, client=LOCAL, base_url="http://attacker.example:8200")
    assert rebound.get("/api/usage").status_code == 401
    assert rebound.post("/api/cache/clear").status_code == 401


@pytest.mark.parametrize("base", ["http://localhost:8200", "http://127.0.0.1:8200", "http://[::1]:8200"])
def test_every_way_of_naming_this_machine_still_works(base):
    c = TestClient(app, client=LOCAL, base_url=base)
    assert c.get("/api/status").status_code == 200
    assert c.get("/api/status", headers={"Origin": "http://localhost:3000"}).status_code == 200


def test_an_explicitly_allowed_origin_may_use_local_mode(monkeypatch):
    monkeypatch.setenv("NEURAL_BRAIN_CORS_ORIGINS", "https://app.example.com")
    c = client(LOCAL)
    assert c.get("/api/status", headers={"Origin": "https://app.example.com"}).status_code == 200
    assert c.get("/api/status", headers=EVIL).status_code == 401


def test_keys_still_work_from_any_origin_or_host(keys):
    c = TestClient(app, client=REMOTE, base_url="https://brain.example.com")
    assert c.get("/api/status", headers={**EVIL, **bearer("client-one")}).status_code == 200


# ── OpenAI-style clients always send a key ──

def test_a_placeholder_key_is_ignored_when_no_keys_are_configured():
    """The OpenAI SDK, OpenClaw and friends cannot be told to send no key. In
    keyless local mode that placeholder must not lock them out."""
    c = client(LOCAL)
    assert c.get("/api/status", headers=bearer("sk-placeholder")).status_code == 200
    assert c.get("/api/status", headers={"x-api-key": "anything"}).status_code == 200
    assert c.post("/api/cache/clear", headers=bearer("sk-placeholder")).status_code == 200


def test_a_placeholder_key_buys_nothing_for_a_remote_or_browser_caller():
    assert client(REMOTE).get("/api/status", headers=bearer("sk-placeholder")).status_code == 401
    assert client(REMOTE).post("/api/cache/clear", headers=bearer("sk-placeholder")).status_code == 401
    local = client(LOCAL)
    assert local.get("/api/status", headers={**bearer("sk-placeholder"), **EVIL}).status_code == 401
    assert local.get("/api/status", headers={**bearer("x"), "X-Forwarded-For": "198.51.100.9"}).status_code == 401


def test_once_keys_exist_a_wrong_key_is_still_refused_locally(keys):
    assert client(LOCAL).get("/api/status", headers=bearer("sk-placeholder")).status_code == 401
