"""
Access control for the Neural Brain API.

Two roles:
  client  - may read state and run completions / embeddings / feedback.
  admin   - may also change state (providers, models, products, cache,
            learning data, model pulls, distillation jobs).

Configuration (environment):
  NEURAL_BRAIN_API_KEYS   comma-separated client keys
  NEURAL_BRAIN_ADMIN_KEY  single admin key (also accepted as a client key)

Keys are sent the OpenAI way (``Authorization: Bearer <key>``) or as
``x-api-key: <key>``.

Zero-config local mode: when no keys are configured, requests are accepted
only from a *trusted local* caller. Being connected from 127.0.0.1 is not
enough, because three things can make a remote party's request arrive that way:

  - a tunnel or reverse proxy on this machine (Cloudflare Tunnel, nginx,
    ngrok): detected by the proxy headers it adds;
  - a web page open in a browser on this machine calling localhost (CSRF,
    cross-site WebSocket): detected by its Origin / Sec-Fetch-Site header;
  - DNS rebinding, where the attacker's hostname is pointed at 127.0.0.1 so
    the browser treats it as same-origin: detected by the Host header.

All three are refused. Scripts, curl, SDKs and local apps are unaffected.

Default-deny: every route needs at least the client role unless it is listed
in PUBLIC_PATHS, and every non-GET route needs the admin role unless it is
listed in CLIENT_WRITE_PATHS. A new mutating endpoint is therefore
admin-only until someone decides otherwise.
"""
import ipaddress
import os
import secrets
from typing import List, Optional

from starlette.requests import HTTPConnection

PUBLIC_PATHS = {"/health", "/", "/favicon.ico"}
# The chat screen's own files (HTML, CSS, JS). They hold no data and no secrets:
# every call the screen makes goes through the rules below like any other client.
PUBLIC_PREFIXES = ("/static/",)

# Non-GET routes a normal client key may call.
CLIENT_WRITE_PATHS = {
    "/api/v1/chat/completions",
    "/api/v1/ensemble",
    "/api/v1/embeddings",
    "/api/v1/learning/feedback",
    "/api/v1/audio/transcriptions",
    "/api/v1/audio/speech",
}

# Headers a reverse proxy or tunnel adds. Their presence means the TCP peer
# is not the real client, so a loopback peer address proves nothing.
PROXY_HEADERS = (
    "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "forwarded",
    "x-real-ip", "true-client-ip", "cf-connecting-ip", "cf-ray", "via",
)


class AuthError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def client_keys() -> List[str]:
    return [k.strip() for k in os.getenv("NEURAL_BRAIN_API_KEYS", "").split(",") if k.strip()]


def admin_key() -> str:
    return os.getenv("NEURAL_BRAIN_ADMIN_KEY", "").strip()


def auth_mode() -> str:
    """Human-readable summary for startup logs and /api/status."""
    if admin_key() or client_keys():
        return "api-key"
    return "loopback-only (no keys configured)"


def _matches(presented: str, expected: str) -> bool:
    return bool(expected) and secrets.compare_digest(presented.encode(), expected.encode())


def presented_key(conn: HTTPConnection, allow_query: bool = False) -> str:
    auth = conn.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    key = conn.headers.get("x-api-key", "").strip()
    if key:
        return key
    if allow_query:  # browsers cannot set headers on a WebSocket handshake
        return conn.query_params.get("api_key", "").strip()
    return ""


_LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}


def _hostname(value: str) -> str:
    """Host part of a Host header or an origin, without scheme, port or brackets."""
    value = (value or "").strip().lower()
    if "://" in value:
        value = value.split("://", 1)[1]
    value = value.split("/", 1)[0]
    if value.startswith("["):                 # [::1]:8200
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _configured_origins() -> List[str]:
    raw = os.getenv("NEURAL_BRAIN_CORS_ORIGINS", "")
    return [o.strip().rstrip("/").lower() for o in raw.split(",") if o.strip() and o.strip() != "*"]


def is_trusted_local(conn: HTTPConnection) -> bool:
    """A direct loopback caller that is not a browser acting for another site."""
    if not is_direct_loopback(conn):
        return False
    # DNS rebinding: the request is addressed to some other name.
    if _hostname(conn.headers.get("host", "")) not in _LOCAL_NAMES:
        return False
    # CSRF / cross-site WebSocket: a page from another site is driving the browser.
    origin = conn.headers.get("origin", "").strip().rstrip("/").lower()
    if origin and _hostname(origin) not in _LOCAL_NAMES and origin not in _configured_origins():
        return False
    if conn.headers.get("sec-fetch-site", "").lower() == "cross-site" and not origin:
        return False
    return True


def is_direct_loopback(conn: HTTPConnection) -> bool:
    if any(h in conn.headers for h in PROXY_HEADERS):
        return False
    host = conn.client.host if conn.client else ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def required_role(method: str, path: str) -> Optional[str]:
    """None = public, otherwise 'client' or 'admin'."""
    if method == "OPTIONS":
        return None
    if method in ("GET", "HEAD") and (path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES)):
        return None
    if method in ("GET", "HEAD") or path in CLIENT_WRITE_PATHS:
        return "client"
    return "admin"


def authorize(conn: HTTPConnection, role: str, allow_query: bool = False) -> str:
    """Return the granted role or raise AuthError."""
    akey = admin_key()
    ckeys = client_keys()
    key = presented_key(conn, allow_query=allow_query)

    if key and not akey and not ckeys:
        # No keys are configured, so there is nothing for a key to match.
        # OpenAI-style clients always send one (their SDKs refuse to start
        # without it), usually a placeholder. Ignore it and decide on where
        # the request comes from, exactly as if no key had been sent.
        key = ""

    if key:
        if _matches(key, akey):
            return "admin"
        # Compare against every key so timing does not reveal which one matched.
        is_client = False
        for k in ckeys:
            is_client = _matches(key, k) or is_client
        if is_client:
            if role == "admin":
                raise AuthError(403, "This endpoint needs the admin key.")
            return "client"
        raise AuthError(401, "Invalid API key.")

    local = is_trusted_local(conn)
    if role == "admin":
        if not akey and local:
            return "admin"
        raise AuthError(401, "Admin key required. Set NEURAL_BRAIN_ADMIN_KEY and send it as "
                             "'Authorization: Bearer <key>'.")
    if not akey and not ckeys and local:
        return "client"
    raise AuthError(401, "API key required. Set NEURAL_BRAIN_API_KEYS and send one as "
                         "'Authorization: Bearer <key>'.")


def cors_settings() -> dict:
    """CORS is not the access control (keys are); keep it narrow anyway.

    NEURAL_BRAIN_CORS_ORIGINS: comma-separated origins, or '*'.
    Default: any localhost / 127.0.0.1 origin. Credentials (cookies) are never
    allowed - auth is a bearer key, so a browser has nothing ambient to leak.
    """
    raw = os.getenv("NEURAL_BRAIN_CORS_ORIGINS", "").strip()
    base = {"allow_credentials": False, "allow_methods": ["*"], "allow_headers": ["*"]}
    if not raw:
        return {**base, "allow_origin_regex": r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"}
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return {**base, "allow_origins": origins}
