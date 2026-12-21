#!/usr/bin/env python3
"""
Live smoke test for a running Neural Brain gateway. Standard library only.

    python scripts/smoke_test.py                              # http://127.0.0.1:8200
    python scripts/smoke_test.py --url https://brain.example.com --key YOUR_KEY
    python scripts/smoke_test.py --model ollama/qwen3:14b --audio clip.webm

It sends real requests to real models, so it takes as long as they do. Each
check prints PASS, FAIL or SKIP with what it saw. Exit code 1 if any FAIL.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

results = []


def record(name, status, detail=""):
    results.append((name, status, detail))
    print(f"{status:4}  {name}" + (f"  -  {detail}" if detail else ""), flush=True)


class Gateway:
    def __init__(self, url, key, timeout):
        self.url, self.key, self.timeout = url.rstrip("/"), key, timeout

    def call(self, method, path, body=None, headers=None, raw=None, content_type="application/json"):
        """-> (status, headers, bytes). Never raises on HTTP errors."""
        h = dict(headers or {})
        if self.key and "Authorization" not in h:
            h["Authorization"] = f"Bearer {self.key}"
        data = raw
        if body is not None:
            data = json.dumps(body).encode()
        if data is not None:
            h.setdefault("Content-Type", content_type)
        req = urllib.request.Request(self.url + path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def json(self, method, path, body=None, **kw):
        status, _, data = self.call(method, path, body, **kw)
        try:
            return status, json.loads(data or b"{}")
        except ValueError:
            return status, {"_raw": data[:200].decode("utf-8", "replace")}

    def stream(self, body):
        """-> (events, saw_done, seconds_to_first_text)."""
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.url + "/api/v1/chat/completions",
                                     data=json.dumps({**body, "stream": True}).encode(), headers=h)
        events, done, first, start = [], False, None, time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    continue
                event = json.loads(payload)
                events.append(event)
                choice = (event.get("choices") or [{}])[0]
                if first is None and (choice.get("delta") or {}).get("content"):
                    first = time.time() - start
        return events, done, first


def text_of(events):
    return "".join((e["choices"][0].get("delta") or {}).get("content") or ""
                   for e in events if e.get("choices"))


def check(name):
    def wrap(fn):
        def run(*a, **kw):
            try:
                return fn(*a, **kw)
            except Exception as e:                      # a crash in a check is a failure of that check
                record(name, "FAIL", f"{type(e).__name__}: {e}")
        return run
    return wrap


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


@check("gateway is up")
def health(gw):
    status, body = gw.json("GET", "/health")
    ok = status == 200 and body.get("status") == "ok"
    record("gateway is up", "PASS" if ok else "FAIL", f"version {body.get('version')}" if ok else f"HTTP {status}")
    return ok


@check("usable models are listed")
def models(gw, wanted):
    status, body = gw.json("GET", "/api/models?available_only=true")
    if status != 200:
        record("usable models are listed", "FAIL", f"HTTP {status}: {body}")
        return None
    chat = [m for m in body if m.get("category") != "embedding"]
    local = [m for m in chat if m["is_local"]]
    if not chat:
        record("usable models are listed", "FAIL", "none - start Ollama or add a provider key")
        return None
    record("usable models are listed", "PASS", f"{len(local)} local, {len(chat) - len(local)} cloud")
    if wanted:
        return wanted
    return (local or chat)[0]["id"]


@check("plain answer")
def plain(gw, model):
    marker = uuid.uuid4().hex[:6]
    status, body = gw.json("POST", "/api/v1/chat/completions", {
        "model": model, "max_tokens": 60, "temperature": 0,
        "messages": [{"role": "user", "content": f"Reply with only this code and nothing else: {marker}"}]})
    content = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    ok = status == 200 and marker in content and body.get("request_id")
    record("plain answer", "PASS" if ok else "FAIL",
           f"{body.get('model')} in {body.get('latency_ms', 0) / 1000:.1f} s, {body.get('usage', {}).get('total_tokens')} tokens"
           if ok else f"HTTP {status}: {str(body)[:160]}")
    return body if ok else None


@check("repeat request is served from cache")
def cache(gw, model):
    req = {"model": model, "max_tokens": 30, "temperature": 0,
           "messages": [{"role": "user", "content": f"Say OK. ({uuid.uuid4().hex[:6]})"}]}
    _, first = gw.json("POST", "/api/v1/chat/completions", req)
    _, second = gw.json("POST", "/api/v1/chat/completions", req)
    ok = first.get("cached") is False and second.get("cached") is True and second.get("cost_usd") == 0
    record("repeat request is served from cache", "PASS" if ok else "FAIL",
           "" if ok else f"cached flags: {first.get('cached')} then {second.get('cached')}")


@check("streamed answer")
def streaming(gw, model):
    events, done, first = gw.stream({"model": model, "max_tokens": 80,
                                     "messages": [{"role": "user", "content": "Count from one to five in words."}]})
    chunks = [e for e in events if e.get("choices")]
    usage = [e for e in events if e.get("usage")]
    problems = []
    if not done: problems.append("no [DONE]")
    if not text_of(events).strip(): problems.append("no text")
    if not usage: problems.append("no usage event")
    if chunks and chunks[0]["object"] != "chat.completion.chunk": problems.append("wrong object type")
    if chunks and chunks[0]["choices"][0]["delta"].get("role") != "assistant": problems.append("first delta has no role")
    if not any(c["choices"][0].get("finish_reason") for c in chunks): problems.append("no finish_reason")
    if any(e.get("error") for e in events): problems.append(f"error event: {[e['error'] for e in events if e.get('error')]}")
    detail = (f"{len(chunks)} chunks, first text after {first:.1f} s, "
              f"{usage[0]['usage'].get('total_tokens')} tokens" if not problems else "; ".join(problems))
    record("streamed answer", "FAIL" if problems else "PASS", detail)
    return usage[0].get("request_id") if usage else None


@check("tool call and tool result")
def tools(gw, model):
    question = [{"role": "user", "content": "What is the weather in Abu Dhabi right now? Use the get_weather tool."}]
    status, body = gw.json("POST", "/api/v1/chat/completions", {
        "model": model, "max_tokens": 500, "temperature": 0, "messages": question, "tools": [WEATHER]})
    message = (body.get("choices") or [{}])[0].get("message", {})
    calls = message.get("tool_calls") or []
    if status != 200:
        record("tool call and tool result", "FAIL", f"HTTP {status}: {str(body)[:160]}")
        return
    if not calls:
        record("tool call and tool result", "SKIP", f"{body.get('model')} answered in text instead of calling the tool")
        return
    call = calls[0]
    args = json.loads(call["function"]["arguments"])
    history = question + [{"role": "assistant", "content": message.get("content"), "tool_calls": calls},
                          {"role": "tool", "tool_call_id": call["id"], "content": "31 degrees Celsius, clear sky"}]
    status2, final = gw.json("POST", "/api/v1/chat/completions", {
        "model": model, "max_tokens": 300, "temperature": 0, "messages": history, "tools": [WEATHER]})
    answer = (final.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    ok = (call["function"]["name"] == "get_weather" and "city" in args and call["id"]
          and body["choices"][0]["finish_reason"] == "tool_calls" and status2 == 200 and "31" in answer)
    record("tool call and tool result", "PASS" if ok else "FAIL",
           f"called get_weather({args.get('city')}), then answered using the result" if ok
           else f"call={call}, final HTTP {status2}: {answer[:120]!r}")


@check("streamed tool call")
def tools_streamed(gw, model):
    events, done, _ = gw.stream({"model": model, "max_tokens": 500, "temperature": 0, "tools": [WEATHER],
                                 "messages": [{"role": "user", "content": "Weather in Dubai? Use the get_weather tool."}]})
    deltas = [d for e in events if e.get("choices")
              for d in (e["choices"][0].get("delta") or {}).get("tool_calls") or []]
    if not deltas:
        record("streamed tool call", "SKIP", "the model answered in text instead of calling the tool")
        return
    name = "".join(d.get("function", {}).get("name") or "" for d in deltas)
    args = "".join(d.get("function", {}).get("arguments") or "" for d in deltas)
    finish = [e["choices"][0]["finish_reason"] for e in events if e.get("choices") and e["choices"][0].get("finish_reason")]
    ok = name == "get_weather" and "city" in json.loads(args) and finish == ["tool_calls"] and done
    record("streamed tool call", "PASS" if ok else "FAIL", f"{name}{args}" if ok else f"name={name!r} args={args!r} finish={finish}")


@check("ensemble picks a specialist and streams")
def ensemble(gw):
    events, done, _ = gw.stream({"model": "ensemble/smart", "max_tokens": 120,
                                 "messages": [{"role": "user", "content": "Write a one-line Python function that reverses a string."}]})
    usage = [e for e in events if e.get("usage")]
    chunks = [e for e in events if e.get("choices") and (e["choices"][0].get("delta") or {}).get("content")]
    ok = done and len(chunks) > 1 and usage and usage[0]["usage"].get("total_tokens", 0) > 0
    record("ensemble picks a specialist and streams", "PASS" if ok else "FAIL",
           f"{usage[0]['model']}, {len(chunks)} chunks" if ok else f"{len(chunks)} chunks, done={done}, events={str(events[-2:])[:200]}")


@check("feedback by request id")
def feedback(gw, request_id):
    if not request_id:
        record("feedback by request id", "SKIP", "no request id from the streamed answer")
        return
    status, body = gw.json("POST", "/api/v1/learning/feedback", {"request_id": request_id, "positive": True})
    ok = status == 200 and body.get("recorded") and body.get("model")
    record("feedback by request id", "PASS" if ok else "FAIL", f"credited {body.get('model')}" if ok else f"HTTP {status}: {body}")


@check("usage is counted")
def usage(gw):
    status, body = gw.json("GET", "/api/usage")
    ok = status == 200 and body.get("total_requests", 0) >= 3 and body.get("total_tokens", 0) > 0
    record("usage is counted", "PASS" if ok else "FAIL",
           f"{body.get('total_requests')} requests, {body.get('total_tokens')} tokens, ${body.get('total_cost_usd')}")


@check("an unknown model name still gets an answer")
def unknown_model(gw):
    status, body = gw.json("POST", "/api/v1/chat/completions", {
        "model": "ollama/this-model-does-not-exist", "max_tokens": 20,
        "messages": [{"role": "user", "content": "Say OK."}]})
    ok = status == 200 and body.get("model") != "ollama/this-model-does-not-exist"
    record("an unknown model name still gets an answer", "PASS" if ok else "FAIL",
           f"routed to {body.get('model')}" if ok else f"HTTP {status}")


@check("requests that are not from this machine are refused")
def security(gw):
    if gw.key:
        status, _ = gw.json("GET", "/api/usage", headers={"Authorization": "Bearer wrong-key"})
        record("a wrong access key is refused", "PASS" if status == 401 else "FAIL", f"HTTP {status}")
        return
    probes = {
        "through a tunnel or proxy": {"X-Forwarded-For": "203.0.113.9"},
        "from a web page on another site": {"Origin": "https://evil.example"},
        "addressed to another hostname": {"Host": "attacker.example:8200"},
    }
    for label, extra in probes.items():
        read, _ = gw.json("GET", "/api/usage", headers=extra)
        write, _ = gw.json("POST", "/api/cache/clear", headers=extra)
        ok = read == 401 and write == 401
        record(f"refused: {label}", "PASS" if ok else "FAIL", "" if ok else f"read HTTP {read}, admin HTTP {write}")


@check("chat screen is served")
def screen(gw):
    status, headers, page = gw.call("GET", "/")
    js, _, _ = gw.call("GET", "/static/app.js")
    csp = headers.get("content-security-policy") or headers.get("Content-Security-Policy") or ""
    ok = status == 200 and b"Neural Brain" in page and js == 200 and "script-src 'self'" in csp
    record("chat screen is served", "PASS" if ok else "FAIL", "" if ok else f"page HTTP {status}, script HTTP {js}, policy {csp[:40]!r}")


@check("speech")
def speech(gw, audio_path, expect):
    status, caps = gw.json("GET", "/api/v1/audio/capabilities")
    if status != 200:
        record("speech backends are reported", "FAIL", f"HTTP {status}")
        return
    hears = [b["id"] for b in caps["stt"]]
    speaks = [b["id"] for b in caps["tts"]]
    record("speech backends are reported", "PASS", f"listening: {hears or 'none'}, speaking: {speaks or 'none'}")

    if not hears:
        record("speech to text", "SKIP", "no listening backend configured")
    elif not audio_path:
        record("speech to text", "SKIP", "pass --audio CLIP to test it")
    else:
        boundary = uuid.uuid4().hex
        clip = open(audio_path, "rb").read()
        name = audio_path.rsplit("/", 1)[-1]
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                f"Content-Type: application/octet-stream\r\n\r\n").encode() + clip + f"\r\n--{boundary}--\r\n".encode()
        status, out = gw.json("POST", "/api/v1/audio/transcriptions", raw=body,
                              content_type=f"multipart/form-data; boundary={boundary}")
        text = out.get("text", "")
        ok = status == 200 and text.strip() and (not expect or expect.lower() in text.lower())
        record("speech to text", "PASS" if ok else "FAIL",
               f"{out.get('backend')} in {out.get('latency_ms', 0) / 1000:.1f} s: {text[:70]!r}" if status == 200 else f"HTTP {status}: {out}")

    if not speaks:
        record("text to speech", "SKIP", "no speaking backend configured")
    else:
        status, headers, audio = gw.call("POST", "/api/v1/audio/speech", {"input": "Neural Brain can speak."})
        ok = status == 200 and len(audio) > 500
        record("text to speech", "PASS" if ok else "FAIL", f"{len(audio)} bytes" if ok else f"HTTP {status}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8200")
    p.add_argument("--key", default="", help="access key, if the gateway requires one")
    p.add_argument("--model", default="", help="model to test (default: the first usable local one)")
    p.add_argument("--tool-model", default="", help="model for the tool-calling checks (default: --model)")
    p.add_argument("--audio", default="", help="an audio clip to transcribe")
    p.add_argument("--expect", default="", help="text the transcript should contain")
    p.add_argument("--timeout", type=int, default=300)
    args = p.parse_args()
    gw = Gateway(args.url, args.key, args.timeout)

    print(f"Neural Brain smoke test against {gw.url}\n")
    if not health(gw):
        print("\nThe gateway did not answer. Is it running?")
        return 1
    model = models(gw, args.model)
    screen(gw)
    security(gw)
    if model:
        print(f"      testing with {model}")
        plain(gw, model)
        cache(gw, model)
        request_id = streaming(gw, model)
        feedback(gw, request_id)
        tools(gw, args.tool_model or model)
        tools_streamed(gw, args.tool_model or model)
        ensemble(gw)
        unknown_model(gw)
        usage(gw)
    speech(gw, args.audio, args.expect)

    counts = {s: sum(1 for _, st, _ in results if st == s) for s in ("PASS", "FAIL", "SKIP")}
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
