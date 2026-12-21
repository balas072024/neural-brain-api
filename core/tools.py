"""
Tool (function) calling, translated between the OpenAI wire format - which is
what this gateway speaks to its clients - and each provider's own format.

Client side, always OpenAI style:
  request   tools=[{"type": "function", "function": {name, description, parameters}}]
            messages may include {"role": "assistant", "tool_calls": [...]}
            and {"role": "tool", "tool_call_id": ..., "content": ...}
  response  tool_calls=[{"id", "type": "function",
                         "function": {"name", "arguments": "<json string>"}}]

Bare tool definitions ({name, description, parameters}) and Anthropic-style
ones ({name, description, input_schema}) are accepted too and normalised.
"""
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def _args_to_str(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments if arguments is not None else {})


def _args_to_obj(arguments: Any) -> Dict:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or "{}")
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (ValueError, TypeError):
        return {}


# ── tool definitions ──

def normalize_tools(tools: Optional[List[Dict]]) -> List[Dict]:
    """Any accepted shape -> OpenAI shape. Entries without a name are dropped."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name:
            continue
        spec = {"name": name,
                "parameters": fn.get("parameters") or fn.get("input_schema")
                or {"type": "object", "properties": {}}}
        if fn.get("description"):
            spec["description"] = fn["description"]
        if "strict" in fn:
            spec["strict"] = fn["strict"]
        out.append({"type": "function", "function": spec})
    return out


def to_anthropic_tools(tools: Optional[List[Dict]]) -> List[Dict]:
    out = []
    for t in normalize_tools(tools):
        fn = t["function"]
        tool = {"name": fn["name"], "input_schema": fn["parameters"]}
        if fn.get("description"):
            tool["description"] = fn["description"]
        out.append(tool)
    return out


def to_anthropic_tool_choice(choice: Any) -> Optional[Dict]:
    if choice in (None, "", "auto"):
        return None  # provider default
    if choice == "required":
        return {"type": "any"}
    if choice == "none":
        return {"type": "none"}
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name") or choice.get("name")
        if name:
            return {"type": "tool", "name": name}
    return None


# ── message history ──

def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)


def to_anthropic_messages(messages: List[Dict], system: str = "") -> Tuple[List[Dict], str]:
    """OpenAI-style history -> (Anthropic messages, system prompt).

    - system/developer messages move to the top-level system prompt
    - assistant tool_calls become tool_use blocks
    - tool results become tool_result blocks in a user turn; consecutive
      results share one turn, as Anthropic requires
    """
    system_parts = [system] if system else []
    out: List[Dict] = []
    for msg in messages or []:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role in ("system", "developer"):
            text = _text_of(content)
            if text:
                system_parts.append(text)
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""),
                     "content": _text_of(content)}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                    and all(b.get("type") == "tool_result" for b in out[-1]["content"]):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif role == "assistant" and msg.get("tool_calls"):
            blocks = []
            text = _text_of(content)
            if text:
                blocks.append({"type": "text", "text": text})
            for call in msg["tool_calls"]:
                fn = call.get("function", {})
                blocks.append({"type": "tool_use", "id": call.get("id") or new_call_id(),
                               "name": fn.get("name", ""),
                               "input": _args_to_obj(fn.get("arguments"))})
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": "assistant" if role == "assistant" else "user",
                        "content": content if content is not None else ""})
    return out, "\n\n".join(system_parts)


def to_ollama_messages(messages: List[Dict]) -> List[Dict]:
    """Ollama wants tool-call arguments as objects, not JSON strings."""
    out = []
    for msg in messages or []:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            m = dict(msg)
            m["content"] = _text_of(msg.get("content"))
            m["tool_calls"] = [{"function": {
                "name": c.get("function", {}).get("name", ""),
                "arguments": _args_to_obj(c.get("function", {}).get("arguments")),
            }} for c in msg["tool_calls"]]
            out.append(m)
        else:
            out.append(msg)
    return out


# ── tool calls coming back ──

def from_anthropic_blocks(blocks: List[Dict]) -> List[Dict]:
    return [{"id": b.get("id") or new_call_id(), "type": "function",
             "function": {"name": b.get("name", ""), "arguments": _args_to_str(b.get("input"))}}
            for b in blocks or [] if b.get("type") == "tool_use"]


def from_ollama_calls(calls: Optional[List[Dict]]) -> List[Dict]:
    return [{"id": c.get("id") or new_call_id(), "type": "function",
             "function": {"name": c.get("function", {}).get("name", ""),
                          "arguments": _args_to_str(c.get("function", {}).get("arguments"))}}
            for c in calls or []]


def from_openai_calls(calls: Optional[List[Dict]]) -> List[Dict]:
    return [{"id": c.get("id") or new_call_id(), "type": "function",
             "function": {"name": c.get("function", {}).get("name", ""),
                          "arguments": _args_to_str(c.get("function", {}).get("arguments"))}}
            for c in calls or []]


class ToolCallAssembler:
    """Rebuild complete tool calls from streamed OpenAI-style deltas."""

    def __init__(self):
        self._calls: Dict[int, Dict] = {}

    def add(self, deltas: List[Dict]):
        for d in deltas or []:
            idx = d.get("index", 0)
            call = self._calls.setdefault(idx, {"id": "", "type": "function",
                                                "function": {"name": "", "arguments": ""}})
            if d.get("id"):
                call["id"] = d["id"]
            fn = d.get("function") or {}
            if fn.get("name"):
                call["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                call["function"]["arguments"] += fn["arguments"]

    def result(self) -> List[Dict]:
        out = []
        for idx in sorted(self._calls):
            call = self._calls[idx]
            call["id"] = call["id"] or new_call_id()
            call["function"]["arguments"] = call["function"]["arguments"] or "{}"
            out.append(call)
        return out

    def __bool__(self):
        return bool(self._calls)
