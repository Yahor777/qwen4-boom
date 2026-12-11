#!/usr/bin/env python3
"""Shared streaming OpenAI chat helper with optional auth headers."""

import json
import socket
import time
import urllib.request


def stream_chat(url, payload, timeout, headers=None):
    """Run one streaming chat request and return (final_data, text, ttft_s, event_intervals, wall_s)."""
    wire = dict(payload)
    wire["stream"] = True
    wire.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(wire).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=request_headers)
    started = time.perf_counter()
    first_content_s = None
    last_content_t = None
    intervals = []
    text_parts = []
    reasoning_parts = []
    final = {}
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            final.update({k: v for k, v in obj.items() if k in ("usage", "timings", "model", "created")})
            now = time.perf_counter()
            content = ""
            reasoning = ""
            choices = obj.get("choices") or []
            if choices:
                choice = choices[0]
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if isinstance(delta.get("content"), str):
                        content = delta["content"]
                    if isinstance(delta.get("reasoning_content"), str):
                        reasoning = delta["reasoning_content"]
                elif isinstance(choice.get("text"), str):
                    content = choice["text"]
                elif isinstance(choice.get("message"), dict) and isinstance(choice["message"].get("content"), str):
                    content = choice["message"]["content"]
            if content or reasoning:
                if first_content_s is None:
                    first_content_s = now - started
                if last_content_t is not None:
                    intervals.append(now - last_content_t)
                last_content_t = now
                if content:
                    text_parts.append(content)
                if reasoning:
                    reasoning_parts.append(reasoning)
            if isinstance(obj.get("choices"), list) and obj["choices"]:
                final["last_choice"] = obj["choices"][0]
    if not saw_done:
        raise IOError("stream ended before terminal [DONE] event")
    final["reasoning_content"] = "".join(reasoning_parts)
    wall_s = time.perf_counter() - started
    return final, "".join(text_parts), first_content_s, intervals, wall_s



def assert_port_free(host, port):
    probe = socket.socket()
    probe.settimeout(1)
    try:
        if probe.connect_ex((host, int(port))) == 0:
            raise RuntimeError(f"port {port} is already accepting connections; refusing to validate another server")
    finally:
        probe.close()


def redact_command(cmd):
    redacted = []
    hide_next = False
    for item in cmd:
        text = str(item)
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
        else:
            redacted.append(text)
            hide_next = text == "--api-key"
    return redacted
