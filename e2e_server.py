"""End-to-end checks of whichever server is on :8000 (Rust qwen-serve or serve_qwen4.py).

  .venv/bin/python e2e_server.py
Streaming, tool calls, concurrent requests, a client that disconnects mid-stream.
"""
import json, time, threading, http.client

HOST, PORT = "127.0.0.1", 8000


def post(body, stream=False, stop_after=None):
    """Returns (text, tool_calls, finish, usage, seconds, first-token seconds)."""
    c = http.client.HTTPConnection(HOST, PORT, timeout=900)
    body = dict(body, model="qwen4-35b-a3b-bf16", stream=stream)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        d = json.loads(r.read())
        ch = d["choices"][0]
        return ch["message"].get("content"), ch["message"].get("tool_calls"), ch["finish_reason"], d["usage"], time.time() - t0, None
    text, calls, finish, usage, first, n = "", [], None, None, None, 0
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        d = json.loads(data)
        delta = d["choices"][0]["delta"]
        if delta.get("content"):
            first = first or time.time() - t0
            text += delta["content"]
            n += 1
        calls += delta.get("tool_calls") or []
        finish = d["choices"][0]["finish_reason"] or finish
        usage = d.get("usage") or usage
        if stop_after and n >= stop_after:
            c.close()  # client goes away mid-stream
            return text, calls, "client closed", usage, time.time() - t0, first
    return text, calls, finish, usage, time.time() - t0, first


weather = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                           "required": ["city"]}}}]

print("1. streaming tool call")
text, calls, finish, usage, dt, _ = post({"messages": [{"role": "user", "content": "What is the weather in Paris for the next 3 days? Use the tool."}],
                                          "tools": weather, "max_tokens": 120, "temperature": 0}, stream=True)
print(f"   finish={finish}, calls={[(c['function']['name'], json.loads(c['function']['arguments'])) for c in calls]}, "
      f"text={text!r}, {dt:.1f}s")
assert finish == "tool_calls" and calls and json.loads(calls[0]["function"]["arguments"]).get("days") == 3

print("2. non-streaming answer")
text, calls, finish, usage, dt, _ = post({"messages": [{"role": "user", "content": "Name three primary colors, comma-separated."}],
                                          "max_tokens": 30, "temperature": 0})
print(f"   finish={finish}, text={text!r}, usage={usage}, {dt:.1f}s")
assert finish == "stop" and text

print("3. client disconnects after 5 chunks, then a normal request still works")
text, *_ = post({"messages": [{"role": "user", "content": "Count from 1 to 200, one number per line."}], "max_tokens": 600}, stream=True, stop_after=5)
print(f"   got {text!r} before closing")
text, calls, finish, *_ = post({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 5, "temperature": 0})
print(f"   next request: {text!r}, finish={finish}")

print("4. four streaming requests at once")
qs = ["Write a haiku about the sea.", "Explain recursion in two sentences.",
      "List four planets.", "Write a Python one-liner that reverses a string."]
out = [None] * 4
def run(i):
    out[i] = post({"messages": [{"role": "user", "content": qs[i]}], "max_tokens": 60, "temperature": 0}, stream=True)
t0 = time.time()
th = [threading.Thread(target=run, args=(i,)) for i in range(4)]
[t.start() for t in th]
[t.join() for t in th]
total = sum(o[3]["completion_tokens"] for o in out)
for q, o in zip(qs, out):
    print(f"   {q[:40]!r:44s} finish={o[2]}, {o[3]['completion_tokens']} tokens, first text {o[5]:.1f}s: {o[0][:50]!r}")
print(f"   all four done in {time.time() - t0:.1f}s, {total} tokens")
