"""Serving benchmark over HTTP: the same workloads against whichever server is on :8000.
Run once per server, each freshly started, then compare the JSON files.

  .venv/bin/python bench_server.py --label rust      # writes bench_server_rust.json
  .venv/bin/python bench_server.py --label python

Workloads (greedy, 128 new tokens each):
  1. one agent request: OpenCode's 6.5k-token prompt (first request: nothing cached)
  2. four agent requests at once: same system prompt + tools, four different tasks (like parallel subagents)
  3. four unrelated short chats at once
"""
import json, time, argparse, threading, http.client

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--max-tokens", type=int, default=128)
a = ap.parse_args()


def post(msgs, tools=None):
    c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=1800)
    body = {"model": "qwen4-35b-a3b-bf16", "messages": msgs, "max_tokens": a.max_tokens, "temperature": 0,
            "stream": True}
    if tools:
        body["tools"] = tools
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    first, usage = None, None
    for line in c.getresponse():
        line = line.decode().strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        d = json.loads(line[5:])
        delta = d["choices"][0]["delta"]
        if first is None and (delta.get("content") or delta.get("tool_calls")):
            first = time.time() - t0
        usage = d.get("usage") or usage
    end = time.time() - t0
    return {"first_token_s": round(first or end, 2), "total_s": round(end, 2), "tokens": usage["completion_tokens"],
            "prompt_tokens": usage["prompt_tokens"], "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"]}


def together(jobs):
    out = [None] * len(jobs)
    def run(i):
        out[i] = post(*jobs[i])
    t0 = time.time()
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
    for t in th:
        t.start()
        time.sleep(0.05)  # arrival order fixed
    for t in th:
        t.join()
    wall = time.time() - t0
    toks = sum(o["tokens"] for o in out)
    return {"wall_s": round(wall, 1), "tokens": toks, "total_tok_s": round(toks / wall, 2),
            "first_token_s_mean": round(sum(o["first_token_s"] for o in out) / len(out), 1),
            "first_token_s_max": round(max(o["first_token_s"] for o in out), 1), "requests": out}


req = json.load(open("fixtures/opencode_request.json"))
base, tools = req["messages"][:-1], req["tools"]
tasks = ["Fix the bug in calc.py.", "Add type hints to every function in stats.py.",
         "Write pytest tests for calc.py.", "Explain what stats.py does, briefly."]
chats = ["Write a short story about a lighthouse keeper.", "Why did the Roman Empire fall? Give three reasons.",
         "Write a SQL query that finds the top 5 customers by total order value.",
         "Explain how a hash map works to a beginner."]

res = {"label": a.label}
res["one_agent"] = together([(req["messages"], tools)])
print(f"1. one agent request: {res['one_agent']}")
res["four_agents"] = together([(base + [{"role": "user", "content": t}], tools) for t in tasks])
print(f"2. four agents: wall {res['four_agents']['wall_s']}s, {res['four_agents']['total_tok_s']} tok/s total, "
      f"first token mean {res['four_agents']['first_token_s_mean']}s max {res['four_agents']['first_token_s_max']}s")
res["four_chats"] = together([([{"role": "user", "content": q}], None) for q in chats])
print(f"3. four chats: wall {res['four_chats']['wall_s']}s, {res['four_chats']['total_tok_s']} tok/s total, "
      f"first token mean {res['four_chats']['first_token_s_mean']}s max {res['four_chats']['first_token_s_max']}s")
json.dump(res, open(f"bench_server_{a.label}.json", "w"), indent=1)
