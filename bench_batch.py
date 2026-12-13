"""Batched passes vs one sequence at a time (step 2 of the serving engine).

Decode: N conversations generating at once, one pass per step for all of them, vs. the same conversations one
at a time (what the server did before: requests queue, so total throughput = one conversation's speed).
  - "agents": OpenCode's 6.5k-token system prompt + tools, each with a different task (like parallel subagents)
  - "chats": short unrelated chats
Prefill: N new prompts in one pass vs. one after another.

  .venv/bin/python bench_batch.py            # writes bench_batch_results.json
"""
import json, time, argparse
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
import serve_qwen4 as V
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--warmup", type=int, default=8)
ap.add_argument("--cache-gb", type=float, default=6.0)
a = ap.parse_args()

m = M.Qwen4MLX(a.cache_gb, 8)
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")
E = m.experts
cp = M.Qwen4MLX.copy_cache
results = {"decode": [], "prefill": []}


def chat(msgs, tools=None):
    return tok(tok.apply_chat_template(V.normalize_messages(msgs), tools=tools, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids


def stats():
    return E.misses, E.read_seconds


# ------------------------------------------------------------------ contexts
req = json.load(open("fixtures/opencode_request.json"))
tasks = ["Fix the bug in calc.py.", "Add type hints to every function in stats.py.",
         "Write pytest tests for calc.py.", "Explain what stats.py does, briefly."]
agents = [chat(req["messages"][:-1] + [{"role": "user", "content": t}], req["tools"]) for t in tasks]
chats = [chat([{"role": "user", "content": q}]) for q in [
    "Write a short story about a lighthouse keeper.",
    "Write a Python function for the n-th Fibonacci number and explain it.",
    "Why did the Roman Empire fall? Give three reasons.",
    "Write a SQL query that finds the top 5 customers by total order value."]]


def prefill_group(prompts):
    """Shared prefix once, then the different endings together in one pass."""
    n = min(V_common(prompts), min(len(p) for p in prompts) - 1)
    base = m.new_cache()
    if n:
        m.forward(prompts[0][:n], base)
    caches = [cp(base) for _ in prompts]
    out = m.forward_batch([(p[n:], c, ()) for p, c in zip(prompts, caches)])
    return caches, [int(mx.argmax(out[i]).item()) for i in range(len(prompts))]


def V_common(ps):
    n = 0
    while all(len(p) > n for p in ps) and len({p[n] for p in ps}) == 1:
        n += 1
    return n


def decode(caches, first, steps):
    """steps of batched decode for len(caches) sequences; returns seconds, misses, read seconds."""
    nxt = list(first)
    for _ in range(a.warmup):
        out = m.forward_batch([([t], c, ()) for t, c in zip(nxt, caches)])
        nxt = [int(x) for x in np.array(mx.argmax(out, axis=-1))]
    m0, r0 = stats()
    t = time.perf_counter()
    for _ in range(steps):
        out = m.forward_batch([([t_], c, ()) for t_, c in zip(nxt, caches)])
        nxt = [int(x) for x in np.array(mx.argmax(out, axis=-1))]
    dt = time.perf_counter() - t
    m1, r1 = stats()
    return dt, m1 - m0, r1 - r0


for name, prompts in (("agents", agents), ("chats", chats)):
    caches0, first0 = prefill_group(prompts)
    print(f"\n{name}: contexts of {[len(p) for p in prompts]} tokens")
    solo_rate = None
    for N in (1, 2, 3, 4):
        if N == 1:  # each conversation alone, averaged: today's throughput
            dts, mis, rds = zip(*[decode([cp(caches0[i])], [first0[i]], a.steps) for i in range(len(prompts))])
            dt, miss, rd, steps = sum(dts), sum(mis), sum(rds), a.steps * len(prompts)
        else:
            dt, miss, rd = decode([cp(c) for c in caches0[:N]], first0[:N], a.steps)
            steps = a.steps
        ms = dt / steps * 1000
        total = N * steps / dt
        solo_rate = solo_rate or total
        row = {"workload": name, "sequences": N, "ms_per_step": round(ms, 1), "total_tok_s": round(total, 2),
               "per_sequence_tok_s": round(total / N, 2), "speedup_vs_one_at_a_time": round(total / solo_rate, 2),
               "ssd_ms_per_step": round(rd / steps * 1000, 1), "expert_reads_per_step": round(miss / steps, 1),
               "gb_read_per_token": round(miss / steps * M.EXPERT_BYTES / 1e9 / N, 2)}
        results["decode"].append(row)
        print(f"  {N} at once: {ms:5.0f} ms/step, total {total:5.2f} tok/s ({total / solo_rate:.2f}x), "
              f"each {total / N:5.2f} tok/s, SSD {row['ssd_ms_per_step']:4.0f} ms/step, "
              f"{row['expert_reads_per_step']:4.0f} expert reads/step ({row['gb_read_per_token']} GB per token)")

# ------------------------------------------------------------------ prefill: new prompts together vs one by one
src = open("mlx_qwen4.py").read()
docs = [chat([{"role": "user", "content": f"Review this code:\n```python\n{src[i * 5000 : (i + 1) * 5000]}\n```"}])
        for i in range(4)]
print(f"\nprefill: prompts of {[len(d) for d in docs]} tokens")
for N in (2, 4):
    m0, _ = stats(); t = time.perf_counter()
    for d in docs[:N]:
        m.forward(d, m.new_cache())
    seq_s = time.perf_counter() - t; m1, _ = stats()
    t = time.perf_counter()
    m.forward_batch([(d, m.new_cache(), ()) for d in docs[:N]])
    bat_s = time.perf_counter() - t; m2, _ = stats()
    row = {"prompts": N, "tokens": sum(len(d) for d in docs[:N]), "one_by_one_s": round(seq_s, 1),
           "together_s": round(bat_s, 1), "one_by_one_gb_read": round((m1 - m0) * M.EXPERT_BYTES / 1e9, 1),
           "together_gb_read": round((m2 - m1) * M.EXPERT_BYTES / 1e9, 1)}
    results["prefill"].append(row)
    print(f"  {N} prompts ({row['tokens']} tokens): one by one {seq_s:.1f}s ({row['one_by_one_gb_read']} GB read), "
          f"together {bat_s:.1f}s ({row['together_gb_read']} GB read)")

results["peak_mlx_memory_gb"] = round(mx.get_peak_memory() / 2**30, 1)
json.dump(results, open("bench_batch_results.json", "w"), indent=1)
print(f"\npeak MLX memory {results['peak_mlx_memory_gb']} GB; saved bench_batch_results.json")
