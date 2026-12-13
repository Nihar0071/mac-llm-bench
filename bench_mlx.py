"""Decode speed of the MLX port at OpenCode's context (~6.5k tokens), same procedure as bench_decode.py.

  .venv/bin/python bench_mlx.py [--cache-gb 6] [--short]
"""
import json, time, argparse
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
import serve_qwen4 as V

ap = argparse.ArgumentParser()
ap.add_argument("--cache-gb", type=float, default=6.0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--short", action="store_true")
a = ap.parse_args()
m = M.Qwen4MLX(a.cache_gb, a.threads)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")
if a.short:
    msgs, tools = [{"role": "user", "content": "Write a short story about a lighthouse keeper."}], None
else:
    req = json.load(open("fixtures/opencode_request.json"))
    msgs, tools = req["messages"], req["tools"]
ids = tok(tok.apply_chat_template(V.normalize_messages(msgs), tools=tools, tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
cache = m.new_cache()
m.experts.reset_stats()
t = time.perf_counter()
nxt = int(mx.argmax(m.forward(ids, cache)[-1]).item())
print(f"prefill {len(ids)} tokens: {time.perf_counter() - t:.1f}s, read {m.experts.misses * M.EXPERT_BYTES / 1e9:.1f} GB")

def run(n):
    global nxt
    out = []
    for _ in range(n):
        out.append(nxt)
        nxt = int(mx.argmax(m.forward([nxt], cache)[-1]).item())
    return out

run(16)
m.experts.reset_stats()
t = time.perf_counter()
gen = run(a.steps)
dt = time.perf_counter() - t
e = m.experts
print(f"decode: {a.steps / dt:.2f} tok/s ({dt / a.steps * 1000:.0f} ms/token), hit rate {e.hits / (e.hits + e.misses):.2f}, "
      f"SSD reads {e.read_seconds / a.steps * 1000:.0f} ms/token, {e.misses / a.steps:.0f} misses/token, "
      f"prefetch used {e.pf_used / a.steps:.0f} of {e.pf_issued / a.steps:.0f} issued/token, MLX memory {mx.get_active_memory() / 2**30:.1f} GB (peak {mx.get_peak_memory() / 2**30:.1f})")
print("text:", repr(tok.decode(gen)[:160]))
