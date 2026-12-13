"""A/B decode speed of a model switch inside one process, alternating in short blocks so that machine drift
(other apps, thermals, page cache) hits both sides equally. Same prompt as bench_mlx.py (6.5k tokens).

  .venv/bin/python bench_ab.py --attr overlap      # m.overlap = False (A) vs True (B)
"""
import json, time, argparse
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
import serve_qwen4 as V
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--attr", default="overlap")
ap.add_argument("--blocks", type=int, default=10, help="blocks per side")
ap.add_argument("--block", type=int, default=24, help="tokens per block")
a = ap.parse_args()

m = M.Qwen4MLX(6.0, 8)
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")
req = json.load(open("fixtures/opencode_request.json"))
ids = tok(tok.apply_chat_template(V.normalize_messages(req["messages"]), tools=req["tools"], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
cache = m.new_cache()
nxt = int(mx.argmax(m.forward(ids, cache)[-1]).item())
for _ in range(16):
    nxt = int(mx.argmax(m.forward([nxt], cache)[-1]).item())
times = {False: [], True: []}
for i in range(2 * a.blocks):
    side = bool(i % 2) if (i // 2) % 2 == 0 else not bool(i % 2)  # ABBA ordering
    setattr(m, a.attr, side)
    t = time.perf_counter()
    for _ in range(a.block):
        nxt = int(mx.argmax(m.forward([nxt], cache)[-1]).item())
    times[side].append((time.perf_counter() - t) / a.block * 1000)
A, B = np.array(times[False]), np.array(times[True])
d = A - B
print(f"{a.attr}=False: {np.median(A):.1f} ms/token (median of {len(A)} blocks), {1000 / np.median(A):.2f} tok/s")
print(f"{a.attr}=True:  {np.median(B):.1f} ms/token, {1000 / np.median(B):.2f} tok/s")
print(f"difference: {np.mean(A) - np.mean(B):.1f} ms/token saved on average "
      f"({(np.mean(A) / np.mean(B) - 1) * 100:+.1f}% speed); B faster in {int((np.array(sorted(A)) > np.array(sorted(B))).sum())}/{len(A)} sorted pairs")
json.dump({"attr": a.attr, "A_ms": A.round(1).tolist(), "B_ms": B.round(1).tolist()}, open(f"bench_ab_{a.attr}.json", "w"))
