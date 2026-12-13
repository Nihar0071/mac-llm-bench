"""Where one generated token's time goes, at OpenCode's context (6.5k tokens), 8 experts.

  .venv/bin/python profile_decode.py      # writes profile_decode.json

Runs 3 x 48 decode steps:
  normal    as served: total time, waits at the 40 routing points, time blocked on SSD reads, the rest
  detailed  extra sync after each layer's experts: splits GPU time into "up to routing" (attention, norms,
            router) and "experts" (the part that could run while the SSD reads) - slightly slower itself
  no reads  QWEN_NOREAD: same work with the SSD skipped (wrong output, timing only)
"""
import os, json, time
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
import serve_qwen4 as V
from transformers import AutoTokenizer

STEPS = 48
m = M.Qwen4MLX(6.0, 8)
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")
req = json.load(open("fixtures/opencode_request.json"))
ids = tok(tok.apply_chat_template(V.normalize_messages(req["messages"]), tools=req["tools"], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
cache = m.new_cache()
nxt = int(mx.argmax(m.forward(ids, cache)[-1]).item())
E = m.experts


def run(mode):
    global nxt
    os.environ.pop("QWEN_NOREAD", None)
    if mode == "no reads":
        os.environ["QWEN_NOREAD"] = "1"
    for _ in range(8):  # warm up
        nxt = int(mx.argmax(m.forward([nxt], cache)[-1]).item())
    m.prof = {"router_wait": 0.0, "expert_get": 0.0, "expert_gpu": 0.0, "sync_after_experts": mode == "detailed"}
    E.reset_stats()
    final = 0.0
    t = time.perf_counter()
    for _ in range(STEPS):
        lg = m.forward([nxt], cache)[-1]
        t1 = time.perf_counter()
        nxt = int(mx.argmax(lg).item())  # waits for the last layer and the output head
        final += time.perf_counter() - t1
    total = time.perf_counter() - t
    p, m.prof = m.prof, None
    ms = lambda x: round(x / STEPS * 1000, 1)
    r = {"total_ms": ms(total), "tok_s": round(STEPS / total, 2),
         "ssd_read_ms": ms(E.read_seconds), "expert_lookup_ms": ms(p["expert_get"]),
         "wait_at_routing_ms": ms(p["router_wait"]), "wait_experts_ms": ms(p["expert_gpu"]),
         "wait_final_ms": ms(final), "expert_reads_per_token": round(E.misses / STEPS, 1)}
    r["python_and_dispatch_ms"] = round(r["total_ms"] - r["ssd_read_ms"] - r["expert_lookup_ms"] - r["wait_at_routing_ms"]
                                        - r["wait_experts_ms"] - r["wait_final_ms"], 1)
    return r


res = {"context_tokens": len(ids)}
for mode in ("normal", "detailed", "no reads"):
    res[mode] = run(mode)
    print(f"{mode:9s} {res[mode]}")
os.environ.pop("QWEN_NOREAD", None)

d = res["detailed"]
res["summary"] = {
    "ssd_ms": res["normal"]["ssd_read_ms"],
    "gpu_up_to_routing_ms": d["wait_at_routing_ms"],
    "gpu_experts_ms": d["wait_experts_ms"],
    "gpu_output_head_ms": d["wait_final_ms"],
    "cpu_other_ms": round(d["python_and_dispatch_ms"] + d["expert_lookup_ms"], 1),
    "overlap_ceiling_ms": round(min(res["normal"]["ssd_read_ms"], d["wait_experts_ms"]), 1),
}
print("summary", res["summary"])
json.dump(res, open("profile_decode.json", "w"), indent=1)
