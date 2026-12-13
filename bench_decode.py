"""Decode speed at a realistic agent context: OpenCode's first request (~6.5k tokens incl. 12 tools).

  .venv/bin/python bench_decode.py [--cache-gb 6] [--profile]

Prefills the saved OpenCode prompt, warms up, then times untouched decode steps (true speed) and, with
--profile, a second run with GPU syncs around each part (shows where time goes, but runs slower).
"""
import os, sys, json, time, argparse, collections
import torch
from transformers.cache_utils import DynamicCache
import stream_qwen4 as S
import serve_qwen4 as V

ap = argparse.ArgumentParser()
ap.add_argument("--cache-gb", type=float, default=6.0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--short", action="store_true", help="short chat prompt instead of the OpenCode one")
ap.add_argument("--profile", action="store_true")
a = ap.parse_args()

model, store, ngram, tok, tc = S.build(a.cache_gb, a.threads)
if a.short:
    msgs, tools = [{"role": "user", "content": "Write a short story about a lighthouse keeper."}], None
else:
    req = json.load(open("fixtures/opencode_request.json"))
    msgs, tools = req["messages"], req["tools"]
text = tok.apply_chat_template(V.normalize_messages(msgs), tools=tools, tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
ids = tok(text, add_special_tokens=False).input_ids
cache = DynamicCache(config=tc)
t = time.perf_counter()
with torch.no_grad():
    for s in range(0, len(ids), 4096):
        out = model(input_ids=torch.tensor([ids[s:s + 4096]], device=S.DEV), cache=cache, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1)
    torch.mps.synchronize()
print(f"prefill {len(ids)} tokens: {time.perf_counter() - t:.1f}s")


def run(n):
    global nxt
    gen = []
    with torch.no_grad():
        for _ in range(n):
            gen.append(nxt.item())
            out = model(input_ids=nxt.view(1, 1), cache=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1)
        torch.mps.synchronize()
    return gen

run(16)  # warm-up
store.reset_stats()
t = time.perf_counter()
gen = run(a.steps)
dt = time.perf_counter() - t
tot = store.hits + store.misses
print(f"decode: {a.steps / dt:.2f} tok/s ({dt / a.steps * 1000:.0f} ms/token), hit rate {store.hits / tot:.2f}, "
      f"SSD reads {store.read_seconds / a.steps * 1000:.0f} ms/token, {store.misses / a.steps:.0f} expert misses/token, "
      f"footprint {S.footprint_gb():.1f} GB")
print(f"prefetch: issued {store.pf_issued / a.steps:.1f}/token, used {store.pf_used / a.steps:.1f}/token "
      f"of {store.misses / a.steps:.1f} misses")
print("text:", repr(tok.decode(gen)[:160]))

if a.profile:
    acc = collections.defaultdict(float)
    def wrap(mod, name):
        f = mod.forward
        def g(*x, **k):
            torch.mps.synchronize(); t0 = time.perf_counter()
            r = f(*x, **k); torch.mps.synchronize(); acc[name] += time.perf_counter() - t0
            return r
        mod.forward = g
    for L in model.model.layers:
        wrap(L.mlp.experts, "routed experts (incl. SSD)")
        wrap(L.mlp.shared_expert, "shared expert"); wrap(L.mlp.gate, "router")
        wrap(L.linear_attn if L.layer_type == "linear_attention" else L.self_attn, L.layer_type)
        wrap(L.attn_hyper_connection, "hyper-connections"); wrap(L.mlp_hyper_connection, "hyper-connections")
        if L.ple is not None:
            wrap(L.ple, "n-gram PLE")
    wrap(model.lm_head, "lm_head")
    store.reset_stats()
    t = time.perf_counter()
    run(24)
    total = (time.perf_counter() - t) / 24
    print(f"\nprofiled step: {total * 1000:.0f} ms")
    for k in ("read_seconds", "copy_seconds"):
        if hasattr(store, k):
            print(f"  {'  of which ' + k:34s} {getattr(store, k) / 24 * 1000:6.1f} ms")
    for k, v in sorted(acc.items(), key=lambda x: -x[1]):
        print(f"  {k:34s} {v / 24 * 1000:6.1f} ms")
    print(f"  {'everything else':34s} {(total - sum(acc.values()) / 24) * 1000:6.1f} ms")
