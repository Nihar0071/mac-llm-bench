"""Batched passes (forward_batch) must give the same results as running each sequence alone.

  .venv/bin/python check_batch.py
"""
import json, time
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
import serve_qwen4 as V
from transformers import AutoTokenizer

m = M.Qwen4MLX(6.0, 8)
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")


def chat(msgs, tools=None):
    return tok(tok.apply_chat_template(V.normalize_messages(msgs), tools=tools, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids


def kl(a, b):
    la, lb = a - mx.logsumexp(a), b - mx.logsumexp(b)
    return float(mx.sum(mx.exp(la) * (la - lb)).item())


req = json.load(open("fixtures/opencode_request.json"))
prompts = {
    "opencode (agent, 6.5k)": chat(req["messages"], req["tools"]),
    "story": chat([{"role": "user", "content": "Write a short story about a lighthouse keeper."}]),
    "fibonacci": chat([{"role": "user", "content": "Write a Python function for the n-th Fibonacci number and explain it."}]),
}
names = list(prompts)

# 1. single-sequence path unchanged: perplexity on the same passage as quality_topk.py (was 3.44)
PROSE = ("The history of the bicycle spans more than two centuries. Early designs had no pedals, and riders "
         "pushed themselves along with their feet. Pedals were later attached to the front wheel, and by the "
         "end of the nineteenth century the safety bicycle, with two wheels of equal size and a chain driving "
         "the rear wheel, had become the standard design that is still used today.")
ids = tok(PROSE).input_ids
lg = m.forward(ids, m.new_cache(), last_only=False)
lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
print(f"single sequence, prose perplexity {np.exp(-mx.take_along_axis(lp[:-1], mx.array(ids[1:])[:, None], axis=-1).mean().item()):.2f} (before: 3.44)")

# 2. prefill alone vs two prompts in one pass
alone = {n: m.forward(prompts[n], c := m.new_cache()) for n in names[1:]}
both = m.forward_batch([(prompts[n], m.new_cache(), ()) for n in names[1:]])
for i, n in enumerate(names[1:]):
    print(f"prefill together vs alone, {n}: KL {kl(alone[n][-1], both[i]):.5f}")

# 3. decode: 3 sequences batched vs each alone, 12 steps, both fed the same tokens
caches = {}
first = {}
for n in names:
    c = m.new_cache()
    first[n] = int(mx.argmax(m.forward(prompts[n], c)[-1]).item())
    caches[n] = c
solo = {n: M.Qwen4MLX.copy_cache(caches[n]) for n in names}
batch = {n: M.Qwen4MLX.copy_cache(caches[n]) for n in names}
nxt = dict(first)
kls, agree = [], 0
for step in range(12):
    b = m.forward_batch([([nxt[n]], batch[n], ()) for n in names])
    for i, n in enumerate(names):
        s = m.forward([nxt[n]], solo[n])[-1]
        kls.append(kl(s, b[i]))
        agree += int(mx.argmax(s).item()) == int(mx.argmax(b[i]).item())
        nxt[n] = int(mx.argmax(s).item())
print(f"decode, 3 sequences batched vs alone over 12 steps: KL mean {np.mean(kls):.5f}, max {np.max(kls):.5f}, "
      f"same top token {agree}/{len(kls)}")

# 4. one sequence decoding while another's prompt is processed in the same pass
c_new, c_dec = m.new_cache(), M.Qwen4MLX.copy_cache(solo[names[0]])
alone_new = m.forward(prompts["fibonacci"], m.new_cache())[-1]
alone_dec = m.forward([nxt[names[0]]], M.Qwen4MLX.copy_cache(solo[names[0]]))[-1]
mixed = m.forward_batch([([nxt[names[0]]], c_dec, ()), (prompts["fibonacci"], c_new, ())])
print(f"mixed pass (decode + prompt): KL decode {kl(alone_dec, mixed[0]):.5f}, prompt {kl(alone_new, mixed[1]):.5f}")

# 5. quality, not just closeness: perplexity of a passage fed one token at a time, alone vs. batched with two
#    other sequences that are decoding at the same time (the batch rounds slightly differently, see RESULTS.md)
text = tok(PROSE + " " + PROSE.replace("bicycle", "steam engine").replace("pedals", "pistons")).input_ids
others = [(first[n], M.Qwen4MLX.copy_cache(caches[n])) for n in names[1:]]
def ppl(batched):
    c, nll, oth = m.new_cache(), [], [[t, M.Qwen4MLX.copy_cache(cc)] for t, cc in others]
    m.forward(text[:1], c)
    for i in range(1, len(text) - 1):
        if batched:
            out = m.forward_batch([([text[i]], c, ())] + [([o[0]], o[1], ()) for o in oth])
            for j, o in enumerate(oth):
                o[0] = int(mx.argmax(out[j + 1]).item())
            lg = out[0]
        else:
            lg = m.forward([text[i]], c)[-1]
        nll.append(float((mx.logsumexp(lg) - lg[text[i + 1]]).item()))
    return np.exp(np.mean(nll))
print(f"perplexity over {len(text) - 2} tokens decoded one at a time: alone {ppl(False):.3f}, in a batch of 3 {ppl(True):.3f}")
