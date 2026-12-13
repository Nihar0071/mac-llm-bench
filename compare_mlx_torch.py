"""Check the MLX port against the PyTorch/transformers version on OpenCode's 6.5k-token prompt.

Compares the next-token distributions (KL divergence) at the last 32 prompt positions and over 16 decode
steps on identical tokens. Both use small expert caches so the two fit in memory together.
"""
import json, sys, time
import numpy as np, torch, mlx.core as mx
import stream_qwen4 as S, serve_qwen4 as V, mlx_qwen4 as M
from transformers.cache_utils import DynamicCache

def kl(p_logits, q_logits):  # KL(p || q), rows are positions
    p = torch.log_softmax(torch.as_tensor(p_logits, dtype=torch.float32), -1)
    q = torch.log_softmax(torch.as_tensor(q_logits, dtype=torch.float32), -1)
    return (p.exp() * (p - q)).sum(-1)

tmodel, tstore, _, tok, tc = S.build(1.8, 8)
m = M.Qwen4MLX(1.8, 8)
short = "--short" in sys.argv
if short:
    msgs, tools = [{"role": "user", "content": "Explain how a bicycle gear works."}], None
else:
    req = json.load(open("fixtures/opencode_request.json"))
    msgs, tools = req["messages"], req["tools"]
ids = tok(tok.apply_chat_template(V.normalize_messages(msgs), tools=tools, tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
N = len(ids)
K = min(32, N)
print(f"prompt: {N} tokens")

t = time.perf_counter()
tcache = DynamicCache(config=tc)
with torch.no_grad():
    for s in range(0, N, 4096):
        chunk = ids[s : s + 4096]
        keep = K if s + 4096 >= N else 1
        out = tmodel(input_ids=torch.tensor([chunk], device=S.DEV), cache=tcache, use_cache=True, logits_to_keep=keep)
    t_last = out.logits[0, -K:].float().cpu().numpy()
print(f"pytorch prefill {time.perf_counter() - t:.1f}s")

t = time.perf_counter()
mcache = m.new_cache()
m_last = np.array(m.forward(ids, mcache, last_only=False)[-K:])
print(f"mlx prefill {time.perf_counter() - t:.1f}s")
d = kl(t_last, m_last)
agree = (t_last.argmax(-1) == m_last.argmax(-1)).mean()
print("per position:", np.round(d.numpy(), 3).tolist())
print(f"prompt positions: KL mean {d.mean():.4f} max {d.max():.4f}, same top token {agree:.2f}")

nxt = int(t_last[-1].argmax())
kls, same = [], 0
for i in range(16):
    with torch.no_grad():
        tl = tmodel(input_ids=torch.tensor([[nxt]], device=S.DEV), cache=tcache, use_cache=True).logits[0, -1].float().cpu().numpy()
    ml = np.array(m.forward([nxt], mcache)[-1])
    kls.append(float(kl(tl[None], ml[None])[0]))
    same += int(tl.argmax() == ml.argmax())
    nxt = int(tl.argmax())
print(f"decode steps: KL mean {np.mean(kls):.4f} max {np.max(kls):.4f}, same top token {same}/16")
