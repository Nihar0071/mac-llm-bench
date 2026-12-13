"""Check the SSD-streamed pieces against the reference implementation before trusting the model's output.

1. Experts: for one layer, StreamingExperts must match transformers' Qwen4MoeTextExperts run on the full fused
   tensors, for a single token (decode path) and for 32 tokens (prefill path).
2. N-gram table: rows from the memory map must equal the same rows read straight out of the shard tensors.
"""
import torch, numpy as np
import stream_qwen4 as S
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q

snap = S.snapshot_dir()
tc = AutoConfig.from_pretrained(snap).text_config
W = S.Weights(snap)
torch.manual_seed(0)

for L in (0, 21, 39):
    with torch.device("meta"):
        ref = Q.Qwen4MoeTextExperts(tc)
    ref.gate_up_proj = torch.nn.Parameter(W.load(f"{S.PFX}layers.{L}.mlp.experts.gate_up_proj").to(S.DEV), requires_grad=False)
    ref.down_proj = torch.nn.Parameter(W.load(f"{S.PFX}layers.{L}.mlp.experts.down_proj").to(S.DEV), requires_grad=False)
    store = S.ExpertStore(W, tc.num_hidden_layers, cache_gb=2, threads=8)
    mine = S.StreamingExperts(L, store)
    for T in (1, 32):
        h = torch.randn(T, 2048, device=S.DEV, dtype=S.DT)
        idx = torch.stack([torch.randperm(256, device=S.DEV)[:8] for _ in range(T)])
        w = torch.softmax(torch.randn(T, 8, device=S.DEV), -1).to(S.DT)
        with torch.no_grad():
            a = ref.forward(h, idx, w).float()
            b = mine(h, idx, w).float()
        rel = ((a - b).norm() / a.norm()).item()
        print(f"layer {L:2d}, {T:2d} tokens: relative difference {rel:.2e}  {'OK' if rel < 1e-2 else 'MISMATCH'}")
    del ref
    torch.mps.empty_cache()

ple_layer = next(i for i in range(tc.num_hidden_layers) if f"{S.PFX}layers.{i}.ple.ple_embedding.ngram_embedding.shard_0.weight" in W.loc)
emb = S.MmapNgramEmbedding(W, ple_layer, tc.split_ngram_parts)
ids = torch.randint(0, emb.rows * tc.split_ngram_parts, (4, 16))
got = emb(ids).float()
ok = True
for s in sorted(set((ids // emb.rows).flatten().tolist()))[:6]:
    shard = W.load(f"{S.PFX}layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight")
    m = (ids // emb.rows) == s
    ok &= torch.equal(got[m], shard[(ids % emb.rows)[m]].float())
print(f"n-gram rows from memory map match the shard tensors: {'OK' if ok else 'MISMATCH'}")
del emb

# 3. Whole model: perplexity on ordinary English. A miswired model scores in the hundreds or thousands.
from transformers.cache_utils import DynamicCache
model, store, ngram, tok, tc = S.build(cache_gb=6, threads=8)
text = ("The history of the bicycle spans more than two centuries. Early designs had no pedals, and riders "
        "pushed themselves along with their feet. Pedals were later attached to the front wheel, and by the "
        "end of the nineteenth century the safety bicycle, with two wheels of equal size and a chain driving "
        "the rear wheel, had become the standard design that is still used today.")
ids = tok(text, return_tensors="pt").input_ids.to(S.DEV)
with torch.no_grad():
    logits = model(input_ids=ids, cache=DynamicCache(config=tc), use_cache=True).logits.float()
nll = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
print(f"perplexity on a plain English passage ({ids.shape[1]} tokens): {nll.exp().item():.2f}")
