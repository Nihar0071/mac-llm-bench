"""Run Qwen4-35B-A3B in full BF16 on a 48 GB Mac by keeping the big parts on the SSD.

What stays in GPU memory (~5.6 GB): attention, norms, routers, shared experts, token embedding, lm_head.
What stays on the SSD and is read on demand:
  - routed experts (64 GB): each expert is a 4 MiB gate_up slice + 2 MiB down slice, read with pread
    into an LRU cache whose size you choose (--cache-gb).
  - n-gram (PLE) embedding table (41 GB): memory-mapped; each token reads 16 rows of 256 bytes.
Skipped: MTP layer and vision encoder (text-only, no speculative decoding).
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys, json, time, fcntl, argparse, glob, threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q

DEV = torch.device("mps")
DT = torch.bfloat16
PFX = "model.language_model."
F_NOCACHE = 48
GU_BYTES = 1024 * 2048 * 2   # one expert's gate_up slice
DN_BYTES = 2048 * 512 * 2    # one expert's down slice
EXPERT_BYTES = GU_BYTES + DN_BYTES


def snapshot_dir():
    hits = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))
    if not hits:
        sys.exit("weights not found in the Hugging Face cache")
    return hits[0]


class Weights:
    """Where every tensor lives on disk (file, byte range, shape, dtype), from the safetensors headers."""

    def __init__(self, snap):
        idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
        headers, self.loc = {}, {}
        for key, fname in idx.items():
            path = os.path.realpath(f"{snap}/{fname}")
            if path not in headers:
                with open(path, "rb") as f:
                    n = int.from_bytes(f.read(8), "little")
                    h = json.loads(f.read(n))
                h.pop("__metadata__", None)
                headers[path] = (8 + n, h)
            base, h = headers[path]
            t = h[key]
            a, b = t["data_offsets"]
            self.loc[key] = (path, base + a, base + b, t["shape"], t["dtype"])

    def load(self, key):
        path, a, b, shape, dtype = self.loc[key]
        buf = np.empty(b - a, dtype=np.uint8)
        fd = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        try:
            got = os.preadv(fd, [memoryview(buf)], a)
            assert got == b - a, (key, got, b - a)
        finally:
            os.close(fd)
        torch_dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[dtype]
        return torch.from_numpy(buf).view(torch_dtype).view(shape)


class ExpertStore:
    """LRU cache of routed experts in GPU memory, filled from the SSD with parallel preads.

    The cache is one preallocated GPU block of `capacity` expert slots (no allocations while running).
    Misses are read straight into pinned CPU staging buffers and copied to their slot without waiting
    for the GPU: ~60-130 GB/s instead of ~8 GB/s for allocating a fresh GPU tensor per expert.
    Staging is safe to reuse once the GPU has drained, which the router readback of every layer ensures;
    within one call that misses more than STAGE experts we synchronize between batches.

    Prefetch (decode only): while layer L computes, the experts that layer L+1's router would pick for
    layer L's input are read in the background into a second pinned buffer with NB banks, one per layer mod NB.
    Only the router's top PF guesses are read: wrong guesses cost SSD bandwidth the real reads need.
    When layer L+1 asks for one of them it only has to be copied to the GPU.
    """
    STAGE = 32
    PF = int(os.environ.get("QWEN_PF", 4))  # guesses read per layer (router's top PF)
    NB = 4  # banks: a bank is reused 4 layers later, so unused reads have long finished

    def __init__(self, weights, n_layers, cache_gb, threads):
        self.capacity = max(300, int(cache_gb * 2**30 // EXPERT_BYTES))
        self.gu_pool = torch.empty(self.capacity, 1024, 2048, dtype=DT, device=DEV)
        self.dn_pool = torch.empty(self.capacity, 2048, 512, dtype=DT, device=DEV)
        self.gu_stage = torch.empty(self.STAGE, 1024, 2048, dtype=DT, pin_memory=True)
        self.dn_stage = torch.empty(self.STAGE, 2048, 512, dtype=DT, pin_memory=True)
        self.gu_np = self.gu_stage.view(torch.int16).numpy().reshape(self.STAGE, -1)
        self.dn_np = self.dn_stage.view(torch.int16).numpy().reshape(self.STAGE, -1)
        n = max(1, self.NB * self.PF)
        self.gu_pf = torch.empty(n, 1024, 2048, dtype=DT, pin_memory=True)
        self.dn_pf = torch.empty(n, 2048, 512, dtype=DT, pin_memory=True)
        self.gu_pf_np = self.gu_pf.view(torch.int16).numpy().reshape(n, -1)
        self.dn_pf_np = self.dn_pf.view(torch.int16).numpy().reshape(n, -1)
        self.pending = {}  # (layer, expert) -> (future, prefetch slot)
        self.bank_jobs = {b: [] for b in range(self.NB)}
        self.pf_pool = ThreadPoolExecutor(threads)
        self.cache = OrderedDict()  # (layer, expert) -> slot, least recently used first
        self.free = list(range(self.capacity))
        self.fds, self.where = {}, {}
        for L in range(n_layers):
            p1, a1, _, s1, _ = weights.loc[f"{PFX}layers.{L}.mlp.experts.gate_up_proj"]
            p2, a2, _, s2, _ = weights.loc[f"{PFX}layers.{L}.mlp.experts.down_proj"]
            assert s1 == [256, 1024, 2048] and s2 == [256, 2048, 512], (s1, s2)
            self.where[L] = (self._fd(p1), a1, self._fd(p2), a2)
        self.pool = ThreadPoolExecutor(threads)
        self.reset_stats()

    def reset_stats(self):
        self.hits = self.misses = 0
        self.read_seconds = self.copy_seconds = 0.0
        self.pf_issued = self.pf_used = 0

    def _fd(self, path):
        if path not in self.fds:
            fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)  # our LRU is the only cache: keeps memory use honest
            self.fds[path] = fd
        return self.fds[path]

    def _read(self, L, e, i, gu_np=None, dn_np=None):
        gu_np = self.gu_np if gu_np is None else gu_np
        dn_np = self.dn_np if dn_np is None else dn_np
        fd1, a1, fd2, a2 = self.where[L]
        assert os.preadv(fd1, [memoryview(gu_np[i])], a1 + e * GU_BYTES) == GU_BYTES
        assert os.preadv(fd2, [memoryview(dn_np[i])], a2 + e * DN_BYTES) == DN_BYTES

    def prefetch(self, L, experts):
        """Start background reads of layer L's experts that are not cached yet. Called after layer L-1's
        router readback, so the GPU has finished every copy out of this bank (last used for layer L-NB)."""
        bank = L % self.NB
        for k in self.bank_jobs[bank]:  # guesses for layer L-NB that were never used: wait, then forget
            job = self.pending.pop(k, None)
            if job:
                job[0].result()
        self.bank_jobs[bank] = []
        for e in experts[: self.PF]:
            k = (L, e)
            if k in self.cache or k in self.pending:
                continue
            i = bank * self.PF + len(self.bank_jobs[bank])
            fut = self.pf_pool.submit(self._read, L, e, i, self.gu_pf_np, self.dn_pf_np)
            self.pending[k] = (fut, i)
            self.bank_jobs[bank].append(k)
            self.pf_issued += 1

    def _slot(self):
        if self.free:
            return self.free.pop()
        _, s = self.cache.popitem(last=False)  # evict least recently used (never one used in this call)
        return s

    def get(self, L, experts):
        """Returns {expert: (gate_up [1024,2048], down [2048,512])} as views into the GPU pool."""
        out, missing = {}, []
        for e in experts:
            k = (L, e)
            if k in self.cache:
                self.cache.move_to_end(k)
                out[e] = self.cache[k]
                self.hits += 1
            elif k in self.pending:  # read in the background while the previous layer computed
                fut, i = self.pending.pop(k)
                t = time.perf_counter()
                fut.result()
                self.read_seconds += time.perf_counter() - t
                s = self._slot()
                self.gu_pool[s].copy_(self.gu_pf[i], non_blocking=True)
                self.dn_pool[s].copy_(self.dn_pf[i], non_blocking=True)
                self.cache[k] = out[e] = s
                self.misses += 1
                self.pf_used += 1
            else:
                missing.append(e)
        self.misses += len(missing)
        for b in range(0, len(missing), self.STAGE):
            batch = missing[b : b + self.STAGE]
            if b:
                torch.mps.synchronize()  # previous batch's copies must finish before staging is reused
            t = time.perf_counter()
            list(self.pool.map(lambda ie: self._read(L, ie[1], ie[0]), enumerate(batch)))
            self.read_seconds += time.perf_counter() - t
            t = time.perf_counter()
            for i, e in enumerate(batch):
                s = self._slot()
                self.gu_pool[s].copy_(self.gu_stage[i], non_blocking=True)
                self.dn_pool[s].copy_(self.dn_stage[i], non_blocking=True)
                self.cache[(L, e)] = out[e] = s
            self.copy_seconds += time.perf_counter() - t
        return {e: (self.gu_pool[s], self.dn_pool[s]) for e, s in out.items()}


class StreamingExperts(nn.Module):
    """Drop-in for Qwen4MoeTextExperts that fetches only the experts the router picked."""

    def __init__(self, layer_idx, store):
        super().__init__()
        self.layer_idx, self.store, self.num_experts = layer_idx, store, 256
        self.next_router = None  # set by build(): the next layer's router, used to guess its experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        guess = None
        if hidden_states.shape[0] == 1 and self.next_router is not None:
            # the next layer's router applied to this layer's input: a cheap guess of what it will pick
            g = torch.topk(F.linear(hidden_states, self.next_router.weight), top_k_index.shape[1], dim=-1).indices
            both = torch.cat([top_k_index, g], 1).to("cpu")  # one readback for both
            idx, guess = both[:, : top_k_index.shape[1]], both[0, top_k_index.shape[1] :].tolist()
        else:
            idx = top_k_index.to("cpu")  # routing decision has to come back to the CPU to know what to load
        uniq = torch.unique(idx).tolist()
        W = self.store.get(self.layer_idx, uniq)
        if guess is not None:
            self.store.prefetch(self.layer_idx + 1, guess)  # reads overlap this layer's GPU work
        out = torch.zeros_like(hidden_states)
        if hidden_states.shape[0] == 1:  # decode: one token, 8 experts
            for j, e in enumerate(idx[0].tolist()):
                gu, dn = W[e]
                g, u = F.linear(hidden_states, gu).chunk(2, dim=-1)
                out += F.linear(F.silu(g) * u, dn) * top_k_weights[:, j : j + 1]
            return out
        for e in uniq:  # prefill: group tokens by expert
            tok, pos = torch.where(idx == e)
            tok, pos = tok.to(DEV), pos.to(DEV)
            gu, dn = W[e]
            g, u = F.linear(hidden_states[tok], gu).chunk(2, dim=-1)
            y = F.linear(F.silu(g) * u, dn) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class MmapNgramEmbedding(nn.Module):
    """Drop-in for the 41 GB n-gram nn.Embedding: rows are read from memory-mapped files on lookup."""

    def __init__(self, weights, layer_idx, parts):
        super().__init__()
        self.weight = torch.empty(0)  # lives on the CPU; the parent module moves ids/outputs for us
        self.views, maps = [], {}
        for s in range(parts):
            path, a, _, shape, dtype = weights.loc[f"{PFX}layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"]
            assert dtype == "BF16"
            if path not in maps:
                maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
            self.views.append(np.ndarray(tuple(shape), dtype=np.uint16, buffer=maps[path], offset=a))
        self.rows, self.dim = self.views[0].shape
        self.lookups = 0

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        shard, row = np.divmod(flat, self.rows)
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.views[s][row[m]]
        self.lookups += flat.size
        return torch.from_numpy(out).view(DT).reshape(*ids.shape, self.dim)


def set_tensor(model, name, t):
    *path, leaf = name.split(".")
    mod = model
    for p in path:
        mod = getattr(mod, p)
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
    else:
        mod._buffers[leaf] = t


def build(cache_gb, threads):
    snap = snapshot_dir()
    cfg = AutoConfig.from_pretrained(snap)
    tc = cfg.text_config
    tc._attn_implementation = "sdpa"
    weights = Weights(snap)

    with torch.device("meta"):
        model = Q.Qwen4MoeForCausalLM(tc)
    model.eval()

    store = ExpertStore(weights, tc.num_hidden_layers, cache_gb, threads)
    ngram = None
    for L, layer in enumerate(model.model.layers):
        layer.mlp.experts = StreamingExperts(L, store)
        if layer.ple is not None:
            ngram = MmapNgramEmbedding(weights, L, tc.split_ngram_parts)
            layer.ple.ple_embedding.ngram_embedding = ngram

    t = time.perf_counter()
    loaded = 0
    for key in weights.loc:
        if key.startswith(("mtp.", "model.visual.")) or ".mlp.experts." in key or ".ngram_embedding.shard_" in key:
            continue
        name = key.replace(PFX, "model.", 1) if key.startswith(PFX) else key
        x = weights.load(key)
        x = x.to(DEV) if x.dtype == torch.int64 else x.to(DEV, DT)
        set_tensor(model, name, x)
        loaded += x.numel() * x.element_size()

    model.model.rotary_emb = Q.Qwen4MoeTextRotaryEmbedding(tc).to(DEV)
    if os.environ.get("QWEN_PREFETCH", "1") == "1":
        for L in range(tc.num_hidden_layers - 1):
            model.model.layers[L].mlp.experts.next_router = model.model.layers[L + 1].mlp.gate
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if left:
        sys.exit(f"{len(left)} tensors were never loaded, e.g. {left[:5]}")
    torch.mps.synchronize()
    print(f"loaded {loaded/2**30:.2f} GiB of resident weights in {time.perf_counter()-t:.0f}s; "
          f"expert cache holds up to {store.capacity} experts ({store.capacity*EXPERT_BYTES/2**30:.1f} GiB)")
    # tokenizer-compat is the plain Hugging Face tokenizer; the top-level one needs the repo's own Python code
    return model, store, ngram, AutoTokenizer.from_pretrained(f"{snap}/tokenizer-compat"), tc


def sample(logits, temperature, top_k, top_p):
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    v, i = torch.topk(logits, top_k)
    p = torch.softmax(v, -1)
    keep = (p.cumsum(-1) - p) < top_p
    p = p * keep
    return i.gather(-1, torch.multinomial(p / p.sum(-1, keepdim=True), 1)).squeeze(-1)


def footprint_gb():
    import ctypes, ctypes.util
    class Info(ctypes.Structure):
        # task_vm_info_data_t: 16 bytes of header fields, then 16 uint64 counters, then phys_footprint
        _fields_ = [("pad", ctypes.c_byte * 144), ("phys_footprint", ctypes.c_uint64), ("rest", ctypes.c_byte * 512)]
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    task = ctypes.c_uint32.in_dll(libc, "mach_task_self_").value
    info, n = Info(), ctypes.c_uint32(ctypes.sizeof(Info) // 4)
    libc.task_info(task, 22, ctypes.byref(info), ctypes.byref(n))  # 22 = TASK_VM_INFO
    return info.phys_footprint / 2**30


@torch.no_grad()
def generate(model, store, tok, tc, prompt, max_new, temperature, top_k, top_p, quiet=False):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids.to(DEV)
    eos = {248046, 248044}
    cache = DynamicCache(config=tc)

    store.reset_stats()
    t0 = time.perf_counter()
    out = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
    nxt = sample(out.logits[:, -1], temperature, top_k, top_p)
    torch.mps.synchronize()
    prefill_s = time.perf_counter() - t0
    pre = (store.hits, store.misses, store.read_seconds)

    gen, times, printed = [], [], ""
    store.reset_stats()
    for _ in range(max_new):
        t = time.perf_counter()
        token = nxt.item()
        if token in eos:
            break
        gen.append(token)
        if not quiet:
            s = tok.decode(gen, skip_special_tokens=True)
            print(s[len(printed):], end="", flush=True)
            printed = s
        out = model(input_ids=nxt.view(1, 1), cache=cache, use_cache=True)
        nxt = sample(out.logits[:, -1], temperature, top_k, top_p)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t)
    if not quiet:
        print()

    n = len(times)
    total = store.hits + store.misses
    stats = dict(
        prompt_tokens=ids.shape[1], prefill_s=prefill_s,
        prefill_experts_read=pre[1], prefill_read_gb=pre[1] * EXPERT_BYTES / 1e9,
        new_tokens=n, decode_tok_s=n / sum(times) if n else 0,
        first_10_tok_s=min(10, n) / sum(times[:10]) if n else 0,
        last_10_tok_s=min(10, n) / sum(times[-10:]) if n else 0,
        hit_rate=store.hits / total if total else 0,
        read_gb_per_token=store.misses * EXPERT_BYTES / 1e9 / max(n, 1),
        read_share_of_time=store.read_seconds / sum(times) if n else 0,
        cached_experts=len(store.cache),
        gpu_alloc_gb=torch.mps.current_allocated_memory() / 2**30,
        footprint_gb=footprint_gb(),
    )
    return tok.decode(gen, skip_special_tokens=True), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Explain in a few sentences why mixture-of-experts models can run from an SSD.")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--cache-gb", type=float, default=6.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--chat", action="store_true", help="interactive: type prompts, empty line quits")
    a = ap.parse_args()

    model, store, ngram, tok, tc = build(a.cache_gb, a.threads)
    prompts = iter(lambda: input("\nyou> ").strip(), "") if a.chat else [a.prompt]
    for p in prompts:
        if not a.chat:
            print(f"\nprompt: {p}\n")
        _, s = generate(model, store, tok, tc, p, a.max_new, a.temperature, a.top_k, a.top_p)
        print("\n" + " | ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))


if __name__ == "__main__":
    main()
