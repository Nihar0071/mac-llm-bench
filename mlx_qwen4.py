"""Native MLX runner for Qwen4-35B-A3B in full BF16, with the routed experts streamed from the SSD.

Same split as stream_qwen4.py (PyTorch): ~5.3 GB of always-used weights live in memory, the 64 GB of
routed experts stay on the SSD, the 41 GB n-gram table is memory-mapped. What changes:
  - MLX instead of PyTorch/MPS: far less per-operation overhead.
  - The expert cache is one MLX array per projection; misses are read from the SSD *directly into it*
    (unified memory, no staging copy), and gather_mm runs the 8 chosen experts as one kernel.
  - The model math is re-implemented here from transformers' modeling_qwen4_moe.py, text-only, batch 1.

  .venv/bin/python mlx_qwen4.py --prompt "..."      (or --chat)
"""
import os, sys, json, time, glob, fcntl, math, argparse, copy
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel, normalize_qk

BF = mx.bfloat16
F32 = mx.float32
PFX = "model.language_model."
F_NOCACHE = 48
GU_BYTES = 1024 * 2048 * 2
DN_BYTES = 2048 * 512 * 2
EXPERT_BYTES = GU_BYTES + DN_BYTES


def snapshot_dir():
    hits = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"))
    if not hits:
        sys.exit("weights not found in the Hugging Face cache")
    return hits[0]


def _fd(path, cache={}):
    if path not in cache:
        fd = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        cache[path] = fd
    return cache[path]


class Weights:
    """Where every tensor is on disk, from the safetensors headers; loads one into an MLX array."""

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
            a, b = h[key]["data_offsets"]
            self.loc[key] = (path, base + a, base + b, h[key]["shape"], h[key]["dtype"])

    def numpy(self, key):
        path, a, b, shape, dtype = self.loc[key]
        buf = np.empty(b - a, dtype=np.uint8)
        assert os.preadv(_fd(path), [memoryview(buf)], a) == b - a
        npt = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64}[dtype]
        return buf.view(npt).reshape(shape), dtype

    def mx(self, key):
        arr, dtype = self.numpy(key)
        x = mx.array(arr)
        return x.view(BF) if dtype == "BF16" else x


# ------------------------------------------------------------------------------------------ experts

class ExpertPool:
    """LRU cache of routed experts: two big MLX arrays with `capacity` slots. A miss is read with pread
    straight into its slot's memory (unified memory: the GPU sees it, nothing is copied).
    Safe because every layer waits for its router result, so no queued GPU work still reads a slot
    when we overwrite it; and one call never evicts experts it uses (capacity > 256)."""

    def __init__(self, weights, n_layers, cache_gb, threads):
        self.capacity = max(300, int(cache_gb * 2**30 // EXPERT_BYTES))
        self.gu = mx.zeros((self.capacity, 1024, 2048), dtype=BF)
        self.dn = mx.zeros((self.capacity, 2048, 512), dtype=BF)
        mx.eval(self.gu, self.dn)
        self.gu_bytes = np.frombuffer(memoryview(self.gu).cast("B"), dtype=np.uint8).reshape(self.capacity, -1)
        self.dn_bytes = np.frombuffer(memoryview(self.dn).cast("B"), dtype=np.uint8).reshape(self.capacity, -1)
        self.gu_T = self.gu.swapaxes(-1, -2)  # [cap, in, out] views for gather_mm
        self.dn_T = self.dn.swapaxes(-1, -2)
        self.where = {}
        for L in range(n_layers):
            p1, a1, _, s1, _ = weights.loc[f"{PFX}layers.{L}.mlp.experts.gate_up_proj"]
            p2, a2, _, s2, _ = weights.loc[f"{PFX}layers.{L}.mlp.experts.down_proj"]
            assert s1 == [256, 1024, 2048] and s2 == [256, 2048, 512]
            self.where[L] = (_fd(p1), a1, _fd(p2), a2)
        self.slots = OrderedDict()  # main LRU: (layer, expert) -> slot
        self.ring = list(range(self.capacity - self.RING, self.capacity))  # slots reserved for guesses
        self.free = list(range(self.capacity - self.RING))
        self.guessed = OrderedDict()  # (layer, expert) -> (slot, future) for background reads, oldest first
        self.pool = ThreadPoolExecutor(threads)
        self.pf_pool = ThreadPoolExecutor(threads)
        self.reset_stats()

    RING = 16  # guessed experts live here until used, so wrong guesses never push out real cache entries

    def reset_stats(self):
        self.hits = self.misses = 0
        self.read_seconds = 0.0
        self.pf_issued = self.pf_used = 0

    def _read(self, L, e, s):
        fd1, a1, fd2, a2 = self.where[L]
        assert os.preadv(fd1, [memoryview(self.gu_bytes[s])], a1 + e * GU_BYTES) == GU_BYTES
        assert os.preadv(fd2, [memoryview(self.dn_bytes[s])], a2 + e * DN_BYTES) == DN_BYTES

    def _evict(self):
        return self.free.pop() if self.free else self.slots.popitem(last=False)[1]

    def prefetch(self, L, experts):
        """Start background reads of layer L's likely experts into ring slots (oldest guess is dropped)."""
        for e in experts:
            k = (L, e)
            if k in self.slots or k in self.guessed:
                continue
            if self.ring:
                s = self.ring.pop()
            else:
                _, (s, f) = self.guessed.popitem(last=False)
                f.result()  # its read must finish before the slot is reused
            self.guessed[k] = (s, self.pf_pool.submit(self._read, L, e, s))
            self.pf_issued += 1

    def get(self, L, experts):
        """experts: iterable of expert ids -> dict expert id -> slot (all loaded)."""
        out, _, wait = self.start(L, experts)
        wait()
        return out

    def start(self, L, experts):
        """Like get(), but the missing experts are read in the background: returns (expert id -> slot, the
        missing expert ids, wait). Their slots must not be used before wait() returns. Safe to overlap with GPU
        work on the other slots: a missing expert's slot is taken from the cache's oldest entry, which no queued
        GPU work uses (each layer waits for its router, which waits for all earlier work)."""
        out, jobs = {}, []
        for e in experts:
            k = (L, e)
            if k in self.slots:
                self.slots.move_to_end(k)
                out[e] = self.slots[k]
                self.hits += 1
            elif k in self.guessed:  # a right guess: wait for it, then promote it into the main cache
                s, f = self.guessed.pop(k)
                t = time.perf_counter()
                f.result()
                self.read_seconds += time.perf_counter() - t
                self.ring.append(self._evict())  # the ring keeps its size: it takes the main cache's oldest slot
                self.slots[k] = out[e] = s
                self.misses += 1
                self.pf_used += 1
            else:
                s = self._evict()
                self.slots[k] = out[e] = s
                jobs.append((e, s))
        if not jobs or os.environ.get("QWEN_NOREAD"):  # QWEN_NOREAD: timing experiments only (wrong output)
            return out, [], lambda: None
        self.misses += len(jobs)
        futs = [self.pool.submit(self._read, L, e, s) for e, s in jobs]

        def wait():
            t = time.perf_counter()
            for f in futs:
                f.result()
            self.read_seconds += time.perf_counter() - t  # time spent blocked on the SSD

        return out, [e for e, _ in jobs], wait


class NgramTable:
    """The 41 GB n-gram embedding: 128 memory-mapped shards; rows are gathered on the CPU."""

    def __init__(self, weights, L, parts):
        self.views, maps = [], {}
        for s in range(parts):
            path, a, _, shape, dtype = weights.loc[f"{PFX}layers.{L}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"]
            if path not in maps:
                maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
            self.views.append(np.ndarray(tuple(shape), dtype=np.uint16, buffer=maps[path], offset=a))
        self.rows, self.dim = self.views[0].shape

    def lookup(self, ids):  # ids: int64 [T, H] -> mx bf16 [T, H*dim]
        flat = ids.reshape(-1)
        shard, row = np.divmod(flat, self.rows)
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.views[s][row[m]]
        return mx.array(out).view(BF).reshape(ids.shape[0], -1)


# ------------------------------------------------------------------------------------------ math helpers

def rms(x, w, eps, group=None):
    """Qwen4 RMSNorm: fp32, zero-centred weight (1 + w), optional per-group normalization."""
    shape = x.shape
    xf = x.astype(F32)
    if group is not None:
        xf = xf.reshape(*shape[:-1], -1, group)
    xf = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    xf = xf.reshape(shape)
    return (xf * (1.0 + w.astype(F32))).astype(x.dtype)


def linear(x, w):
    return x @ w.T


class Rope:
    """Partial rotary embedding (first 64 of each head's dims, rotate-half style), cos/sin in bf16 as in
    transformers. Text-only M-RoPE has the same position on all three axes, so it is plain RoPE."""

    def __init__(self, tc):
        rp = tc.rope_parameters
        dim = int(tc.head_dim * rp["partial_rotary_factor"])
        self.inv_freq = 1.0 / (rp["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        self.dim = dim

    def cos_sin(self, positions):
        f = np.asarray(positions, dtype=np.float32)[:, None] * self.inv_freq[None, :]
        emb = np.concatenate([f, f], axis=-1)
        return mx.array(np.cos(emb)).astype(BF), mx.array(np.sin(emb)).astype(BF)

    @staticmethod
    def apply(x, cos, sin):
        """x: [T, H, D]; cos/sin: [T, dim]."""
        d = cos.shape[-1]
        xr, xp = x[..., :d], x[..., d:]
        c, s = cos[:, None, :], sin[:, None, :]
        x1, x2 = xr[..., : d // 2], xr[..., d // 2 :]
        rot = mx.concatenate([-x2, x1], axis=-1)
        return mx.concatenate([xr * c + rot * s, xp], axis=-1)


def own(x):
    """A copy with its own buffer. MLX slices share their parent's buffer, so a few kept rows of a
    prompt-sized array would otherwise keep the whole array alive. (bf16 -> f32 -> bf16 is exact.)"""
    return x.astype(F32).astype(x.dtype) if x.dtype == BF else x * 1


def conv_marks(state, x, span, marks):
    """Conv states after each of the first m rows of x (m in marks)."""
    xin = mx.concatenate([state, x], axis=0)
    return {m: own(xin[m : m + span]) for m in marks}


def causal_conv(x, state, w, dilation=1):
    """Depthwise causal conv + silu. x [T, C] bf16, state [(K-1)*dilation, C], w [C, K]. Returns (y, new state)."""
    K = w.shape[1]
    span = (K - 1) * dilation
    xin = mx.concatenate([state, x], axis=0)
    T = x.shape[0]
    acc = None
    for k in range(K):
        term = xin[k * dilation : k * dilation + T].astype(F32) * w[:, k].astype(F32)
        acc = term if acc is None else acc + term
    y = acc.astype(BF)
    return y * mx.sigmoid(y), own(xin[-span:])


# ------------------------------------------------------------------------------------------ model

class Qwen4MLX:
    def __init__(self, cache_gb=6.0, threads=8):
        from transformers import AutoConfig
        snap = snapshot_dir()
        # MLX keeps freed buffers for reuse; after a long prompt that can be many GB. Keep at most 512 MB.
        mx.set_cache_limit(512 * 2**20)
        self.tc = tc = AutoConfig.from_pretrained(snap).text_config
        self.snap = snap
        W = Weights(snap)
        t = time.perf_counter()
        self.w = {}
        for key in W.loc:
            if not key.startswith(PFX) or ".mlp.experts." in key or ".ngram_embedding.shard_" in key:
                continue
            self.w[key[len(PFX):]] = W.mx(key)
        self.w["lm_head.weight"] = W.mx("lm_head.weight")
        mx.eval(list(self.w.values()))
        print(f"loaded {sum(v.nbytes for v in self.w.values()) / 2**30:.2f} GiB of resident weights "
              f"in {time.perf_counter() - t:.1f}s", file=sys.stderr)
        self.experts = ExpertPool(W, tc.num_hidden_layers, cache_gb, threads)
        print(f"expert cache: {self.experts.capacity} experts "
              f"({self.experts.capacity * EXPERT_BYTES / 2**30:.1f} GiB)", file=sys.stderr)
        self.ple_layers = {}
        for L in range(tc.num_hidden_layers):
            if f"layers.{L}.ple.key_proj.weight" in self.w:
                self.ple_layers[L] = NgramTable(W, L, tc.split_ngram_parts)
        self.rope = Rope(tc)
        self.eos = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
        self.eps = tc.rms_norm_eps
        self.H = tc.hidden_size
        self.hc = tc.hc_count
        self.prefetch_k = int(os.environ.get("QWEN_PF", 0))  # next-layer guesses read in the background
        # routed experts per token: the model was trained with 8; fewer means fewer SSD reads (and some quality loss)
        self.topk = int(os.environ.get("QWEN_TOPK", tc.num_experts_per_tok))
        self._marks, self._ck, self.checkpoints = [], {}, {}
        self.prof = None  # profile_decode.py: timing accumulators
        self.overlap = os.environ.get("QWEN_OVERLAP", "1") != "0"  # SSD reads during GPU work (decode)

    # ------------------------------------------------------------- state
    def new_cache(self):
        tc = self.tc
        c = {"pos": 0, "layers": []}
        for L, kind in enumerate(tc.layer_types):
            if kind == "linear_attention":
                d = {"conv": mx.zeros((tc.linear_conv_kernel_dim - 1, 2 * tc.linear_num_key_heads * tc.linear_key_head_dim
                                       + tc.linear_num_value_heads * tc.linear_value_head_dim), dtype=BF),
                     "state": mx.zeros((1, tc.linear_num_value_heads, tc.linear_value_head_dim, tc.linear_key_head_dim), dtype=F32)}
            else:
                d = {"k": None, "v": None, "kc": None, "tail": None}
            if L in self.ple_layers:
                d["ids"] = [self.eos] * (tc.ngram_size - 1)
                d["ple_conv"] = mx.zeros(((tc.ple_conv_kernel_size - 1) * tc.ngram_size, self.hc * self.H), dtype=BF)
            c["layers"].append(d)
        return c

    @staticmethod
    def copy_cache(c):
        """Snapshot: arrays are never modified in place, so copying the dicts is enough."""
        return {"pos": c["pos"], "layers": [dict(d, ids=list(d["ids"])) if "ids" in d else dict(d) for d in c["layers"]]}

    # ------------------------------------------------- checkpoints (prefix caching)
    # A checkpoint is everything needed to resume at a position except the attention KV, which can be cut
    # back to any length: linear-attention and conv states, n-gram history, the indexer's unfinished group.
    # ~61 MB each. Resume = KV of any saved cache that shares the prefix, sliced, + the checkpoint.
    RECURRENT = ("conv", "state", "ids", "ple_conv", "tail")

    def checkpoint(self, cache):
        """Checkpoint at the end of an existing cache."""
        return {"pos": cache["pos"], "layers": [{k: (list(v) if k == "ids" else v) for k, v in d.items()
                                                 if k in self.RECURRENT} for d in cache["layers"]]}

    def restore(self, src, ck):
        """Cache at ck's position, using the attention KV of src (whose tokens share that prefix)."""
        P = ck["pos"]
        assert src["pos"] >= P
        layers = []
        for d, c in zip(src["layers"], ck["layers"]):
            n = dict(c, ids=list(c["ids"])) if "ids" in c else dict(c)
            if "k" in d:
                G = P // self.tc.indexer_compress_ratio
                n["k"], n["v"] = (d["k"][:P], d["v"][:P]) if P else (None, None)
                n["kc"] = d["kc"][:G] if G else None
            layers.append(n)
        return {"pos": P, "layers": layers}

    # ------------------------------------------------------------- blocks
    def hyper(self, p, x, combine=True):
        w, H, n = self.w, self.H, self.hc
        xn = rms(x, w[p + "hc_norm.weight"], self.eps, group=H)
        m = linear(xn, w[p + "input_mix_weight_down.weight"]) / n
        m = mx.sigmoid(linear(m * mx.sigmoid(m), w[p + "input_mix_weight_up.weight"]))
        mixed = mx.mean(m.reshape(-1, n, H) * xn.reshape(-1, n, H), axis=-2)
        if not combine:
            return mixed
        inj = 2 * mx.sigmoid(linear(xn, w[p + "block_inject_weight.weight"]) / n)
        return mixed, inj

    @staticmethod
    def inject(x, y, inj):
        """x [T, n*H] streams; y [T, H] block output; inj [T, n] per-stream weights."""
        T = y.shape[0]
        return x + (y[:, None, :] * inj[:, :, None]).reshape(T, -1)

    def ple(self, L, x, ids, d):
        tc, w, H, n = self.tc, self.w, self.H, self.hc
        p = f"layers.{L}.ple."
        hist = np.array(d["ids"] + ids, dtype=np.int64)
        ctx = tc.ngram_size - 1
        d["ids"] = hist[-ctx:].tolist()
        T = len(ids)
        is_eos = hist == self.eos
        cur = np.arange(ctx, ctx + T)
        shifted = [hist[cur]]
        ok = np.ones(T, dtype=bool)
        for s in range(1, tc.ngram_size):  # token s back, unless an eos lies between it and the current token
            ok &= ~is_eos[cur - s]
            shifted.append(np.where(ok, hist[cur - s], self.eos))
        mult = self._ple_buf(L, "layer_multipliers")
        sizes = self._ple_buf(L, "ngram_heads_vocab_sizes")
        offs = self._ple_buf(L, "ngram_heads_offsets")
        hp = tc.heads_per_ngram
        blocks = []
        with np.errstate(over="ignore"):
            mixed = shifted[0] * mult[0]
            for ng in range(2, tc.ngram_size + 1):
                mixed = np.bitwise_xor(mixed, shifted[ng - 1] * mult[ng - 1])
                a = (ng - 2) * hp
                blocks.append(np.remainder(mixed[:, None], sizes[None, a : a + hp]) + offs[None, a : a + hp])
        emb = self.ple_layers[L].lookup(np.concatenate(blocks, axis=1))  # [T, ple_embed_dim]

        key = rms(linear(emb, w[p + "key_proj.weight"]), w[p + "norm_key.weight"], self.eps, group=H).reshape(T, n, H)
        value = linear(emb, w[p + "value_proj.weight"])
        query = rms(x, w[p + "norm_query.weight"], self.eps, group=H).reshape(T, n, H)
        gate = mx.sum(key * query, axis=-1, keepdims=True) / math.sqrt(H)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gv = (mx.sigmoid(gate) * value[:, None, :]).reshape(T, n * H)
        gvn = rms(gv, w[p + "norm_conv.weight"], self.eps, group=H)
        if self._marks:
            span = d["ple_conv"].shape[0]
            for m, c in conv_marks(d["ple_conv"], gvn, span, self._marks).items():
                self._ck[m][L]["ple_conv"] = c
                self._ck[m][L]["ids"] = hist[m : m + ctx].tolist()
        conv, d["ple_conv"] = causal_conv(gvn, d["ple_conv"], w[p + "conv1d.weight"].reshape(n * H, -1), dilation=tc.ngram_size)
        return gv + conv

    def _ple_buf(self, L, name):
        key = f"_np_{L}_{name}"
        if key not in self.__dict__:
            self.__dict__[key] = np.array(self.w[f"layers.{L}.ple.ple_embedding.{name}"]).astype(np.int64)
        return self.__dict__[key]

    def linear_attn(self, L, x, segs):
        tc, w = self.tc, self.w
        p = f"layers.{L}.linear_attn."
        T = x.shape[0]
        nk, nv, dk, dv = tc.linear_num_key_heads, tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim
        qkv_all = linear(x, w[p + "in_proj_qkv.weight"])
        z = linear(x, w[p + "in_proj_z.weight"]).reshape(T, nv, dv)
        b = linear(x, w[p + "in_proj_b.weight"])
        a = linear(x, w[p + "in_proj_a.weight"])
        cw = w[p + "conv1d.weight"].reshape(qkv_all.shape[-1], -1)
        parts = []
        for sg in segs:  # the causal conv keeps per-sequence state
            d, xs = sg.d, qkv_all[sg.a : sg.b]
            if sg.marks:
                for m, c in conv_marks(d["conv"], xs, d["conv"].shape[0], sg.marks).items():
                    sg.ck[m][L]["conv"] = c
            y_, d["conv"] = causal_conv(xs, d["conv"], cw)
            parts.append(y_)
        qkv = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        q, k, v = mx.split(qkv, [nk * dk, 2 * nk * dk], axis=-1)
        q = q.reshape(1, T, nk, dk).astype(F32)
        k = k.reshape(1, T, nk, dk).astype(F32)
        v = v.reshape(1, T, nv, dv).astype(F32)
        beta = mx.sigmoid(b).astype(F32).reshape(1, T, nv)
        g = mx.exp(-mx.exp(w[p + "A_log"].astype(F32))
                   * mx.logaddexp(a.astype(F32) + w[p + "dt_bias"].astype(F32), 0.0)).reshape(1, T, nv)
        q, k = normalize_qk(q, k, inv_scale=dk ** -0.5, eps=1e-6)
        if len(segs) > 1 and all(sg.T == 1 for sg in segs):
            # one decode token per sequence: run all sequences as the kernel's batch dimension
            B = len(segs)
            st = mx.concatenate([sg.d["state"] for sg in segs], axis=0)
            y, st = gated_delta_kernel(q.reshape(B, 1, nk, dk), k.reshape(B, 1, nk, dk), v.reshape(B, 1, nv, dv),
                                       g.reshape(B, 1, nv), beta.reshape(B, 1, nv), st)
            for i_, sg in enumerate(segs):
                sg.d["state"] = st[i_ : i_ + 1]
        else:
            ys = []
            for sg in segs:  # in pieces at the checkpoint marks, keeping the state at each
                st, a0 = sg.d["state"], 0
                for b0 in sg.marks + [sg.T]:
                    if b0 > a0:
                        A, Bn = sg.a + a0, sg.a + b0
                        y_, st = gated_delta_kernel(q[:, A:Bn], k[:, A:Bn], v[:, A:Bn], g[:, A:Bn], beta[:, A:Bn], st)
                        ys.append(y_)
                    if b0 < sg.T:
                        sg.ck[b0][L]["state"] = st
                    a0 = b0
                sg.d["state"] = st
            y = ys[0] if len(ys) == 1 else mx.concatenate(ys, axis=1)
        y = y.reshape(T, nv, dv)
        # gated RMSNorm: weight applied in bf16, then * sigmoid(z) in fp32 (output_gate_type = sigmoid)
        yf = y.astype(F32)
        yn = (yf * mx.rsqrt(mx.mean(yf * yf, axis=-1, keepdims=True) + self.eps)).astype(BF)
        yn = (w[p + "norm.weight"] * yn).astype(F32) * mx.sigmoid(z.astype(F32))
        return linear(yn.astype(BF).reshape(T, nv * dv), w[p + "out_proj.weight"])

    def full_attn(self, L, x, segs):
        tc, w = self.tc, self.w
        p = f"layers.{L}.self_attn."
        T = x.shape[0]
        nh, nkv, hd = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        qg = linear(x, w[p + "q_proj.weight"]).reshape(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        q = rms(q, w[p + "q_norm.weight"], self.eps)
        k = rms(linear(x, w[p + "k_proj.weight"]).reshape(T, nkv, hd), w[p + "k_norm.weight"], self.eps)
        v = linear(x, w[p + "v_proj.weight"]).reshape(T, nkv, hd)
        positions = np.concatenate([np.arange(sg.pos, sg.pos + sg.T) for sg in segs])
        cos, sin = self.rope.cos_sin(positions)
        q, k = Rope.apply(q, cos, sin), Rope.apply(k, cos, sin)
        outs = []
        for sg in segs:  # attention is per sequence: its own KV and indexer
            d, A, Bn = sg.d, sg.a, sg.b
            Ti, pos_i = sg.T, positions[A:Bn]
            ki, vi = k[A:Bn], v[A:Bn]
            if d["k"] is None:
                d["k"], d["v"] = (own(ki), own(vi)) if len(segs) > 1 else (ki, vi)
            else:
                d["k"] = mx.concatenate([d["k"], ki], axis=0)
                d["v"] = mx.concatenate([d["v"], vi], axis=0)
            S = d["k"].shape[0]
            self._marks, self._ck = sg.marks, sg.ck
            mask = self.index_mask(L, x[A:Bn], d, pos_i, cos[A:Bn], sin[A:Bn], S)  # None = plain causal
            qh = q[A:Bn].transpose(1, 0, 2)[None]        # [1, nh, Ti, hd]
            kh = d["k"].transpose(1, 0, 2)[None]         # [1, nkv, S, hd]
            vh = d["v"].transpose(1, 0, 2)[None]
            QB = 1024  # query block: keeps the attention scores of a long prompt small
            if Ti == 1:
                out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=hd ** -0.5,
                                                           mask=None if mask is None else mask[None, None])
            else:
                if mask is None:
                    mask = mx.arange(S)[None, :] <= mx.array(pos_i)[:, None]
                parts = []
                for i0 in range(0, Ti, QB):
                    parts.append(mx.fast.scaled_dot_product_attention(
                        qh[:, :, i0 : i0 + QB], kh, vh, scale=hd ** -0.5, mask=mask[None, None, i0 : i0 + QB]))
                    mx.eval(parts[-1])
                out = mx.concatenate(parts, axis=2)
            outs.append(out[0].transpose(1, 0, 2).reshape(Ti, nh * hd))
        self._marks, self._ck = [], {}
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        out = out * mx.sigmoid(gate)
        return linear(out, w[p + "o_proj.weight"])

    def index_mask(self, L, x, d, positions, cos, sin, S):
        """QSA indexer. Keys are pooled in groups of 4 tokens (mean -> RMSNorm -> RoPE at the group's first
        position). Each query attends to the top budget/4 complete groups by relu(q.k) score, plus the
        tokens of its own unfinished group. With fewer complete groups than that, this is plain causal
        attention, and we return None."""
        tc, w = self.tc, self.w
        p = f"layers.{L}.self_attn.indexer."
        T = x.shape[0]
        G4, nh, hd = tc.indexer_compress_ratio, tc.indexer_n_heads, tc.indexer_head_dim
        qk = linear(x, w[p + "index_qk_proj.weight"])
        q = rms(qk[:, : nh * hd].reshape(T, nh, hd), w[p + "q_layernorm.weight"], self.eps)
        q = Rope.apply(q, cos, sin)
        kraw = qk[:, nh * hd :]
        # finish groups: tail (from earlier calls) + new raw keys
        buf = kraw if d["tail"] is None else mx.concatenate([d["tail"], kraw], axis=0)
        if self._marks:
            s0 = int(positions[0]) - (buf.shape[0] - T)  # absolute position of buf[0], a multiple of G4
            for m in self._marks:
                P = int(positions[0]) + m
                self._ck[m][L]["tail"] = own(buf[P // G4 * G4 - s0 : P - s0]) if P % G4 else None
        ngroups = buf.shape[0] // G4
        done = d["kc"].shape[0] if d["kc"] is not None else 0
        if ngroups:
            grp = buf[: ngroups * G4].reshape(ngroups, G4, hd)
            kc = rms(mx.mean(grp.astype(F32), axis=1).astype(BF), w[p + "k_layernorm.weight"], self.eps)
            gpos = (np.arange(done, done + ngroups) * G4)
            c, s = self.rope.cos_sin(gpos)
            kc = Rope.apply(kc[:, None, :], c, s)[:, 0, :]
            d["kc"] = kc if d["kc"] is None else mx.concatenate([d["kc"], kc], axis=0)
        d["tail"] = own(buf[ngroups * G4 :]) if buf.shape[0] % G4 else None
        budget = tc.indexer_budget // G4
        visible = (positions + 1) // G4                  # complete groups each query can see
        if visible.max() <= budget:
            return None
        Gtot = d["kc"].shape[0]
        scores = mx.maximum(q.astype(F32) @ d["kc"].astype(F32).T[None], 0.0)  # [T, nh, G]
        scores = mx.sum(scores, axis=1) / math.sqrt(hd)                         # [T, G]
        gidx = mx.arange(Gtot)[None, :]
        vis = gidx < mx.array(visible)[:, None]
        scores = mx.where(vis, scores, -mx.inf)
        k = min(budget, Gtot)
        top = mx.argpartition(-scores, kth=k - 1, axis=-1)[:, :k]
        sel = mx.zeros((T, Gtot), dtype=mx.bool_)
        sel = mx.put_along_axis(sel, top, mx.array(True), axis=-1) & vis
        tok_sel = mx.repeat(sel, G4, axis=1)                                   # [T, Gtot*4]
        if tok_sel.shape[1] < S:
            tok_sel = mx.concatenate([tok_sel, mx.zeros((T, S - tok_sel.shape[1]), dtype=mx.bool_)], axis=1)
        tok_sel = tok_sel[:, :S]
        kpos = mx.arange(S)[None, :]
        qpos = mx.array(positions)[:, None]
        tail = (kpos >= mx.array(visible * G4)[:, None]) & (kpos <= qpos)
        return tok_sel | tail

    def moe(self, L, x):
        tc, w = self.tc, self.w
        p = f"layers.{L}.mlp."
        T = x.shape[0]
        k = self.topk
        logits = linear(x, w[p + "gate.weight"])
        probs = mx.softmax(logits.astype(F32), axis=-1)
        top = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
        guess = None
        if self.prefetch_k and T == 1 and L + 1 < tc.num_hidden_layers:
            # the next layer's router on this layer's input: a cheap guess of what it will pick
            nl = linear(x, w[f"layers.{L + 1}.mlp.gate.weight"])[0]
            guess = mx.argsort(-nl)[: self.prefetch_k]
            mx.eval(top, guess)
        prof = self.prof
        if prof is not None:
            t0 = time.perf_counter()
        top_np = np.array(top)  # waits for this layer: routing decides what to read from the SSD
        if prof is not None:
            t1 = time.perf_counter()
            prof["router_wait"] += t1 - t0
        tw = mx.take_along_axis(probs, top, axis=-1)
        tw = (tw / mx.sum(tw, axis=-1, keepdims=True)).astype(BF)

        # few tokens (decode): read the missing experts in the background while the GPU computes the shared
        # expert and the cached ones; a prompt pass needs nearly every expert anyway, so it just waits
        overlap = self.overlap and T * k < 64
        slot_of, missing, wait = self.experts.start(L, np.unique(top_np).tolist())
        if prof is not None:
            prof["expert_get"] += time.perf_counter() - t1  # cache bookkeeping; SSD waits are in read_seconds
        if not overlap:
            wait()
            missing = []
        if guess is not None:  # reads run while the GPU does the rest of this layer and the next attention
            self.experts.prefetch(L + 1, np.array(guess).tolist())
        slot_np = np.vectorize(slot_of.__getitem__, otypes=[np.uint32])(top_np)  # [T, k]
        slots = mx.array(slot_np)
        xe = mx.expand_dims(x, (-2, -3))                  # [T, 1, 1, H]

        sp = p + "shared_expert."
        sg = linear(x, w[sp + "gate_proj.weight"])
        shared = linear(sg * mx.sigmoid(sg) * linear(x, w[sp + "up_proj.weight"]), w[sp + "down_proj.weight"])
        shared = mx.sigmoid(linear(x, w[p + "shared_expert_gate.weight"])) * shared
        if missing:
            miss = np.isin(top_np, missing)              # [T, k]: (token, expert) pairs still being read
            hit_e, miss_e = np.argwhere(~miss), np.argwhere(miss)

            def pairs(ents):  # the same per-pair products as the batched call below (bit-identical)
                s_ = mx.array(slot_np[ents[:, 0], ents[:, 1]])[:, None]
                h_ = mx.gather_mm(mx.expand_dims(x[mx.array(ents[:, 0])], (-2, -3)), self.experts.gu_T, rhs_indices=s_)
                g_, u_ = mx.split(h_, 2, axis=-1)
                return mx.gather_mm(g_ * mx.sigmoid(g_) * u_, self.experts.dn_T, rhs_indices=s_).reshape(len(ents), self.H)

            parts = []
            if len(hit_e):
                parts.append(pairs(hit_e))
            mx.async_eval(shared, *parts)                # the GPU starts on these now, while the SSD reads;
            parts.append(pairs(miss_e))                  # the rest is only built here, and evaluated after wait()
            ents = np.concatenate([hit_e, miss_e]) if len(hit_e) else miss_e
            inv = mx.array(np.argsort(ents[:, 0] * k + ents[:, 1]))
            y = (mx.concatenate(parts) if len(parts) > 1 else parts[0])[inv].reshape(T, k, self.H)
        elif T * k >= 64:  # sort (token, expert) pairs by slot so each expert's weights stream once
            flat = slots.reshape(-1)
            order = mx.argsort(flat)
            inv = mx.argsort(order)
            xs = x.reshape(T, 1, self.H)[order // k]              # [T*k, 1, H]
            h = mx.gather_mm(xs, self.experts.gu_T, rhs_indices=flat[order], sorted_indices=True)
            g, u = mx.split(h, 2, axis=-1)
            y = mx.gather_mm(g * mx.sigmoid(g) * u, self.experts.dn_T, rhs_indices=flat[order], sorted_indices=True)
            y = y[inv].reshape(T, k, self.H)
        else:
            h = mx.gather_mm(xe, self.experts.gu_T, rhs_indices=slots)      # [T, k, 1, 1024]
            g, u = mx.split(h, 2, axis=-1)
            y = mx.gather_mm(g * mx.sigmoid(g) * u, self.experts.dn_T, rhs_indices=slots).reshape(T, k, self.H)
        routed = mx.sum(y * tw[..., None], axis=1)
        out = routed + shared
        if missing:
            wait()  # nothing that uses the missing experts' slots has been evaluated yet
        if prof is not None and prof.get("sync_after_experts"):  # profiling only: GPU time of this layer's experts
            t2 = time.perf_counter()
            mx.eval(out)
            prof["expert_gpu"] += time.perf_counter() - t2
        return out

    # ------------------------------------------------------------- forward
    def forward(self, ids, cache, last_only=True, marks=()):
        """ids: list of new token ids. Updates cache in place (new arrays). Returns logits [T or 1, vocab] fp32.
        marks: offsets 0 < m < len(ids); the checkpoints after ids[:m] are left in self.checkpoints
        ({absolute position: checkpoint}). Experts are still read once for the whole call."""
        logits = self.forward_batch([(ids, cache, marks)], last_only)
        self.checkpoints = self.batch_checkpoints[0]
        return logits

    def forward_batch(self, items, last_only=True):
        """One pass over several sequences: items = [(new token ids, cache, marks)]. Projections, routing,
        experts and the output head run on all tokens together, so each layer reads its experts once and
        waits for the router once; attention, the linear-attention recurrence and the n-gram history stay
        per sequence. Returns logits [number of sequences, vocab] (the last token of each), or all tokens'
        logits if last_only is False. Checkpoints per sequence: self.batch_checkpoints."""
        tc, w = self.tc, self.w
        segs, a0, all_ids = [], 0, []
        for ids, cache, marks in items:
            sg = Seg(a0, ids, cache, sorted(m for m in set(marks) if 0 < m < len(ids)), tc.num_hidden_layers)
            segs.append(sg)
            a0 = sg.b
            all_ids += list(ids)
        x = w["embed_tokens.weight"][mx.array(all_ids)]
        h = mx.tile(x, (1, self.hc))                       # hc_count copies of the stream
        for L in range(tc.num_hidden_layers):
            for sg in segs:
                sg.d = sg.cache["layers"][L]
            if L in self.ple_layers:
                parts = []
                for sg in segs:
                    self._marks, self._ck = sg.marks, sg.ck
                    parts.append(self.ple(L, h[sg.a : sg.b], list(sg.ids), sg.d))
                self._marks, self._ck = [], {}
                h = h + (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0))
            pa = f"layers.{L}.attn_hyper_connection."
            mixed, inj = self.hyper(pa, h)
            if tc.layer_types[L] == "linear_attention":
                y = self.linear_attn(L, mixed, segs)
            else:
                y = self.full_attn(L, mixed, segs)
            h = self.inject(h, y, inj)
            mixed, inj = self.hyper(f"layers.{L}.mlp_hyper_connection.", h)
            h = self.inject(h, self.moe(L, mixed), inj)
        for sg in segs:
            sg.cache["pos"] = sg.pos + sg.T
        self.batch_checkpoints = [{sg.pos + m: {"pos": sg.pos + m, "layers": sg.ck[m]} for m in sg.marks} for sg in segs]
        if last_only:
            h = h[-1:] if len(segs) == 1 else h[mx.array([sg.b - 1 for sg in segs])]
        out = self.hyper("hyper_connection_mixer.", h, combine=False)
        logits = linear(out, w["lm_head.weight"]).astype(F32)
        if any(sg.T > 1 for sg in segs):  # a prompt: give its temporary buffers back to the system
            mx.eval(logits,
                    [v for sg in segs for d in sg.cache["layers"] for v in d.values() if isinstance(v, mx.array)],
                    [v for c in self.batch_checkpoints for ck in c.values() for d in ck["layers"]
                     for v in d.values() if isinstance(v, mx.array)])
            mx.clear_cache()
        return logits


class Seg:
    """One sequence's share of a batched pass: tokens [a, b) of the batch."""

    def __init__(self, a, ids, cache, marks, n_layers):
        self.a, self.ids, self.cache, self.marks = a, ids, cache, marks
        self.T, self.b, self.pos = len(ids), a + len(ids), cache["pos"]
        self.ck = {m: [{} for _ in range(n_layers)] for m in marks}
        self.d = None


def sample(logits, temperature, top_k, top_p):
    if temperature <= 0:
        return int(mx.argmax(logits[-1]).item())
    lg = logits[-1] / temperature
    idx = mx.argpartition(-lg, kth=top_k - 1)[:top_k]
    v = lg[idx]
    order = mx.argsort(-v)
    idx, v = idx[order], v[order]
    p = mx.softmax(v)
    keep = (mx.cumsum(p) - p) < top_p
    p = mx.where(keep, p, 0.0)
    choice = mx.random.categorical(mx.log(p))
    return int(idx[choice].item())


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Write a short story about a lighthouse keeper.")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--cache-gb", type=float, default=6.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--chat", action="store_true")
    a = ap.parse_args()
    m = Qwen4MLX(a.cache_gb, a.threads)
    tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")
    prompts = iter(lambda: input("\nyou> ").strip(), "") if a.chat else [a.prompt]
    for p in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False).input_ids
        cache = m.new_cache()
        m.experts.reset_stats()
        t0 = time.perf_counter()
        logits = m.forward(ids, cache)
        nxt = sample(logits, a.temperature, a.top_k, a.top_p)
        pre = time.perf_counter() - t0
        m.experts.reset_stats()
        gen, printed, t1 = [], "", time.perf_counter()
        for _ in range(a.max_new):
            if nxt in (248046, 248044):
                break
            gen.append(nxt)
            s = tok.decode(gen, skip_special_tokens=True)
            print(s[len(printed):], end="", flush=True)
            printed = s
            nxt = sample(m.forward([nxt], cache), a.temperature, a.top_k, a.top_p)
        dt = time.perf_counter() - t1
        ex = m.experts
        tot = ex.hits + ex.misses
        print(f"\n\nprompt {len(ids)} tokens in {pre:.1f}s | {len(gen)} tokens at {len(gen) / dt:.2f} tok/s | "
              f"hit rate {ex.hits / max(tot, 1):.2f} | SSD {ex.read_seconds / max(len(gen), 1) * 1000:.0f} ms/token | "
              f"MLX memory {mx.get_active_memory() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
