# Mac LLM capacity benchmarks

Machine: Apple M5 Pro (6P + 12E CPU, 20-core GPU), 48 GB unified memory, macOS 26.6.2, internal SSD.
Measured 2026-12-12 with normal apps open (Chrome, VS Code, Claude, Colima Docker VM).

## Results

| What | Measured | Why it matters |
|---|---|---|
| Metal recommended working set | 37.4 GB | Hard ceiling on GPU memory without changing `iogpu.wired_limit_mb` |
| Largest single Metal buffer | 28.1 GB | One tensor/file chunk can't exceed this |
| GPU memory bandwidth (read) | ~280 GB/s | Upper bound on decode speed when weights are in RAM |
| GPU matmul, FP16 / BF16 / FP32 | 29.5 / 28.9 / 7.1 TFLOPS | BF16 is native and as fast as FP16; prompt processing is fast |
| SSD read, cold, random 1–4 MB chunks, 4+ threads | ~13 GB/s | Upper bound for streaming experts from disk |
| SSD read, cold, 1 thread | 3–8 GB/s | Streaming needs parallel reads |
| SSD sequential write | ~10 GB/s | |
| **Model memory before macOS starts compressing** | **~16 GB** (with apps as they are) | The "comfortable" budget |
| Model memory at which pressure hits "warn" | 20 GB | Don't go here |

### How the memory budget test works
`fill.swift` allocates 2 GB GPU-shared Metal buffers, fills them with random (incompressible) bytes,
and stops as soon as macOS starts compressing (>2 GB growth), swapping (>0.3 GB) or reports pressure.
With apps open: free memory ran out at 16 GB, compression started at 18 GB, pressure went to "warn" at 20 GB.

Where the other ~30 GB goes: ~3.4 GB wired (kernel), ~6 GB compressor (holding ~22 GB of app memory
compressed), and apps' active/inactive memory. The Colima Docker VM alone held 4.5–9 GB during testing.

### Pitfalls found while testing
- PyTorch MPS allocations are not a reliable way to test memory: constant-filled tensors compress to
  nothing, and without `torch.mps.synchronize()` the work is never done. Both gave impossible results
  (144 GB and 290 GB "held"). Use the Metal test and check `phys_footprint`.
- `F_NOCACHE` doesn't stop macOS from caching a file you just wrote: half of a 32 GB test file stayed in
  RAM, which inflated random-read results to ~21 GB/s. `ssd_cold_random.py` only reads uncached chunks
  (checked with `mincore`).
- An earlier version of the memory test, with looser stop rules, got the process killed (exit 137) and grew swap by 2 GB.

## What this means for Qwen4-35B-A3B (estimates, not measured)

| Approach | Resident memory | Fits comfortably now? | Expected decode speed |
|---|---|---|---|
| BF16 fully in RAM | ~114 GB | No | — |
| 4-bit, n-gram table on SSD | ~22 GB (reported) | No (needs ~6 GB freed, e.g. stop Colima + Chrome) | Fast, bandwidth-bound |
| 3-bit | ~18 GB (reported) | Borderline | Fast |
| **BF16 with experts streamed from SSD** | ~4 GB dense layers + expert cache sized to budget | **Yes**, at ~10–14 GB | ~6 tok/s with no cache hits, more with caching |
| 4-bit with experts streamed | ~1 GB dense + cache | Yes, easily | ~4x the BF16 rate |

Streaming math (assumes ~33B of the 35B core params are in the 256 routed experts):
33B / (40 layers × 256 experts) ≈ 3.2M params ≈ 6.4 MB per expert in BF16.
Per token: 8 experts × 40 layers × 6.4 MB ≈ 2 GB → at 13 GB/s ≈ 6 tok/s with zero cache hits.
Expert chunks of ~6 MB sit right in the SSD's best range (1–8 MB random reads).
In-RAM ceiling for comparison: ~6 GB of active BF16 weights per token at 280 GB/s ≈ 45 tok/s.

## Rerun
Run from this folder (`cd ~/Desktop/Coding/mac-llm-bench`):
```bash
swiftc -O metalinfo.swift -o metalinfo && ./metalinfo
python3 gpu.py
swiftc -O fill.swift -o fillmetal && ./fillmetal          # memory budget; stops itself early
python3 ssd_make_testfile.py ~/Desktop/testfile.bin       # writes a 32 GB file; its random numbers are cache-inflated
python3 -I ssd_cold_random.py ~/Desktop/testfile.bin      # trustworthy cold random reads
rm ~/Desktop/testfile.bin                                 # delete the 32 GB test file
```

## BF16 Qwen4-35B-A3B with experts streamed from the SSD (2026-12-12)

`stream_qwen4.py` keeps 5.3 GiB of weights in GPU memory (attention, norms, routers, shared experts,
embeddings, lm_head) and reads routed experts (64 GB) from the SSD into a 6 GiB LRU cache, 4 MiB + 2 MiB
per expert, 8 parallel reads. The 41 GB n-gram table is memory-mapped. MTP and vision are skipped.

Correctness (`verify_streaming.py`): streamed experts match transformers' reference within BF16 rounding
(0 difference for 32 tokens, ~0.5% for single tokens), n-gram rows match exactly, perplexity on a plain
English passage is 3.46.

| Metric | Result |
|---|---|
| Decode speed | 4.6 tok/s average; 2.0 tok/s for the first 10 tokens, 5.4 tok/s once the cache is warm |
| Expert cache hit rate | 75% (6 GiB cache = 1024 of 10,240 experts) |
| SSD read per token | 0.5 GB |
| Prompt processing (48 tokens) | 10.7 s, reading 22.6 GB of experts |
| Process memory (phys_footprint) | 13.4 GB |
| macOS memory pressure / swap | stayed normal / unchanged the whole run |

Where a warm decode step goes (`profile_decode.py`, 262 ms with timing syncs):
routed experts 143 ms (of which SSD reads 54 ms), linear attention 31, hyper-connections 25,
full attention 19, router 11, shared expert 9, everything else 25.
So the SSD is not the main bottleneck: ~90 ms per token is Python/launch overhead in the expert loop
(40 GPU→CPU syncs to read routing decisions, ~1,600 small kernel launches, copies into GPU memory).

## Using the BF16 streaming model from OpenCode

`serve_qwen4.py` wraps the streaming runner in an OpenAI-compatible server (`http://127.0.0.1:8000/v1`, model id
`qwen4-35b-a3b-bf16`). It handles Qwen4's XML tool-call format, streams over SSE, and reuses the saved
model state when a new request extends an earlier one (agents resend the whole conversation every turn).
OpenCode is pointed at it by `~/.config/opencode/opencode.json`.

Checks: continuing from a saved state gives the same perplexity as a fresh run (2.003 vs 2.003, KL 0.01,
the same size as BF16 noise between prompt lengths). A tool call and a tool-result follow-up work over curl.

OpenCode run, "calc.py has a bug in add(). Fix it." (it read the file, edited `-` to `+`, explained): 2 min 19 s.

| Step | Prompt tokens (reused) | Time |
|---|---|---|
| First turn: OpenCode's system prompt + 12 tools | 6514 (0) | 79.5 s prefill (read 119 GB of experts), 8 s to write the `read` call |
| Title request (separate small prompt) | 484 (0) | 15 s, runs alongside |
| After reading the file | 6578 (6538) | 6.3 s prefill, 18.7 s to write the `edit` call |
| After the edit | 6656 (6636) | 3.6 s prefill, then the short reply |

Decode during agent work: ~3 tok/s. Footprint peaked at 17.2 GB during the 6.5k-token prefill (above the
~14-16 GB comfortable zone); swap did not grow. Prefill runs in 4096-token chunks, and a chunk that size
touches nearly every expert, so a 6.5k prompt reads all experts twice: a bigger chunk or layer-by-layer
prefill would roughly halve the first turn.

## Speeding up decode (measured with `bench_decode.py`: OpenCode's 6.5k-token first prompt, 6 GB expert cache)

| Version | tok/s | Prefill 6.5k tokens | Footprint |
|---|---|---|---|
| Before (fresh GPU tensor per loaded expert) | 3.73 | 56 s | 16.1 GB |
| Preallocated GPU expert pool, pinned staging, async copies | 5.68 | 41 s | 14.7 GB |
| + prefetch of the next layer's top-4 guessed experts (default) | 5.73 | 41 s | 14.7 GB |
| same, 8 GB cache | 5.95 | | 16.7 GB |
| same, 10 GB cache | 5.97 | | 18.8 GB |

Short chat prompt: ~7.0 tok/s.

What the profiling showed:
- Copying each newly read expert into a freshly allocated GPU tensor ran at ~8 GB/s and cost 98 ms/token,
  more than the SSD reads. Reading into pinned buffers and copying into a fixed pool without waiting: 3 ms.
- Batching the 8 experts of a layer into one matmul is slower on MPS (gathering 48 MB of weights per layer
  costs more than the launches it saves): 34.7 ms vs 14.8 ms per 40 layers in a microbenchmark.
- Prefetching all 8 guesses per layer hurt (5.43 tok/s): only ~37% are right and wrong ones steal SSD
  bandwidth. The top 4 are right ~52% of the time. Output with prefetch is bit-identical to without.
- A bigger cache barely helps now: SSD reads are ~50 ms of ~175 ms per token.
- What is left is ~7,000 small GPU ops per token (1,800 dtype-conversion copies, 1,700 multiplies,
  1,300 matmuls) plus 40 router readbacks per token that stop the CPU and GPU from overlapping.
- torch.compile works on MPS (hyper-connection 0.135 -> 0.071 ms, one delta-rule step 0.245 -> 0.072 ms)
  but gave only ~10% end to end; compiling whole layers recompiles per layer and is slower. Compiled
  linear attention showed teacher-forced KL 0.09 vs eager (BF16 noise is ~0.01), unexplained, so it is not used.
  The next large step would be a native MLX/Metal decode path with fused kernels.

## Native MLX version (`mlx_qwen4.py`, now the server default)

The model math is re-implemented in MLX from transformers' `modeling_qwen4_moe.py` (text-only, batch 1):
hyper-connections, n-gram PLE, Gated DeltaNet linear attention (mlx-lm's Metal kernel, fp32 like
transformers), gated full attention with the QSA indexer (sparse top-512 groups past ~2k tokens), MoE.
Routed experts live in one MLX array per projection; a miss is `pread` straight into its slot (unified
memory, no copy) and `gather_mm` runs the chosen experts as one kernel.

Correctness (`compare_mlx_torch.py`, both versions side by side):
- perplexity on the bicycle passage: MLX 3.44, PyTorch 3.46
- 6.5k-token OpenCode prompt, 16 decode steps on identical tokens: KL 0.002, same top token 16/16
- prompt positions differ more (KL ~0.07-0.2), but PyTorch differs from itself by more than that between a
  whole-prompt pass and token-by-token (KL 0.11): near-tied expert choices flip with rounding.

Speed (`bench_mlx.py`, OpenCode's 6.5k prompt, 6 GB expert cache):

| | PyTorch (best) | MLX |
|---|---|---|
| prefill 6.5k tokens | 41 s | 11 s (reads each expert once: 62 GB) |
| decode | 5.73 tok/s | 7.6 tok/s |
| decode, 10 GB cache | 5.97 tok/s | 8.0 tok/s |
| decode with SSD reads skipped (compute only) | | 23 tok/s |
| OpenCode "fix the bug" run | 2 min 19 s (original) | 41 s |
| server process memory after a 6.5k prompt | 16-17 GB | 13 GB |

Where the time goes now: ~66 ms/token of SSD reads (near the drive's 11-12 GB/s) + ~45-65 ms of compute.
Tried and rejected:
- Prefetching the next layer's guessed experts: 7.63 -> 7.43 (top 4) / 6.68 (top 8) tok/s. Guesses are ~65%
  right and the wrong ones use SSD bandwidth that the real reads need. Kept behind `QWEN_PF=n`, off by default.
  Giving guesses their own 16 slots keeps the hit rate but does not make it faster.
- Smaller read chunks / more threads: at most ~10% on the raw read benchmark.
- Smarter eviction: replaying a recorded 300-token trace, decayed-LFU beats LRU by only 0.02 hit rate
  (0.644 vs 0.624 at 6 GB); the clairvoyant optimum is 0.79, so LRU stays.
- MLX keeps freed buffers: the server reached 22 GB after a long prompt until the buffer cache was capped
  (512 MB) and cleared after each prompt.

## Fewer experts per token, and MLX_METAL_FAST_SYNCH (ideas from Apple ML research)

`QWEN_TOPK=k` (or `serve_qwen4.py --experts k`) runs k routed experts per token instead of the trained 8,
following MoE-PHDS (Apple, Dec 2025: pretrained MoEs tolerate a different k at runtime). No retraining.

| Experts | tok/s (6.5k ctx) | SSD ms/token | Prose ppl | Code ppl | Same top token as k=8* | KL vs k=8* |
|---|---|---|---|---|---|---|
| 8 | 8.29 | 60 | 3.44 | 1.71 | 100% | 0 |
| 6 | 10.02 | 47 | 3.62 | 1.76 | 96.9% | 0.063 |
| 4 | 13.18 | 30 | 4.47 | 1.90 | 92.5% | 0.166 |

*on a 160-token coding answer written by k=8, read by each version (`quality_topk.py`).
All three wrote correct iterative Fibonacci code; the k=6 answer had one wrong row in its explanation table.

- `MLX_METAL_FAST_SYNCH=1` (Apple's distributed-inference article): no change (8.28 vs 8.29 tok/s; compute-only
  23.13 vs 23.09).
- SpecMD's least-stale eviction on the recorded 300-token trace: 0.636 vs LRU 0.624 hit rate at 6 GB, equal at
  8 and 10 GB. Not worth it.

## Research: further techniques, ranked for this setup (SSD ~60 ms + compute ~43 ms per token)

Measured on the recorded 300-token trace: verifying 2/3/4 tokens per pass needs 12.8/16.7/20.4 unique experts
per layer, but through the 6 GB LRU that is 122/126 reads per token vs 120 one at a time. Speculative decoding
(MTP head) therefore does not cut SSD reads here; it could only amortize compute (~10-20% at best).

Candidates, most promising first:
1. Cache-aware routing (Qualcomm arXiv 2412.00099, up to 2x on phones; CECAR arXiv 2611.20119): nudge the
   router toward experts already cached. Training-free, lossy. Cheap to test with quality_topk.py + bench.
2. Per-token dynamic k (ASET, ACL Findings 2026; Elbow routing, ICLR 2026): drop only low-weight experts
   instead of a fixed k=6. Training-free. Cheap to test.
3. Mixed precision on misses (HOBBIT arXiv 2411.01433; SliceMoE arXiv 2512.12990): cached experts stay BF16,
   a miss loads a 4/8-bit copy (2-4x fewer bytes). Needs a quantized copy on disk (+16-32 GB).
4. Lossless exponent compression (DFloat11 arXiv 2504.11651): ~30% fewer bytes, bit-exact BF16, but needs a
   Metal Huffman-decoding kernel; CPU decoding cannot keep up with ~10 GB/s. At most ~15% end to end.
5. Saved-state checkpoints along a conversation so OpenCode branches stop re-reading all experts (15-18 s).

## Prefix cache with checkpoints (vLLM-style serving, step 1)

`prefix_cache.py` + `mlx_qwen4.py` (`forward(..., marks=)`, `checkpoint`, `restore`). While a prompt is
processed, the model keeps checkpoints at message starts (>=256 tokens apart, max 24 per conversation): the
linear-attention/conv/n-gram/indexer-tail state, 61.5 MB each. Experts are still read once per pass; only the
recurrence is split. A new request resumes from the furthest point it shares with any saved conversation
(its end, or a checkpoint inside it, with the KV sliced from that conversation). Saved conversations that are
a prefix of a newer one are folded into it. Budget `--prefix-cache-gb 3`, `--slots 6`.

Correctness: resuming at a checkpoint vs. running the prompt in the same two pieces: KL 0.000 (pos 4801) and
0.003 (pos 2412); 24 greedy tokens identical.

Also fixed: MLX slices keep their parent buffer alive, so each saved conv state pinned that layer's whole
prompt-chunk buffer (up to ~3.8 GB per saved state after an 8k chunk). States are now copied.

Server test (4.8k-token conversation, 8 experts):

| Request | Before (exact-prefix only) | Now |
|---|---|---|
| new conversation | 11.2 s prefill | 11.2 s (reused 0) |
| follow-up | reused | 1.4 s (reused 4806) |
| earlier message edited (part 4 of 6) | full re-run, ~11 s | 6.7 s (resumed at 3243, ran 1565) |
| back to an older conversation after another one | reused if still in a slot | 1.7 s (reused 4806) |

Limit: any pass over more than ~1000 new tokens still reads nearly all experts (~58-62 GB, ~5-6 s), so a
branch saves the compute for the shared part, not the expert reads.

## Batched passes across conversations (vLLM-style serving, step 2)

`Qwen4MLX.forward_batch([(ids, cache, marks), ...])`: one pass for several sequences. Projections, routing,
experts, hyper-connections and the output head run on all tokens together, so each layer reads its experts
once and waits for its router once. Attention, the linear-attention recurrence (batched kernel when every
sequence has one token), the conv states and the n-gram history stay per sequence. `forward()` is now a batch
of one (same results: prose perplexity 3.44 before and after).

Correctness (`check_batch.py`): a sequence's result is bit-identical whichever sequence shares its batch;
prompts processed together vs alone KL <= 0.0003; one sequence decoding while another's prompt runs, KL 0.00001.
Batched decode differs from solo decode by rounding only (first difference: 6e-8 in layer 1, same inputs;
multi-row matmuls round differently and the model amplifies it), and quality is unchanged: perplexity over 147
tokens fed one at a time, alone 2.400 vs in a batch of 3 2.367.

Benchmark (`bench_batch.py`, raw numbers in `bench_batch_results.json` (6 GB cache) and
`bench_batch_results_9gb.json`). "1 at once" = each conversation alone, i.e. the server before batching.

Decode, total tokens/s across N conversations (6 GB expert cache / 9 GB):

| Workload | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| agents: 6.5k-token OpenCode prompt, different tasks | 8.46 / 9.17 | 10.77 / 11.30 | 13.98 / 15.45 | **16.49 / 17.37 (1.95x / 1.89x)** |
| unrelated short chats | 8.95 / 9.78 | 10.46 / 10.77 | 11.75 / 12.07 | 9.13 / 11.49 |

- Each conversation gets slower (4 agents: 4.1 tok/s each) while the total rises: batching is for throughput
  when several requests are waiting, not for one request's speed.
- Agents share a prompt, so they share experts: 4 at once read 0.70 GB per generated token vs 0.82 alone.
- Unrelated chats share few experts. At 4 the 6 GB cache thrashes (1204 expert reads/step, 1.02x); 9 GB
  brings it back to 1.17x. A scheduler should cap the batch by the experts it needs (~3 unrelated, 4+ agents
  at 6 GB).
- Per-step compute also grows (4 agents: ~100 ms of non-SSD time vs ~60 ms alone): attention, the
  recurrence and Python dispatch are still per sequence.

Prefill, new prompts of ~1.5k tokens each:

| Prompts | One by one | Together |
|---|---|---|
| 2 (3.0k tokens) | 13.4 s, 116.6 GB read | **9.1 s, 60.7 GB read** |
| 4 (6.0k tokens) | 27.6 s, 230.7 GB read | **13.1 s, 62.0 GB read** |

Any prompt pass reads nearly every expert once, so prompts that arrive together should always share a pass.
Peak MLX memory 16.6 GB (6 GB cache) / 19.6 GB (9 GB cache).

## Rust server with a scheduler (vLLM-style serving, step 3)

`qwen-serve/` (Rust: axum + tokio) is the HTTP front end and scheduler; it starts `worker_qwen4.py`, which holds
the model, tokenizer, prompt cache and every active conversation's state, and runs one batched pass per
`step` command (JSON lines over the worker's stdin/stdout).

    cd ~/Desktop/Coding/mac-llm-bench && qwen-serve/target/release/qwen-serve [--max-batch 4] [--max-seqs 8] [-- --cache-gb 6 --experts 6]

Scheduling, per pass: every waiting prompt token (all of them if <= 1.5x `--prefill-chunk` 8192, so prompts
that arrive together read the experts once), plus up to `cap` generating conversations, oldest first. `cap`
starts at `--max-batch` and drops by one after 8 generating steps that need more than 60% of the expert cache
per step (thrash), and grows back after 64 calm steps. New requests arriving at an idle server are gathered
for 150 ms. Clients that disconnect are cancelled at the next pass. Streaming holds back possible tool-call
text exactly as before; tool calls are parsed by the worker with the tool schemas.

Checked (`e2e_server.py`): streamed tool call with typed arguments, non-streaming answer, client disconnect
mid-stream (cancelled, next request fine), four concurrent streams. Both servers' processes exit cleanly.

Fixes found by the benchmark (applied to both servers before the final runs):
- The prompt-cache checkpoint rule skipped the start of a short final message, so four tasks sharing a 6.5k
  history reused only 3.3k tokens. The start of the final message is now always a checkpoint
  (`serve_qwen4.checkpoint_marks`): they now reuse 6493 tokens.
- serde_json sorted JSON object keys, which reordered tool schemas in the prompt (6498 vs 6514 tokens). Fixed
  with `preserve_order`.

`bench_server.py`, fresh server each, greedy, 128 max new tokens (`bench_server_python.json`,
`bench_server_rust.json`; first runs before the fixes in `*_first.json`):

| Workload | Python server (one request at a time) | Rust server (batched) |
|---|---|---|
| 1 agent request, 6.5k prompt, nothing cached | 18.1 s | 17.8 s |
| 4 agent tasks at once, same history | 15.4 s total, first answer 9.3 s avg / 15.2 s max | **8.5 s total**, 8.0 s avg / 8.4 s max |
| 4 unrelated chats at once | 58.3 s, 8.78 tok/s, first token 22.2 s avg / 44.1 s max | **52.3 s, 9.78 tok/s, first token 3.0 s avg / 3.8 s max** |

(Before the checkpoint fix, 4 agent tasks took 51.3 s on the Python server and 44.0 s on the Rust one.)
- The scheduler capped the four unrelated chats at 3 at a time on its own (1206 expert reads per step with 4,
  cache holds 1024), matching bench_batch.py.
- No overhead for a single request: 17.8 vs 18.1 s.
- Peak MLX memory 20.3 GB, from the first 6.5k-token prompt pass (8192-token chunks).
- Tuning left: the 150 ms gather window missed a request that arrived 150 ms after the first (it got its own
  short pass).

## Quality gate and decode profile

`quality_gate.py`: fixed checks against references saved from the 8-expert model (`quality_ref/`): prose and
code perplexity, decode-path logits on 3 prompts (OpenCode's 6.5k agent prompt, a story, a coding question;
64 tokens each, teacher-forced on the reference's answer), and a typed tool call. Verdict IDENTICAL (every
logit bit-identical) / SAME (top token >= 95%, mean KL <= 0.05, perplexity within 2%, tool call OK) / CHANGED.

| Run | OpenCode agent: same top / KL | Story | Code | Prose / code ppl | Verdict |
|---|---|---|---|---|---|
| unchanged code (`quality_gate_baseline.json`) | 100% / 0 | 100% / 0 | 100% / 0 | 3.443 / 1.844 | IDENTICAL |
| 6 experts (`quality_gate_experts6.json`) | 95.3% / 0.26 | **62.5% / 0.62** | 93.8% / 0.07 | 3.620 / 1.900 | CHANGED |

Runs are deterministic, so exact optimizations must come out IDENTICAL. The 6-expert mode costs much more on
creative writing than the earlier coding-only check suggested (story: top token agrees 62.5%).

`profile_decode.py` (`profile_decode.json`), one token at 6.5k context, 8 experts, 48 steps each:

| Part | ms/token |
|---|---|
| SSD reads (GPU idle meanwhile) | 50-62 |
| GPU up to each layer's routing decision (attention, norms, hyper-connections, router) | 31 |
| GPU on experts (after their reads) | 24.5 |
| GPU output head | 4 |
| CPU: Python, dispatch, cache bookkeeping | ~8 |
| total | 117-124 (8.1-8.5 tok/s) |

Without SSD reads: 44 ms/token, of which Python/dispatch only 3.5 ms.
- SSD and GPU work strictly alternate. The experts' 24.5 ms (shared expert + cached experts) could run while
  the missing experts load: an exact change worth up to ~15-25 ms/token.
- The 31 ms before routing is ~40 layers of many small GPU kernels; fusing them (mx.compile) is the second
  lever (rounding may change: should pass as SAME).
- Python overhead is small (~4-8 ms): rewriting the model loop in Rust/C++ would not pay.

## Overlapping SSD reads with GPU work (decode)

`ExpertPool.start()` starts the reads of a layer's missing experts in background threads and returns at once.
For passes with few tokens (decode, small batches), `moe()` queues the shared expert and the already-cached
experts on the GPU (`mx.async_eval`) while the reads run, builds the rest of the layer's graph, and only then
waits for the SSD. Splitting the expert products into cached and missing groups is bit-identical (checked at 1,
2, 4 tokens). `QWEN_OVERLAP=0` turns it off. Prompt passes need nearly every expert and are unchanged.

Quality gate: **IDENTICAL** (every logit bit-identical on all 3 prompts, same perplexities, tool call OK).

Speed, 6.5k-token OpenCode context, 8 experts:

| Measurement | Off | On |
|---|---|---|
| bench_mlx, first version (graph finished after the reads), 2 runs | 8.59, 8.65 tok/s | 9.09, 9.17 tok/s |
| bench_mlx, final version, 2 runs | 8.07, 8.16 tok/s | 8.20, 8.48 tok/s |
| bench_ab.py, 10 interleaved 24-token blocks per side, same process | 136.6 ms (median) | 130.8 ms; mean saving 2.2 ms |

Net: a small, consistent gain of about 2-6%, far below the ~15-25 ms ceiling the profile suggested. The
profile shows why: the time blocked on the SSD fell ~6-7 ms and the GPU wait at routing ~6-7 ms, but CPU time
rose ~7 ms per token (more MLX ops per layer and an extra GPU submission per layer via async_eval), and only
~0.35 ms/layer of GPU work (cached experts + shared expert) exists to hide ~1.5 ms/layer of reads.
Run-to-run spread between separate runs (8.1-8.7 tok/s for the same code) is larger than the effect, so
bench_ab.py (interleaved A/B in one process) is the tool for small changes from now on.
