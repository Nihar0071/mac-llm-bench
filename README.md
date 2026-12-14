# mac-llm-bench

Running **Qwen4-35B-A3B in full BF16 (114 GB of weights) on a 48 GB MacBook**, by streaming the
mixture-of-experts weights from the SSD. It decodes at about 8 tokens/s and serves a coding agent
(OpenCode) through an OpenAI-compatible API, with a prefix cache, batching and a Rust scheduler.

Every change was benchmarked, and quality is checked with a gate that compares logits against the
unmodified model. All measurements, including the ideas that didn't work, are in [RESULTS.md](RESULTS.md).

The write-up: [Running a 114 GB model on a 48 GB Mac](https://x.com/NiharR007997/status/2132265592799543489) (X Article).

![Where each token's time goes](decode_time_breakdown.png)

## How it works

- **Only the experts a token needs are loaded.** Each layer picks 8 of its 256 experts per token. About 5 GB of
  shared weights stay in memory, plus a 6 GB LRU cache of experts (1,024 of 10,240). Misses are read with
  `pread` straight into a fixed slot pool. Memory is unified, so there's no copy to the GPU. `F_NOCACHE` keeps
  macOS's file cache out of the way.
- **The 41 GB n-gram embedding table is memory-mapped.** Each token reads 16 small rows.
- **The model is written in MLX** ([mlx_qwen4.py](mlx_qwen4.py)): Gated DeltaNet linear attention, gated full
  attention with the sparse indexer, hyper-connections and the MoE. `gather_mm` runs a layer's chosen experts
  as one kernel. A PyTorch version ([stream_qwen4.py](stream_qwen4.py)) came first and is kept for comparison.
- **Prefix cache with checkpoints** ([prefix_cache.py](prefix_cache.py)). Agents resend the whole conversation
  each turn. Most layers use linear attention, which keeps a running state rather than a KV cache, so the
  cache saves checkpoints of that state at message boundaries. A request resumes from the furthest point it
  shares with any saved conversation.
- **Batched passes.** Several conversations go through the model together, so each layer reads its experts
  once for all of them.
- **Rust server** ([qwen-serve/](qwen-serve/)): axum + tokio HTTP front end and scheduler. It drives a
  Python/MLX worker ([worker_qwen4.py](worker_qwen4.py)) over JSON lines, and backs off the batch size when
  the expert cache starts thrashing.

## Results in brief

Apple M5 Pro, 48 GB, internal SSD. OpenCode's 6.5k-token prompt, 6 GB expert cache.

| | Result |
|---|---|
| Decode | ~8.3 tok/s (ceiling ~23 tok/s with every expert in memory) |
| 6.5k-token prompt, nothing cached | 11 s |
| 24k-token agent turn with a cached prefix | 4.9 s |
| 4 agent tasks at once (batched vs one at a time) | 8.5 s vs 15.4 s |
| Fewer experts per token (6 / 4) | 10.0 / 13.2 tok/s, but the quality gate says CHANGED |

Didn't help: speculative decoding (verifying several tokens doesn't reduce expert reads), prefetching guessed
experts, smarter cache eviction, `MLX_METAL_FAST_SYNCH`. Overlapping SSD reads with GPU work: exact, +2–6%.
Details and numbers in [RESULTS.md](RESULTS.md).

## Running it

Needs an Apple-silicon Mac with ~48 GB of memory and ~120 GB free on the SSD.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/hf download Qwen/Qwen4-35B-A3B                    # ~114 GB into ~/.cache/huggingface
cd qwen-serve && cargo build --release && cd ..
qwen-serve/target/release/qwen-serve                       # http://127.0.0.1:8000/v1
```

Server options go before `--`, worker options after it, for example
`qwen-serve/target/release/qwen-serve --max-batch 4 -- --cache-gb 6`. The older single-process Python server
is still there: `.venv/bin/python serve_qwen4.py`.

OpenCode (`~/.config/opencode/opencode.json`):

```json
{
  "provider": {
    "local-qwen": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8000/v1" },
      "models": { "qwen4-35b-a3b-bf16": { "tool_call": true, "limit": { "context": 32768, "output": 4096 } } }
    }
  },
  "model": "local-qwen/qwen4-35b-a3b-bf16"
}
```

## Benchmarks and checks

The benchmarks use a recorded OpenCode request ([fixtures/opencode_request.json](fixtures/opencode_request.json)).

| Script | What it measures |
|---|---|
| `bench_mlx.py` | Prompt and decode speed |
| `bench_ab.py` | Two settings alternated within one process. Use it for small changes, where run-to-run noise (±4%) is bigger than the effect. |
| `profile_decode.py` | Where a token's time goes |
| `bench_batch.py`, `check_batch.py` | Batched passes: speed and correctness |
| `bench_server.py`, `e2e_server.py` | Server throughput; tool calls, streaming, cancellation |
| `quality_gate.py` | Verdict IDENTICAL / SAME / CHANGED against your own references. Make them once with `--make-reference`. |
| `ssd_cold_random.py`, `gpu.py`, `*.swift` | Raw SSD, GPU and memory limits of the machine |
