"""Model worker for the Rust server (qwen-serve/). Started by it; not meant to be run by hand.

Protocol: one JSON command per line on stdin, one JSON reply per line on stdout (anything else printed goes
to stderr). The worker holds the model, tokenizer, prompt cache and the state of every active sequence; the
Rust side decides which sequences share each pass.

  {"op": "add", "id": 7, "messages": [...], "tools": [...] | null, "max_new": 4096,
   "temperature": 0.7, "top_k": 20, "top_p": 0.8}
      -> {"prompt_tokens": 6512, "reused": 6400}
  {"op": "step", "prefill": [[7, 112]], "decode": [3, 5]}     # 112 prompt tokens of seq 7; 1 token of 3 and 5
      -> {"results": [{"id": 3, "text": "piece"}, {"id": 7, "prompt_done": true, "text": "..."},
                      {"id": 5, "text": "...", "done": true, "finish": "stop", "content": "...",
                       "tool_calls": [...], "usage": {...}}],
          "tokens": 114, "seconds": 0.21, "expert_reads": 160, "read_seconds": 0.09}
  {"op": "cancel", "id": 7} -> {}
"""
import os, sys, json, time, argparse, traceback

PROTO = os.fdopen(os.dup(1), "w", buffering=1)  # replies only; route every print to stderr
os.dup2(2, 1)
sys.stdout = sys.stderr

import serve_qwen4 as V
from prefix_cache import PrefixCache

log = V.log


class Seq:
    def __init__(self, sid, ids, cache, cks, reused, marks, cmd, tools):
        self.id, self.ids, self.cache, self.cks, self.reused, self.marks = sid, ids, cache, cks, reused, marks
        self.done = reused                  # prompt tokens processed so far
        self.tools = tools
        self.max_new = int(cmd["max_new"])
        self.params = (cmd["temperature"], cmd["top_k"], cmd["top_p"])
        self.gen, self.sent, self.feed = [], "", None
        self.t0 = time.perf_counter()
        self.t_first = None


class Worker:
    def __init__(self, a):
        self.a = a
        self.b = V.MLXBackend(a)
        self.m, self.tok, self.store = self.b.m, self.b.tok, self.b.store
        self.pc = PrefixCache(self.b, a.slots, a.prefix_cache_gb, a.max_checkpoints)
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.seqs = {}

    def marks(self, ids, start):
        return V.checkpoint_marks(ids, start, self.im_start, self.a.max_checkpoints)

    # ------------------------------------------------------------ commands
    def add(self, cmd):
        tools = cmd.get("tools") or None
        text = self.tok.apply_chat_template(V.normalize_messages(cmd["messages"]), tools=tools, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=self.a.think)
        ids = self.tok(text, add_special_tokens=False).input_ids
        reused, cache, cks = self.pc.lookup(ids)
        self.seqs[cmd["id"]] = Seq(cmd["id"], ids, cache, cks, reused, self.marks(ids, reused), cmd, tools)
        return {"prompt_tokens": len(ids), "reused": reused}

    def cancel(self, cmd):
        s = self.seqs.pop(cmd["id"], None)
        if s:
            log(f"[{s.id}] cancelled after {len(s.gen)} tokens")
        return {}

    def step(self, cmd):
        items, kinds = [], []
        for sid, n in cmd.get("prefill", []):
            s = self.seqs[sid]
            n = min(n, len(s.ids) - s.done)
            base = s.done
            items.append((s.ids[base : base + n], s.cache, [P - base for P in s.marks if base < P < base + n]))
            kinds.append((s, n))
        for sid in cmd.get("decode", []):
            s = self.seqs[sid]
            items.append(([s.feed], s.cache, ()))
            kinds.append((s, 0))
        if not items:
            return {"results": [], "tokens": 0, "seconds": 0.0, "expert_reads": 0, "read_seconds": 0.0}
        m0, r0, t0 = self.store.misses, self.store.read_seconds, time.perf_counter()
        logits = self.m.forward_batch(items)
        results = []
        for i, (s, n) in enumerate(kinds):
            if n:  # a piece of a prompt
                s.cks.update(self.m.batch_checkpoints[i])
                s.done += n
                if s.done < len(s.ids):
                    s.cks[s.done] = self.b.checkpoint(s.cache)
                    results.append({"id": s.id, "prefilled": s.done})
                    continue
                s.t_first = time.perf_counter()
                log(f"[{s.id}] prompt {len(s.ids)} tokens, reused {s.reused}, ran {len(s.ids) - s.reused} "
                    f"in {s.t_first - s.t0:.1f}s; peak MLX memory {self.b.mx.get_peak_memory() / 2**30:.1f} GB")
                self.pc.save(s.ids, self.b.copy(s.cache), s.cks)
                s.cks = {}
                results.append(dict(self.emit(s, logits[i : i + 1]), prompt_done=True))
            else:
                results.append(self.emit(s, logits[i : i + 1]))
        dt = time.perf_counter() - t0
        return {"results": results, "tokens": sum(len(it[0]) for it in items), "seconds": round(dt, 4),
                "expert_reads": self.store.misses - m0, "read_seconds": round(self.store.read_seconds - r0, 4)}

    def emit(self, s, logits):
        """Sample the next token of s; returns its result (text piece, and the final answer when done)."""
        token = self.b.sample(logits, *s.params)
        if token in V.EOS:
            return self.finish(s, "stop")
        s.gen.append(token)
        full = self.tok.decode(s.gen, skip_special_tokens=False)
        piece = ""
        if not full.endswith("�"):  # not half of a multi-byte character
            piece, s.sent = full[len(s.sent):], full
        if len(s.gen) >= s.max_new:
            r = self.finish(s, "length")
            r["text"] = piece + r["text"]
            return r
        s.feed = token
        return {"id": s.id, "text": piece}

    def finish(self, s, reason):
        self.seqs.pop(s.id, None)
        full = self.tok.decode(s.gen, skip_special_tokens=False)
        rest = full[len(s.sent):]
        if reason == "stop":  # the cache holds prompt + reply: the next turn of this conversation starts here
            self.pc.save(s.ids + s.gen, s.cache, {})
        content, calls = V.parse_tool_calls(full.replace("<|im_end|>", ""), s.tools)
        if calls:
            reason = "tool_calls"
        t = time.perf_counter() - (s.t_first or s.t0)
        log(f"[{s.id}] generated {len(s.gen)} tokens in {t:.1f}s ({len(s.gen) / max(t, 1e-9):.2f} tok/s), "
            f"finish={reason}{' (' + ', '.join(c['function']['name'] for c in calls) + ')' if calls else ''}; "
            f"{self.b.memory()}; prompt cache: {self.pc.describe()}")
        usage = {"prompt_tokens": len(s.ids), "completion_tokens": len(s.gen),
                 "total_tokens": len(s.ids) + len(s.gen), "prompt_tokens_details": {"cached_tokens": s.reused}}
        return {"id": s.id, "text": rest, "done": True, "finish": reason, "content": content,
                "tool_calls": calls, "usage": usage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-gb", type=float, default=6.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--slots", type=int, default=6)
    ap.add_argument("--prefix-cache-gb", type=float, default=3.0)
    ap.add_argument("--max-checkpoints", type=int, default=24)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--experts", type=int, default=None)
    a = ap.parse_args()
    if a.experts:
        os.environ["QWEN_TOPK"] = str(a.experts)
    w = Worker(a)
    PROTO.write(json.dumps({"ready": True, "expert_capacity": w.store.capacity}) + "\n")
    for line in sys.stdin:
        cmd = json.loads(line)
        try:
            reply = getattr(w, cmd["op"])(cmd)
        except Exception as e:  # report, and drop the sequences that were in the failed command
            traceback.print_exc()
            failed = [cmd["id"]] if "id" in cmd else [sid for sid, _ in cmd.get("prefill", [])] + list(cmd.get("decode", []))
            for sid in failed:
                w.seqs.pop(sid, None)
            reply = {"error": f"{type(e).__name__}: {e}", "failed": failed}
        PROTO.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
