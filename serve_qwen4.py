"""OpenAI-compatible server for the SSD-streaming BF16 Qwen4-35B-A3B.

  .venv/bin/python serve_qwen4.py                    # MLX version (mlx_qwen4.py), http://127.0.0.1:8000/v1
  .venv/bin/python serve_qwen4.py --backend torch    # PyTorch version (stream_qwen4.py)

Endpoints: GET /v1/models, POST /v1/chat/completions (streaming and non-streaming, tool calls).

Prompt caching: coding agents resend the whole conversation every turn. The server keeps the model state
for recent conversations, plus checkpoints at message starts inside them (prefix_cache.py), and a new request
only runs the tokens after the furthest point it shares with one of them.
"""
import os, sys, json, time, copy, re, uuid, argparse, threading, traceback
from prefix_cache import PrefixCache
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "qwen4-35b-a3b-bf16"
EOS = {248046, 248044}
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- tool calls (Qwen4 XML format)

def parse_tool_calls(text, tools):
    """Split model output into (content, [tool_call dicts]). Format, from the chat template:
    <tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>"""
    schemas = {}
    for t in tools or []:
        f = t.get("function", t)
        schemas[f.get("name")] = (f.get("parameters") or {}).get("properties") or {}
    i = text.find(TOOL_OPEN)
    if i < 0:
        return text, []
    content, calls = text[:i].strip(), []
    for block in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text[i:], re.S):
        m = re.search(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", block, re.S)
        if not m:
            continue
        name, body = m.group(1).strip(), m.group(2)
        props, args = schemas.get(name, {}), {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            key, raw = pm.group(1).strip(), pm.group(2)
            typ = (props.get(key) or {}).get("type")
            if typ == "string":
                args[key] = raw
            else:
                try:
                    args[key] = json.loads(raw)
                except ValueError:
                    args[key] = raw
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return content, calls


def normalize_messages(messages):
    """OpenAI messages -> what the Qwen4 chat template expects (tool arguments as dicts, text content)."""
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):  # keep text parts only; this server is text-only
            m["content"] = "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text")
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = copy.deepcopy(c)
                a = c.get("function", {}).get("arguments")
                if isinstance(a, str):
                    try:
                        c["function"]["arguments"] = json.loads(a) if a.strip() else {}
                    except ValueError:
                        c["function"]["arguments"] = {"input": a}
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


# ---------------------------------------------------------------- engine with prompt caching

def checkpoint_marks(ids, start, im_start, max_checkpoints):
    """Where to keep checkpoints while processing prompt tokens after `start`: message starts, at least 256
    tokens apart (more if there would be too many), plus always the start of the final message, the point
    where a retry, an edited last message or a parallel task with the same history branches off."""
    starts = [i for i in range(start + 1, len(ids)) if ids[i] == im_start]
    last = starts[-2] if len(starts) >= 2 else None  # starts[-1] opens the reply: the saved end state covers it
    gap = 256
    while True:
        out, prev = [], start
        for i in starts[:-1]:
            if i - prev >= gap or i == last:
                out.append(i)
                prev = i
        if len(out) <= max_checkpoints:
            return out
        gap *= 2


class MLXBackend:
    def __init__(self, a):
        import mlx.core as mx
        import mlx_qwen4 as M
        from transformers import AutoTokenizer
        self.mx, self.M = mx, M
        self.m = M.Qwen4MLX(a.cache_gb, a.threads)
        self.tok = AutoTokenizer.from_pretrained(f"{self.m.snap}/tokenizer-compat")
        self.store = self.m.experts
        self.expert_bytes = M.EXPERT_BYTES

    def new_cache(self):
        return self.m.new_cache()

    can_resume = True

    def copy(self, cache):
        return self.M.Qwen4MLX.copy_cache(cache)

    def checkpoint(self, cache):
        return self.m.checkpoint(cache)

    def restore(self, cache, ck):
        return self.m.restore(cache, ck)

    def arrays(self, obj):
        return [v for d in obj["layers"] for v in d.values() if isinstance(v, self.mx.array)]

    def run(self, ids, cache, marks=()):
        """Returns (logits, {position: checkpoint} for the marks)."""
        logits = self.m.forward(ids, cache, marks=marks)
        return logits, self.m.checkpoints

    def sample(self, logits, temperature, top_k, top_p):
        return self.M.sample(logits, temperature, top_k, top_p)

    def memory(self):
        return f"MLX memory {self.mx.get_active_memory() / 2**30:.1f} GB"


class TorchBackend:
    def __init__(self, a):
        import torch
        from transformers.cache_utils import DynamicCache
        import stream_qwen4 as S
        self.torch, self.S, self.DynamicCache = torch, S, DynamicCache
        self.model, self.store, _, self.tok, self.tc = S.build(a.cache_gb, a.threads)
        self.expert_bytes = S.EXPERT_BYTES

    def new_cache(self):
        return self.DynamicCache(config=self.tc)

    can_resume = False  # no checkpoints: only exact-prefix reuse

    def copy(self, cache):
        return copy.deepcopy(cache)

    def arrays(self, obj):
        return []

    def run(self, ids, cache, marks=()):
        with self.torch.no_grad():
            x = self.torch.tensor([ids], device=self.S.DEV)
            return self.model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1], {}

    def sample(self, logits, temperature, top_k, top_p):
        return int(self.S.sample(logits, temperature, top_k, top_p).item())

    def memory(self):
        return f"footprint {self.S.footprint_gb():.1f} GB"


class Engine:
    def __init__(self, a):
        self.a = a
        # MLX streams belong to the thread that made them: load and run the model on one worker thread
        self.worker = ThreadPoolExecutor(1)
        self.b = self.worker.submit(MLXBackend if a.backend == "mlx" else TorchBackend, a).result()
        self.tok, self.store = self.b.tok, self.b.store
        self.cache = PrefixCache(self.b, a.slots, a.prefix_cache_gb, a.max_checkpoints)
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.lock = threading.Lock()

    def _marks(self, ids, start):
        return checkpoint_marks(ids, start, self.im_start, self.a.max_checkpoints) if self.b.can_resume else []

    def generate(self, *args):
        return self.worker.submit(self._generate, *args).result()

    def _generate(self, messages, tools, max_new, temperature, top_k, top_p, on_text):
        """Runs one request. on_text(piece) is called with new text; returns (full text, finish_reason, usage)."""
        kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=self.a.think)
        text = self.tok.apply_chat_template(normalize_messages(messages), tools=tools or None, **kw)
        ids = self.tok(text, add_special_tokens=False).input_ids
        reused, cache, cks = self.cache.lookup(ids)

        self.store.reset_stats()
        t0 = time.perf_counter()
        new, C = ids[reused:], self.a.prefill_chunk
        marks = self._marks(ids, reused)
        for s in range(0, len(new), C):
            chunk = new[s : s + C]
            base = reused + s
            logits, got = self.b.run(chunk, cache, [P - base for P in marks if base < P < base + len(chunk)])
            cks.update(got)
            if s + C < len(new):
                if self.b.can_resume:
                    cks[base + len(chunk)] = self.b.checkpoint(cache)
                log(f"  prefill {s + C}/{len(new)} tokens ({time.perf_counter() - t0:.0f}s)")
        nxt = self.b.sample(logits, temperature, top_k, top_p)
        prefill_s = time.perf_counter() - t0
        log(f"prompt {len(ids)} tokens, reused {reused}, ran {len(new)} in {prefill_s:.1f}s "
            f"(read {self.store.misses * self.b.expert_bytes / 1e9:.1f} GB of experts)")
        # state after the prompt: lets a retry, or a reply that the client re-renders differently, reuse it
        self.cache.save(ids, self.b.copy(cache), cks)

        gen, sent, finish = [], "", "length"
        t1 = time.perf_counter()
        for _ in range(max_new):
            token = nxt
            if token in EOS:
                finish = "stop"
                break
            gen.append(token)
            full = self.tok.decode(gen, skip_special_tokens=False)
            if full.endswith("\ufffd"):  # half of a multi-byte character
                piece = ""
            else:
                piece, sent = full[len(sent):], full
            if piece and not on_text(piece):
                finish = "cancelled"
                break
            nxt = self.b.sample(self.b.run([token], cache)[0], temperature, top_k, top_p)
        dt = time.perf_counter() - t1
        full = self.tok.decode(gen, skip_special_tokens=False)
        if full[len(sent):]:
            on_text(full[len(sent):])
        if finish == "stop":  # the chat template closes an assistant turn with <|im_end|>\n
            self.cache.save(ids + gen, cache, {})
        log(f"generated {len(gen)} tokens in {dt:.1f}s ({len(gen) / max(dt, 1e-9):.2f} tok/s), finish={finish}, "
            f"{self.b.memory()}; prompt cache: {self.cache.describe()}")
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(gen), "total_tokens": len(ids) + len(gen),
                 "prompt_tokens_details": {"cached_tokens": reused}}
        return full, finish, usage


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine = None

    def log_message(self, fmt, *args):
        log(self.address_string(), fmt % args)

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self._json(400, {"error": {"message": "bad JSON"}})
        if os.environ.get("QWEN_LOG_REQUESTS"):
            with open("requests.log", "a") as f:
                f.write(json.dumps(req) + "\n")
        a = self.engine.a
        tools = req.get("tools") if req.get("tool_choice") != "none" else None
        max_new = req.get("max_completion_tokens") or req.get("max_tokens") or a.max_new
        max_new = min(int(max_new), a.max_new)
        temperature = req.get("temperature", a.temperature)
        top_p = req.get("top_p", a.top_p)
        stream = bool(req.get("stream"))
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        log(f"request: {len(req.get('messages', []))} messages, {len(tools or [])} tools, stream={stream}")

        def chunk(delta, finish=None, usage=None):
            obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                obj["usage"] = usage
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        held = {"text": "", "tool": False}

        def on_text(piece):
            """Stream plain text right away; hold back anything that may be the start of a tool call."""
            if not stream or held["tool"]:
                held["text"] += piece
                return True
            buf = held["text"] + piece
            i = buf.find(TOOL_OPEN)
            if i >= 0:
                emit, held["text"], held["tool"] = buf[:i], buf[i:], True
            else:  # keep a tail that could still grow into "<tool_call>"
                keep = next((k for k in range(min(len(TOOL_OPEN) - 1, len(buf)), 0, -1)
                             if TOOL_OPEN.startswith(buf[-k:])), 0)
                emit, held["text"] = buf[: len(buf) - keep], buf[len(buf) - keep:]
            emit = emit.replace("<|im_end|>", "")
            if emit:
                try:
                    chunk({"content": emit})
                except (BrokenPipeError, ConnectionResetError):
                    return False
            return True

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
        try:
            with self.engine.lock:
                if stream:
                    chunk({"role": "assistant", "content": ""})
                full, finish, usage = self.engine.generate(req["messages"], tools, max_new, temperature,
                                                           a.top_k, top_p, on_text)
        except (BrokenPipeError, ConnectionResetError):
            log("client went away")
            return
        except Exception as e:
            traceback.print_exc()
            if stream:  # end the stream properly so the client shows the error instead of retrying
                try:
                    chunk({"content": f"\n[server error: {e}]"})
                    chunk({}, "stop")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            return self._json(500, {"error": {"message": str(e)}})

        content, calls = parse_tool_calls(full.replace("<|im_end|>", ""), tools)
        if calls:
            finish = "tool_calls"
            log("tool calls: " + ", ".join(c["function"]["name"] for c in calls))
        elif finish == "cancelled":
            return
        if not stream:
            msg = {"role": "assistant", "content": content or (None if calls else "")}
            if calls:
                msg["tool_calls"] = calls
            return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                    "usage": usage})
        try:
            if calls:
                for n, c in enumerate(calls):
                    chunk({"tool_calls": [dict(index=n, **c)]})
            elif held["text"]:  # a held-back tail that turned out not to be a tool call
                chunk({"content": held["text"].replace("<|im_end|>", "")})
            chunk({}, finish, usage)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "torch"], default="mlx")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cache-gb", type=float, default=6.0, help="GPU memory for the routed-expert cache")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=4096, help="cap on tokens generated per request")
    ap.add_argument("--prefill-chunk", type=int, default=None,
                    help="tokens per prefill pass (default 8192 for mlx, 4096 for torch): bigger reads each "
                         "expert fewer times but uses more memory")
    ap.add_argument("--slots", type=int, default=6, help="saved conversations for prompt caching")
    ap.add_argument("--prefix-cache-gb", type=float, default=3.0,
                    help="memory for saved conversations and their checkpoints (~61 MB per checkpoint)")
    ap.add_argument("--max-checkpoints", type=int, default=24, help="checkpoints kept per saved conversation")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--think", action="store_true", help="let the model reason before answering (slower)")
    ap.add_argument("--experts", type=int, default=None,
                    help="routed experts per token (mlx only; trained with 8). 6 is ~20%% faster at a small quality cost")
    a = ap.parse_args()
    a.prefill_chunk = a.prefill_chunk or (8192 if a.backend == "mlx" else 4096)
    if a.experts:
        os.environ["QWEN_TOPK"] = str(a.experts)
    Handler.engine = Engine(a)
    log(f"serving {MODEL_ID} on http://{a.host}:{a.port}/v1")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
