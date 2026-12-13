"""Quality gate: every speed change must pass this before it ships.

  .venv/bin/python quality_gate.py --make-reference      # once, from the trusted code: writes quality_ref/
  .venv/bin/python quality_gate.py --label overlap       # after a change: compares, writes quality_gate_<label>.json
  QWEN_TOPK=6 .venv/bin/python quality_gate.py --label experts6   # opt-in lossy modes: reports their cost

Checks, against references saved from the 8-expert model:
  1. perplexity of fixed prose and code (whole passage in one pass)
  2. the decode path, one token at a time, on three prompts (OpenCode's real 6.5k-token agent prompt, a story,
     a coding question), fed the reference's own greedy answer (64 tokens): logits on the reference's top-256
     tokens -> max logit difference (0 = bit-identical), KL, same top token, NLL of the reference answer
  3. a tool call: the right function with correctly typed arguments

Verdict:  IDENTICAL  every logit bit-identical
          SAME       within rounding noise: top token >= 95%, mean KL <= 0.05, perplexities within 2%, tool call OK
          CHANGED    anything worse (expected for lossy modes; the numbers say by how much)
"""
import os, json, time, argparse
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
import serve_qwen4 as V
from transformers import AutoTokenizer

REF = "quality_ref"
TOPN, STEPS = 256, 64
PROSE = ("The history of the bicycle spans more than two centuries. Early designs had no pedals, and riders "
         "pushed themselves along with their feet. Pedals were later attached to the front wheel, and by the "
         "end of the nineteenth century the safety bicycle, with two wheels of equal size and a chain driving "
         "the rear wheel, had become the standard design that is still used today.")
CODE = '''import csv
from collections import defaultdict


def load_scores(path):
    """Read a CSV of (student, subject, score) rows and return the average score per subject."""
    totals = defaultdict(float)
    counts = defaultdict(int)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            subject = row["subject"].strip().lower()
            totals[subject] += float(row["score"])
            counts[subject] += 1
    return {subject: totals[subject] / counts[subject] for subject in totals}
'''
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                           "required": ["city"]}}}]

ap = argparse.ArgumentParser()
ap.add_argument("--make-reference", action="store_true")
ap.add_argument("--label", default="check")
a = ap.parse_args()

m = M.Qwen4MLX(6.0, 8)
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")


def chat(msgs, tools=None):
    return tok(tok.apply_chat_template(V.normalize_messages(msgs), tools=tools, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids


def ppl(text):
    ids = tok(text).input_ids
    lg = m.forward(ids, m.new_cache(), last_only=False)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return float(np.exp(-mx.take_along_axis(lp[:-1], mx.array(ids[1:])[:, None], axis=-1).mean().item()))


req = json.load(open("fixtures/opencode_request.json"))
prompts = {"opencode_agent": chat(req["messages"], req["tools"]),
           "story": chat([{"role": "user", "content": "Write a short story about a lighthouse keeper."}]),
           "code": chat([{"role": "user", "content": "Write a Python function that merges overlapping intervals, with a docstring."}])}

out = {"label": a.label, "experts_per_token": m.topk, "perplexity": {"prose": ppl(PROSE), "code": ppl(CODE)}, "decode": {}}
os.makedirs(REF, exist_ok=True)
for name, ids in prompts.items():
    cache = m.new_cache()
    logits = m.forward(ids, cache)[-1]
    path = f"{REF}/{name}.npz"
    if a.make_reference:  # greedy answer of the reference, with its logits on the top tokens at every step
        answer, idx, val = [], [], []
        for _ in range(STEPS):
            top = mx.argpartition(-logits, kth=TOPN - 1)[:TOPN]
            idx.append(np.array(top)); val.append(np.array(logits[top])); answer.append(int(mx.argmax(logits).item()))
            logits = m.forward([answer[-1]], cache)[-1]
        np.savez(path, answer=np.array(answer), idx=np.array(idx), val=np.array(val))
        print(f"reference {name}: {tok.decode(answer)[:80]!r}")
        continue
    ref = np.load(path)
    maxdiff, kls, agree, nll = 0.0, [], 0, []
    for s in range(STEPS):  # teacher-forced: the candidate reads the reference's answer
        idx, rv = ref["idx"][s], ref["val"][s]
        cv = np.array(logits[mx.array(idx)])
        maxdiff = max(maxdiff, float(np.abs(cv - rv).max()))
        # KL between the two distributions restricted to the reference's top-256 tokens (>99% of the mass)
        rl, cl = rv - np.logaddexp.reduce(rv), cv - np.logaddexp.reduce(cv)
        kls.append(float(np.sum(np.exp(rl) * (rl - cl))))
        agree += int(mx.argmax(logits).item()) == int(ref["answer"][s])
        nll.append(float((mx.logsumexp(logits) - logits[int(ref["answer"][s])]).item()))
        logits = m.forward([int(ref["answer"][s])], cache)[-1]
    out["decode"][name] = {"max_logit_diff": round(maxdiff, 5), "kl_mean": round(float(np.mean(kls)), 5),
                           "kl_max": round(float(np.max(kls)), 4), "same_top": round(agree / STEPS, 4),
                           "answer_nll": round(float(np.mean(nll)), 4)}
    print(f"{name}: {out['decode'][name]}")

if a.make_reference:
    json.dump({"perplexity": out["perplexity"]}, open(f"{REF}/perplexity.json", "w"))
    print("perplexity", out["perplexity"])
    raise SystemExit

# tool call
cache, ids = m.new_cache(), chat([{"role": "user", "content": "What is the weather in Paris for the next 3 days? Use the tool."}], WEATHER)
nxt, gen = int(mx.argmax(m.forward(ids, cache)[-1]).item()), []
while nxt not in V.EOS and len(gen) < 80:
    gen.append(nxt)
    nxt = int(mx.argmax(m.forward([nxt], cache)[-1]).item())
_, calls = V.parse_tool_calls(tok.decode(gen), WEATHER)
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
out["tool_call_ok"] = bool(calls) and calls[0]["function"]["name"] == "get_weather" and args.get("city") == "Paris" and args.get("days") == 3

refp = json.load(open(f"{REF}/perplexity.json"))["perplexity"]
d = out["decode"].values()
ppl_ok = all(abs(out["perplexity"][k] / refp[k] - 1) <= 0.02 for k in refp)
if all(x["max_logit_diff"] == 0 for x in d) and all(abs(out["perplexity"][k] - refp[k]) < 1e-9 for k in refp):
    verdict = "IDENTICAL"
elif all(x["same_top"] >= 0.95 and x["kl_mean"] <= 0.05 for x in d) and ppl_ok and out["tool_call_ok"]:
    verdict = "SAME"
else:
    verdict = "CHANGED"
out["reference_perplexity"] = refp
out["verdict"] = verdict
print(f"perplexity prose {out['perplexity']['prose']:.3f} (ref {refp['prose']:.3f}), code {out['perplexity']['code']:.3f} "
      f"(ref {refp['code']:.3f}); tool call {'OK' if out['tool_call_ok'] else 'WRONG'}\nVERDICT: {verdict}")
json.dump(out, open(f"quality_gate_{a.label}.json", "w"), indent=1)
