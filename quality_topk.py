"""How much quality does running fewer routed experts per token cost? (MLX version)

For k in 8 (as trained), 6, 4:
  - perplexity on an English passage and on a piece of Python code
  - on a coding answer the k=8 model wrote: agreement of the top token and KL divergence vs k=8,
    with every version reading the same answer (teacher forcing)
  - a short greedy answer written by each k, to read
"""
import numpy as np, mlx.core as mx
import mlx_qwen4 as M
from transformers import AutoTokenizer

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


if __name__ == "__main__":
    import sys
    for subject, avg in sorted(load_scores(sys.argv[1]).items()):
        print(f"{subject:20s} {avg:6.2f}")
'''
QUESTION = ("Write a Python function that returns the n-th Fibonacci number using iteration, "
            "and explain its time complexity in one sentence.")

m = M.Qwen4MLX(6.0, 8)
tok = AutoTokenizer.from_pretrained(f"{m.snap}/tokenizer-compat")


def logits_all(ids):
    return m.forward(ids, m.new_cache(), last_only=False)


def ppl(ids):
    lg = logits_all(ids)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return float(np.exp(-mx.take_along_axis(lp[:-1], mx.array(ids[1:])[:, None], axis=-1).mean().item()))


def greedy(ids, n):
    cache = m.new_cache()
    nxt = int(mx.argmax(m.forward(ids, cache)[-1]).item())
    out = []
    for _ in range(n):
        if nxt in (248046, 248044):
            break
        out.append(nxt)
        nxt = int(mx.argmax(m.forward([nxt], cache)[-1]).item())
    return out


chat = tok(tok.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
prose, code = tok(PROSE).input_ids, tok(CODE).input_ids

m.topk = 8
ref_answer = greedy(chat, 160)
seq = chat + ref_answer
ref = logits_all(seq)[len(chat) - 1 : -1]  # predictions for each answer token
ref_lp = ref - mx.logsumexp(ref, axis=-1, keepdims=True)

for k in (8, 6, 4):
    m.topk = k
    lg = logits_all(seq)[len(chat) - 1 : -1]
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    kl = mx.sum(mx.exp(ref_lp) * (ref_lp - lp), axis=-1)
    agree = float(mx.mean(mx.argmax(lg, axis=-1) == mx.argmax(ref, axis=-1)).item())
    ans_ppl = float(np.exp(-mx.take_along_axis(lp, mx.array(ref_answer)[:, None], axis=-1).mean().item()))
    print(f"\n=== {k} experts per token ===")
    print(f"perplexity: prose {ppl(prose):.2f}, code {ppl(code):.2f}, k=8's answer {ans_ppl:.2f}")
    print(f"vs 8 experts on the same answer: same top token {agree:.1%}, KL mean {float(kl.mean().item()):.3f}, "
          f"max {float(kl.max().item()):.2f}")
    text = tok.decode(ref_answer if k == 8 else greedy(chat, 160))
    print("answer:\n" + text.strip()[:700])
