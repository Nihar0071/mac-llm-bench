"""Prompt (prefix) cache for the hybrid Qwen4 model, in the style of vLLM/SGLang prefix caching for hybrid models.

Attention KV can be cut back to any length, but the linear-attention layers keep a running state that cannot be
rewound. So besides the full state at the end of each saved conversation, we keep checkpoints (the
non-attention state, ~61 MB each) at message starts inside it. A new prompt resumes from the furthest point it
shares with any saved conversation: the end of one, or a checkpoint inside one (the KV then comes from that
conversation, sliced). Typical wins for a coding agent: an edited or pruned earlier message, a retried reply,
a request that branches off an older point of the conversation.

The backend supplies: new_cache(), copy(cache), checkpoint(cache), restore(cache, ck), arrays(obj), and
can_resume (False for the PyTorch backend: it only reuses saved states whose tokens are an exact prefix).
"""
import numpy as np


def common_prefix(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0
    diff = np.asarray(a[:n]) != np.asarray(b[:n])
    i = int(np.argmax(diff))
    return i if diff[i] else n


class Entry:
    def __init__(self, toks, cache, cks):
        self.toks, self.cache, self.cks = np.asarray(toks, dtype=np.int64), cache, cks  # cks: {position: ck}


class PrefixCache:
    def __init__(self, backend, max_entries=6, budget_gb=3.0, max_ckpts=24):
        self.b, self.max_entries, self.budget, self.max_ckpts = backend, max_entries, budget_gb * 2**30, max_ckpts
        self.entries = []  # least recently used first

    def lookup(self, ids):
        """Returns (P, cache at position P, checkpoints at positions <= P that the new conversation inherits)."""
        best = (0, None, None)
        for e in self.entries:
            n = common_prefix(e.toks, ids)
            if n == len(e.toks) and n < len(ids) and n > best[0]:
                best = (n, e, "end")
            for P in e.cks:
                if P <= n and P < len(ids) and P > best[0]:
                    best = (P, e, "ck")
        P, e, kind = best
        if e is None:
            return 0, self.b.new_cache(), {}
        inherited = {Q: ck for Q, ck in e.cks.items() if Q <= P}
        self.entries.remove(e)
        if kind == "ck":
            cache = self.b.restore(e.cache, e.cks[P])
        elif self.b.can_resume:
            cache = self.b.copy(e.cache)  # shallow: the saved arrays are never modified
            inherited[P] = self.b.checkpoint(e.cache)
        else:
            return P, e.cache, {}  # PyTorch: the cache is extended in place, so it leaves the store
        self.entries.append(e)
        return P, cache, inherited

    def save(self, toks, cache, cks):
        """Save the state after toks, with checkpoints inside it. Saved conversations that are a prefix of toks
        are folded in: their checkpoints (and end state, as a checkpoint) move to the new entry."""
        cks, keep = dict(cks), []
        for e in self.entries:
            if len(e.toks) <= len(toks) and common_prefix(e.toks, toks) == len(e.toks):
                for Q, ck in e.cks.items():
                    cks.setdefault(Q, ck)
                if self.b.can_resume and len(e.toks) < len(toks):
                    cks.setdefault(len(e.toks), self.b.checkpoint(e.cache))
            else:
                keep.append(e)
        new = Entry(toks, cache, cks)
        self.entries = keep + [new]
        while len(new.cks) > self.max_ckpts:
            self._thin(new)
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
        while self.nbytes() > self.budget:
            if len(self.entries) > 1:
                self.entries.pop(0)
            elif not self._thin(new):
                break

    def _thin(self, e):
        """Drop the checkpoint whose removal leaves the smallest gap. Returns False if there was none."""
        ps = sorted(e.cks)
        if not ps:
            return False
        edges = [0] + ps + [len(e.toks)]
        i = min(range(len(ps)), key=lambda j: edges[j + 2] - edges[j])
        del e.cks[ps[i]]
        return True

    def nbytes(self):
        seen, total = set(), 0
        for e in self.entries:
            for obj in [e.cache, *e.cks.values()]:
                for a in self.b.arrays(obj):
                    if id(a) not in seen:
                        seen.add(id(a))
                        total += a.nbytes
        return total

    def describe(self):
        n = sum(len(e.cks) for e in self.entries)
        return f"{len(self.entries)} saved conversations, {n} checkpoints, {self.nbytes() / 2**30:.2f} GB"
