import json, collections
from huggingface_hub import get_safetensors_metadata
m=get_safetensors_metadata("Qwen/Qwen4-35B-A3B")
out={}
for fname, fm in m.files_metadata.items():
    out[fname]={k:{"dtype":t.dtype,"shape":t.shape,"data_offsets":list(t.data_offsets)} for k,t in fm.tensors.items()}
json.dump(out,open("model-meta/headers.json","w"))
def bucket(k):
    if "visual" in k: return "vision"
    if "mtp" in k: return "mtp"
    if "ngram" in k: return "ngram"
    if ".experts." in k or k.endswith(".experts.gate_up_proj") or k.endswith(".experts.down_proj"): return "routed experts"
    if "shared_expert" in k: return "shared expert"
    if "embed_tokens" in k: return "token embedding"
    if "lm_head" in k: return "lm_head"
    if "attn" in k: return "attention"
    return "other (norms/router/etc)"
cat=collections.Counter()
for f,ts in out.items():
    for k,v in ts.items(): a,b=v["data_offsets"]; cat[bucket(k)]+=b-a
for k,v in cat.most_common(): print(f"{k:28s} {v/1e9:7.2f} GB")
print(f"{'TOTAL':28s} {sum(cat.values())/1e9:7.2f} GB")
