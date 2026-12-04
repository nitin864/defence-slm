import os, sys, json, time, argparse
os.environ["PYTHONUNBUFFERED"] = "1"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None, help="default: 4bit dir on CUDA, merged fp16 dir on CPU")
ap.add_argument("--n", type=int, default=5); ap.add_argument("--max_new", type=int, default=64)
a = ap.parse_args()
cuda = torch.cuda.is_available()
path = a.model or ("models/defence-slm-4bit" if cuda else "models/defence-slm-merged-fp16")
dev = "cuda" if cuda else "cpu"; log("device:", dev, "model:", path)
t0 = time.time(); tok = AutoTokenizer.from_pretrained(path)
kw = {} if cuda and "4bit" in path else dtype_kw(torch.float32 if not cuda else torch.float16)
model = AutoModelForCausalLM.from_pretrained(path, device_map={"": 0} if cuda else None, **kw).eval()
load_s = time.time() - t0
rows = [r for r in load_jsonl("data/test_set/test_100.jsonl") if task_of(r) in (1, 3)][:a.n]
tps = []
for r in rows:
    txt = tok.apply_chat_template(prompt_messages(r), add_generation_prompt=True, tokenize=False)
    enc = tok(txt, return_tensors="pt", add_special_tokens=False).to(model.device)
    t = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
    n = out.shape[1] - enc.input_ids.shape[1]; tps.append(n / (time.time() - t)); log(f"{n} tokens, {tps[-1]:.2f} tok/s")
res = {"device": dev, "model": path, "load_seconds": round(load_s, 1), "avg_tokens_per_sec": round(sum(tps) / len(tps), 2)}
try:
    import psutil; res["rss_gb"] = round(psutil.Process().memory_info().rss / 1e9, 2)
except ImportError: pass
if cuda: res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
os.makedirs("outputs", exist_ok=True)
json.dump(res, open(f"outputs/benchmark_{dev}.json", "w"), indent=1); print(res)
