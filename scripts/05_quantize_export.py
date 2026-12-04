import os, gc, shutil
os.environ["PYTHONUNBUFFERED"] = "1"
import torch
assert torch.cuda.is_available(), "Needs a CUDA GPU (Colab T4)."
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from huggingface_hub import hf_hub_download
from common import *

OUT = "outputs"; ADAPTER = f"{OUT}/adapter"
MERGED = "models/defence-slm-merged-fp16"   # CPU-safe fallback
Q4 = "models/defence-slm-4bit"              # bitsandbytes NF4 (CUDA)
os.makedirs("models", exist_ok=True)

tok = AutoTokenizer.from_pretrained(ADAPTER)

log("Merging LoRA into fp16 base (on GPU)...")
base = AutoModelForCausalLM.from_pretrained(BASE_1B, device_map={"": 0}, **dtype_kw(torch.float16))
merged = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
merged.save_pretrained(MERGED, safe_serialization=True); tok.save_pretrained(MERGED)
del merged, base; gc.collect(); torch.cuda.empty_cache()

log("Re-loading merged weights in 4-bit and saving...")
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
q = AutoModelForCausalLM.from_pretrained(MERGED, quantization_config=bnb, device_map={"": 0})
q.save_pretrained(Q4, safe_serialization=True); tok.save_pretrained(Q4)

# make sure every tokenizer file exists (v5 may not write vocab/merges)
for d in (MERGED, Q4):
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        if not os.path.exists(f"{d}/{f}"):
            try: shutil.copy(hf_hub_download(BASE_1B, f), f"{d}/{f}"); log("copied", f, "->", d)
            except Exception as e: log("WARN missing", f, "in", d, "-", e)

log("Smoke test: reload 4-bit dir and generate")
del q; gc.collect(); torch.cuda.empty_cache()
tok2 = AutoTokenizer.from_pretrained(Q4)
m = AutoModelForCausalLM.from_pretrained(Q4, device_map={"": 0})
msgs = prompt_messages({"instruction": "Expand the acronym QR in: 'The QR for the new rifle were approved.'"})
ids = tok2.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
enc = tok2(ids, return_tensors="pt", add_special_tokens=False).to(m.device)
out = m.generate(**enc, max_new_tokens=60, do_sample=False, temperature=None, top_p=None, top_k=None)
print(tok2.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True))
du = lambda p: sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / 1e9
log(f"sizes: 4bit={du(Q4):.2f} GB, merged-fp16={du(MERGED):.2f} GB. DONE")
