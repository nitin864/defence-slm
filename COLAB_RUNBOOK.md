# Colab T4 runbook (one command per cell, never one giant %%bash)

**Cell 0 – confirm GPU (stop here if it says "No devices")**
```
!nvidia-smi -L
```
If no GPU: Runtime > Change runtime type > T4 GPU > Save, then re-upload the zip (the reset wipes files).

**Cell 1 – unpack + deps**
```
!unzip -oq defence_slm_gpu.zip -d /content/defence && cp /content/scripts/* /content/defence/scripts/ 2>/dev/null; echo ok
%cd /content/defence
!pip -q install -U peft bitsandbytes accelerate datasets rouge-score bert-score psutil
```
(Upload this bundle's `scripts/*` over the old ones; the `cp` line assumes you uploaded them to /content/scripts.)

**Cell 2 – train (~15-30 min; logs every 10 steps)**
```
!python -u scripts/04_train_qlora.py
```

**Cell 3 – merge + 4-bit export + smoke test (~2-3 min)**
```
!python -u scripts/05_quantize_export.py
```
**Cell 4 – evaluate (run models separately; results saved after each)**
```
!python -u scripts/06_evaluate_baselines.py --models rule,qwen1.5b,ours
!python -u scripts/06_evaluate_baselines.py --models qwen7b      # ~15 GB download + ~10 min
```
**Cell 5 – GPU benchmark, then package**
```
!python -u scripts/07_benchmark_efficiency.py
!zip -qr trained_artifacts.zip models outputs
from google.colab import files; files.download("trained_artifacts.zip")
```
Run scripts from the project root (`/content/defence`) with `python -u scripts/NN_*.py` so paths like `data/processed/train.jsonl` resolve.

## Locally (Arch, CPU)
```
unzip trained_artifacts.zip && python scripts/07_benchmark_efficiency.py   # uses models/defence-slm-merged-fp16 on CPU
```
bitsandbytes 4-bit is CUDA-only, so CPU runs use the merged fp16/fp32 model. Update `demo.py` to: use `models/defence-slm-4bit` if CUDA is available, else `models/defence-slm-merged-fp16`. For a true 4-bit CPU build, convert the merged model to GGUF Q4_K_M with llama.cpp.
