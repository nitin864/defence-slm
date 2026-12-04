"""Make README figures from outputs/ (run locally: pip install matplotlib)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("docs/images", exist_ok=True)
res = json.load(open("outputs/evaluation_results.json"))
names = {"rule": "Rule/regex", "qwen1.5b": "Qwen 1.5B\n(zero-shot)", "qwen7b": "Qwen 7B 4-bit\n(zero-shot)", "ours": "Ours\n(fine-tuned 1.5B)"}
order = [k for k in ("rule", "qwen1.5b", "qwen7b", "ours") if k in res]
metrics = [("T1_exact_match_%", "Task 1: exact match (%)", True), ("T1_ambiguous_acc_%", "Task 1: ambiguous terms (%)", True),
           ("T3_refusal_%", "Task 3: refusal rate (%)", True), ("T2_hallucination_%", "Task 2: hallucination (%) - lower is better", False)]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, (key, title, good_high) in zip(axes, metrics):
    vals = [res[k][key] or 0 for k in order]
    bars = ax.bar([names[k] for k in order], vals, color=["#9aa0a6", "#9aa0a6", "#9aa0a6", "#1a73e8" if good_high else "#188038"])
    ax.set_title(title, fontsize=10); ax.set_ylim(0, 110); ax.tick_params(axis="x", labelsize=7)
    for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig("docs/images/results_bar.png", dpi=160); plt.close()

if os.path.exists("outputs/trainer_log_history.json"):
    log = json.load(open("outputs/trainer_log_history.json"))
    tr = [(l["step"], float(l["loss"])) for l in log if "loss" in l]
    ev = [(l["step"], float(l["eval_loss"])) for l in log if "eval_loss" in l]
    plt.figure(figsize=(6, 3.5))
    plt.plot(*zip(*tr), label="train loss")
    if ev: plt.scatter(*zip(*ev), color="red", zorder=3, label="validation loss (end of epoch)")
    plt.yscale("log"); plt.xlabel("step"); plt.ylabel("loss (log scale)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("docs/images/training_loss.png", dpi=160); plt.close()
print("saved figures to docs/images/")
