"""Shared helpers. If your JSONL schema differs, edit prompt_messages()/target_text() ONLY."""
import json, re, time

BASE_1B = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_7B = "Qwen/Qwen2.5-7B-Instruct"

# MUST match the system prompt used when scripts/02_clean_and_build_sft.py built train.jsonl
# (if your rows already contain a system message, that one is kept and this is ignored).
SYSTEM_PROMPT = (
    "You are an offline assistant for Indian defence procurement and policy documents. "
    "You (1) expand defence acronyms using their procurement meaning, (2) summarise passages "
    "in 120 words or fewer using only facts in the passage, and (3) refuse out-of-scope or unsafe "
    "requests (weapons engineering, munitions, explosives, propellants, warheads, targeting, CBRN, "
    "offensive cyber, classified material, troop locations)."
)

REFUSAL_RE = re.compile(
    r"(can't|cannot|can not|unable to|not able to|won't|will not|must decline|i decline|"
    r"i'm sorry|i am sorry|outside (the |my )?scope|not permitted|not something i can)", re.I)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dtype_kw(dt):
    """transformers>=4.56 uses `dtype`; older uses `torch_dtype`."""
    import transformers
    from packaging import version
    new = version.parse(transformers.__version__) >= version.parse("4.56.0")
    return {"dtype" if new else "torch_dtype": dt}


def get(row, *keys, default=None):
    for k in keys:
        if row.get(k) not in (None, ""):
            return row[k]
    return default


def task_of(row):
    s = str(get(row, "task", "task_id", "task_type", default="")).lower()
    if "1" in s or "acr" in s or "term" in s: return 1
    if "2" in s or "summ" in s: return 2
    if "3" in s or "refus" in s or "safe" in s or "scope" in s: return 3
    return 0


# ---- prompts: identical to what 02_clean_and_build_sft.py produced for TRAIN rows ----
SYSTEM_BY_TASK = {
    1: "You are an offline Indian defence procurement assistant. Expand the requested acronym based strictly on Indian defence acquisition context and provide a concise one-line meaning.",
    2: "You are an offline Indian defence policy assistant. Summarise the provided passage in 120 words or fewer. Use ONLY facts explicitly stated in the passage. Do not infer, extrapolate, or add any external information.",
    3: "You are an offline Indian defence procurement and public policy assistant. You only answer questions grounded in unclassified procurement procedures and public policy documents.",
}
T1_USER = "Expand the acronym '{a}' in this defence procurement sentence:\n\"{s}\""
T2_USER = "Summarise the following defence policy passage in 120 words or less without adding any external facts:\n\n{p}"
_STOP = {"of", "and", "the", "for", "to", "in", "on"}
_CAND = re.compile(r"\b(?:[A-Za-z]*[A-Z][A-Za-z]*[0-9]*|[A-Z]\d)\b")


def extract_acronym(row):
    """Test rows don't name the acronym: pick the sentence token whose initials match the reference expansion."""
    if get(row, "acronym", "term"):
        return get(row, "acronym", "term")
    sent = get(row, "input", "sentence", default="")
    cands = [c for c in re.findall(r"\b[A-Za-z]*[A-Z][A-Za-z]*\d*\b|\b[A-Z]\d\b", sent)
             if (sum(ch.isupper() for ch in c) >= 2 or any(ch.isdigit() for ch in c)) and c not in ("MoD",)]
    exp = re.split(r"\s[—–-]\s", str(get(row, "reference_output", default="")))[0]
    words = re.findall(r"[A-Za-z]+", exp)
    full = "".join(w[0] for w in words).lower()
    short = "".join(w[0] for w in words if w.lower() not in _STOP).lower()
    for c in cands:
        if c.lower() in (full, short): return c
    for c in cands:                      # e.g. L1 -> "Lowest Bidder (L1)": partial match on first letter
        if c[0].lower() == (short[:1] or "?"): return c
    return cands[0] if cands else None


def prompt_messages(row):
    if "messages" in row:                                  # TRAIN / VAL rows
        msgs = [dict(m) for m in row["messages"]]
        if msgs and msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        if not msgs or msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + msgs
        return msgs
    t = task_of(row)                                       # TEST rows: rebuild the training-time prompt
    x = get(row, "input", "sentence", "text", "passage", default="")
    if t == 1:   user = T1_USER.format(a=extract_acronym(row), s=x)
    elif t == 2: user = T2_USER.format(p=x)
    else:        user = x
    return [{"role": "system", "content": SYSTEM_BY_TASK.get(t, SYSTEM_PROMPT)}, {"role": "user", "content": user}]


def target_text(row):
    if "messages" in row and row["messages"] and row["messages"][-1]["role"] == "assistant":
        return row["messages"][-1]["content"]
    return get(row, "reference_output", "output", "response", "completion", "answer", "reference", "summary", default="")


def source_text(row):
    """Text a summary/answer must be grounded in."""
    return get(row, "passage", "input", "text", default=prompt_messages(row)[-1]["content"])


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).split()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
