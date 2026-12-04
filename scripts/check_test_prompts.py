"""Print the prompt each test item will get + the acronym we extracted. Review the acronym column!"""
from common import *
for r in load_jsonl("data/test_set/test_100.jsonl"):
    t = task_of(r)
    if t == 1:
        print(f"{r['id']:8} acr={str(extract_acronym(r)):8} ref={r['reference_output'].split(' — ')[0]}")
rows = load_jsonl("data/test_set/test_100.jsonl")
for t in (2, 3):
    r = next(x for x in rows if task_of(x) == t)
    print(f"\n--- example task {t} prompt ---")
    for m in prompt_messages(r): print(m["role"].upper(), ":", m["content"][:300])
