import json
from retrieve import search
from judge import judge

rows = json.load(open("data/judge_results.json"))
sample = {q["QUESTION_ID"]: q for q in json.load(open("data/dev_sample.json"))}
todo = [r for r in rows if r["conf"] == 50]
print(f"re-judging {len(todo)} questions\n", flush=True)

parsed = failed = 0
for r in todo:
    q = sample[r["qid"]]
    qt = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
    hits = search(qt, doc_ids=q["DOC_IDS"], k=5, boost=0.0)
    _, conf, raw = judge(qt, hits)
    ok = "SUFFICIENCY" in raw.upper()
    parsed += ok; failed += not ok
    print(f"{r['qid']}  old 50 → {conf:3d}  {'parsed' if ok else 'FAILED'}  | {raw[:70]!r}",
          flush=True)
    r["conf"] = conf

json.dump(rows, open("data/judge_results.json", "w"))
print(f"\nparsed {parsed}, failed {failed}")
