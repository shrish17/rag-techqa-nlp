import json
from retrieve import search

sample = json.load(open("data/dev_sample.json"))
ans = [q for q in sample if q["ANSWERABLE"] == "Y"]

def run(boost):
    rr, rec = [], {1: 0, 3: 0, 5: 0, 10: 0}
    for q in ans:
        hits = search(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"],
                      doc_ids=q["DOC_IDS"], k=10, boost=boost)
        docs, seen = [], set()
        for h in hits:                       # dedupe chunks -> doc ranking
            if h["doc_id"] not in seen:
                seen.add(h["doc_id"]); docs.append(h["doc_id"])
        gold = q["DOCUMENT"]
        r = docs.index(gold) + 1 if gold in docs else 0
        rr.append(1 / r if r else 0.0)
        for k in rec:
            if r and r <= k: rec[k] += 1
    n = len(ans)
    print(f"  MRR@10 {sum(rr)/n:.3f} | " +
          " ".join(f"R@{k} {rec[k]/n:.3f}" for k in sorted(rec)))

print(f"answerable questions: {len(ans)}\n")
print("dense only (boost=0)");      run(0.0)
print("entity boost (0.05)");       run(0.05)
print("entity boost (0.15)");       run(0.15)
