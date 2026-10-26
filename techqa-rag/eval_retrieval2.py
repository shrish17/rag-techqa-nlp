import json
from retrieve import search, q_entities, HIGH
from entity_stats import extract

sample = json.load(open("data/dev_sample.json"))
ans = [q for q in sample if q["ANSWERABLE"] == "Y"]

def has_high(q):
    e = extract(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"])
    return any(k in HIGH for k in e)

sub = [q for q in ans if has_high(q)]

def run(qs, boost, label):
    rr, rec = [], {1:0, 5:0, 10:0}
    for q in qs:
        hits = search(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"],
                      doc_ids=q["DOC_IDS"], k=10, boost=boost)
        docs, seen = [], set()
        for h in hits:
            if h["doc_id"] not in seen:
                seen.add(h["doc_id"]); docs.append(h["doc_id"])
        r = docs.index(q["DOCUMENT"]) + 1 if q["DOCUMENT"] in docs else 0
        rr.append(1/r if r else 0.0)
        for k in rec:
            if r and r <= k: rec[k] += 1
    n = len(qs)
    print(f"  {label:18} MRR {sum(rr)/n:.3f} | " +
          " ".join(f"R@{k} {rec[k]/n:.3f}" for k in sorted(rec)))

print(f"=== entity-bearing subset only (n={len(sub)}) ===")
for b in (0.0, 0.01, 0.02, 0.05):
    run(sub, b, f"boost={b}")

print(f"\n=== all answerable (n={len(ans)}) ===")
for b in (0.0, 0.01, 0.02):
    run(ans, b, f"boost={b}")
