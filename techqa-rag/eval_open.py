import json
from retrieve import search, HIGH
from entity_stats import extract

sample = json.load(open("data/dev_sample.json"))
ans = [q for q in sample if q["ANSWERABLE"] == "Y"]
sub = [q for q in ans if any(k in HIGH for k in
       extract(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]))]

def run(qs, boost, filtered):
    rr, rec = [], {1: 0, 5: 0, 10: 0}
    for q in qs:
        qt = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
        hits = search(qt, doc_ids=q["DOC_IDS"] if filtered else None,
                      k=20, boost=boost, pool=100)
        docs = list(dict.fromkeys(h["doc_id"] for h in hits))[:10]
        r = docs.index(q["DOCUMENT"]) + 1 if q["DOCUMENT"] in docs else 0
        rr.append(1 / r if r else 0)
        for k in rec:
            rec[k] += bool(r and r <= k)
    n = len(qs)
    return f"MRR {sum(rr)/n:.3f} | " + " ".join(f"R@{k} {rec[k]/n:.3f}" for k in rec)

for setting, filt in (("50-candidate", True), ("open corpus", False)):
    print(f"\n=== {setting} ===")
    for label, qs in (("all answerable", ans), ("entity subset", sub)):
        print(f" {label} (n={len(qs)})")
        for b in (0.0, 0.02, 0.05):
            print(f"   boost={b:<5} {run(qs, b, filt)}")
