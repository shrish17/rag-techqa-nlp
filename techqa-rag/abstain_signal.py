import json, statistics as st
from retrieve import search

sample = json.load(open("data/dev_sample.json"))
rows = []
for i, q in enumerate(sample, 1):
    hits = search(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"],
                  doc_ids=q["DOC_IDS"], k=5, boost=0.0)
    sims = [h["sim"] for h in hits]
    rows.append({
        "qid": q["QUESTION_ID"],
        "answerable": q["ANSWERABLE"] == "Y",
        "top1": sims[0],
        "mean5": sum(sims)/len(sims),
        "gap": sims[0] - sims[-1],
    })
    if i % 25 == 0: print(f"  {i}/{len(sample)}", flush=True)

json.dump(rows, open("data/abstain_signal.json", "w"))

for feat in ("top1", "mean5", "gap"):
    a = [r[feat] for r in rows if r["answerable"]]
    u = [r[feat] for r in rows if not r["answerable"]]
    print(f"\n{feat}:")
    print(f"  answerable   mean {st.mean(a):.4f}  median {st.median(a):.4f}")
    print(f"  unanswerable mean {st.mean(u):.4f}  median {st.median(u):.4f}")
    print(f"  separation   {st.mean(a)-st.mean(u):+.4f}")
