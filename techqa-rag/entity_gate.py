import json
from sklearn.metrics import roc_auc_score
from retrieve import search
from entity_stats import extract

HIGH = {"ERROR_CODE", "APAR", "CVE", "RETCODE"}
CAP = 20   # gated questions get their score capped here

rows = {r["qid"]: r for r in json.load(open("data/judge_results.json"))}
sample = json.load(open("data/dev_sample.json"))

out = []
for q in sample:
    r = rows[q["QUESTION_ID"]]
    qt = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
    qe = {v for k, vs in extract(qt).items() if k in HIGH for v in vs}
    hits = search(qt, doc_ids=q["DOC_IDS"], k=5, boost=0.0)
    ctx = " ".join(h["text"] for h in hits)
    missing = bool(qe) and not any(e in ctx for e in qe)
    out.append({**r, "q_entities": sorted(qe), "gated": missing,
                "conf_gated": min(r["conf"], CAP) if missing else r["conf"]})

json.dump(out, open("data/judge_results_gated.json", "w"))

g = [r for r in out if r["gated"]]
print(f"questions with a high-precision entity: {sum(1 for r in out if r['q_entities'])}")
print(f"gate fired (entity absent from retrieved context): {len(g)}")
print(f"  of those, truly unanswerable: {sum(not r['answerable'] for r in g)}")

y = [int(r["answerable"]) for r in out]
for name, key in [("LLM only", "conf"), ("LLM + entity gate", "conf_gated")]:
    s = [r[key] for r in out]
    best = max(range(0, 101, 5),
               key=lambda t: sum((v >= t) == bool(l) for v, l in zip(s, y)))
    acc = sum((v >= best) == bool(l) for v, l in zip(s, y)) / len(y)
    acc50 = sum((v >= 50) == bool(l) for v, l in zip(s, y)) / len(y)
    print(f"\n{name}\n  AUC {roc_auc_score(y, s):.3f}   acc@τ=50 {acc50:.3f}   "
          f"best acc {acc:.3f} at τ={best}")

cics = [r for r in out if "DFHTS0001" in r["q_entities"]]
if cics:
    c = cics[0]
    print(f"\nCICS question: conf {c['conf']} → {c['conf_gated']}  (gated={c['gated']})")
