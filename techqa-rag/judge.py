import json, re, time, sys
import ollama
from retrieve import search

PROMPT = """You are assessing whether the provided context contains enough information to answer a technical support question.

QUESTION:
{q}

CONTEXT:
{ctx}

Estimate the probability that the context contains the specific information needed to answer this question.
0 means the context is definitely missing the needed information.
100 means the context definitely contains it.

Reply with a single line, nothing else:
SUFFICIENCY: <0-100>"""

def judge(question, hits, k=3, model="llama3.2:3b"):
    ctx = "\n\n---\n\n".join(
        f"[{h['title'][:80]}]\n{h['text'][:1200]}" for h in hits[:k])
    r = ollama.chat(model=model, options={"temperature": 0},
                    messages=[{"role": "user",
                               "content": PROMPT.format(q=question[:1500], ctx=ctx)}])
    out = r["message"]["content"]
    conf = None
    for pat in (r"SUFFICIENCY\s*:?\s*(\d{1,3})",   # SUFFICIENCY: 80
                r"\bas\s+(\d{1,3})\s*%?",          # "...rate it as 80"
                r"^\s*(\d{1,3})\s*%?\s*$",          # bare "60"
                r"\b(\d{1,3})\s*%"):                # "80%"
        m = re.search(pat, out, re.I | re.M)
        if m:
            conf = min(int(m.group(1)), 100)
            break
    if conf is None:
        conf = 0                                    # unreadable -> abstain
    return conf >= 50, conf, out.strip()[:200]

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    sample = json.load(open("data/dev_sample.json"))[:n]
    sig = {r["qid"]: r for r in json.load(open("data/abstain_signal.json"))}

    rows, t0 = [], time.time()
    for i, q in enumerate(sample, 1):
        qtext = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
        hits = search(qtext, doc_ids=q["DOC_IDS"], k=5, boost=0.0)
        suf, conf, raw = judge(qtext, hits)
        s = sig[q["QUESTION_ID"]]
        rows.append({"qid": q["QUESTION_ID"],
                     "answerable": q["ANSWERABLE"] == "Y",
                     "sufficient": suf, "conf": conf,
                     "top1": s["top1"], "gap": s["gap"],
                     "gold_retrieved": q["DOCUMENT"] in {h["doc_id"] for h in hits}})
        json.dump(rows, open("data/judge_results.json", "w"))
        json.dump(rows, open("data/judge_results.json", "w"))
        if i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(sample)}  {el/i:.1f}s/q  eta {(len(sample)-i)*el/i/60:.0f}m",
                  flush=True)

    json.dump(rows, open("data/judge_results.json", "w"))

    tp = sum(1 for r in rows if r["answerable"] and r["sufficient"])
    fn = sum(1 for r in rows if r["answerable"] and not r["sufficient"])
    fp = sum(1 for r in rows if not r["answerable"] and r["sufficient"])
    tn = sum(1 for r in rows if not r["answerable"] and not r["sufficient"])
    print(f"\n            judged-sufficient  judged-insufficient")
    print(f"answerable      {tp:3d}                {fn:3d}")
    print(f"unanswerable    {fp:3d}                {tn:3d}")
    print(f"\naccuracy {(tp+tn)/len(rows):.3f}")
