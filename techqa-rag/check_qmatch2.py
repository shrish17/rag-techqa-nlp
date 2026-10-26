import json
from entity_stats import extract

BOOST = {"ERROR_CODE", "APAR", "CVE", "RETCODE"}

sample = json.load(open("data/dev_sample.json"))
chunks = json.load(open("data/chunks.json"))
by_doc = {}
for c in chunks:
    by_doc.setdefault(c["doc_id"], []).append(c)

def ents(t, labels=None):
    e = extract(t)
    return {v for k, vs in e.items() if labels is None or k in labels for v in vs}

for name, labels in [("ALL labels", None), ("high-precision only", BOOST)]:
    nq = hit = 0
    for q in sample:
        if q["ANSWERABLE"] != "Y":
            continue
        qe = ents(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"], labels)
        if not qe:
            continue
        nq += 1
        ge = set()
        for c in by_doc.get(q["DOCUMENT"], []):
            ge |= ents(c["text"], labels)
        if qe & ge:
            hit += 1
    total = sum(1 for q in sample if q["ANSWERABLE"] == "Y")
    print(f"{name:22} questions with entity: {nq}/{total}, "
          f"overlap: {hit} ({hit/nq*100:.0f}% of those, {hit/total*100:.0f}% of all)")
