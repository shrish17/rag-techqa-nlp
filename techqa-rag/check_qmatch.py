import json, random
from entity_stats import extract

sample = json.load(open("data/dev_sample.json"))
chunks = json.load(open("data/chunks.json"))

by_doc = {}
for c in chunks:
    by_doc.setdefault(c["doc_id"], []).append(c)

def ents(t):
    return {v for vs in extract(t).values() for v in vs}

nq = hit = 0
misses = []
for q in sample:
    if q["ANSWERABLE"] != "Y":
        continue
    qe = ents(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"])
    if not qe:
        continue
    nq += 1
    gold = q["DOCUMENT"]
    ge = set()
    for c in by_doc.get(gold, []):
        ge |= ents(c["text"])
    common = qe & ge
    if common:
        hit += 1
    else:
        misses.append((q["QUESTION_ID"], sorted(qe)[:5]))

print(f"answerable questions with >=1 entity: {nq}")
print(f"  of those, sharing >=1 entity with gold doc: {hit} ({hit/nq*100:.0f}%)")

print("\n=== 3 examples ===")
random.seed(3)
for q in random.sample([x for x in sample if x["ANSWERABLE"]=="Y"], 3):
    qe = ents(q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"])
    ge = set()
    for c in by_doc.get(q["DOCUMENT"], []):
        ge |= ents(c["text"])
    print(f"\nQ: {q['QUESTION_TITLE'][:80]}")
    print(f"  q entities: {sorted(qe)[:8]}")
    print(f"  overlap   : {sorted(qe & ge)[:8]}")

print(f"\nno-overlap examples: {misses[:3]}")
