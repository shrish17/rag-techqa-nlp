import json, random
random.seed(42)

N_ANS, N_UNANS = 75, 75

dev = json.load(open("data/dev_Q_A.json"))
ans   = [q for q in dev if q["ANSWERABLE"] == "Y"]
unans = [q for q in dev if q["ANSWERABLE"] == "N"]
sample = random.sample(ans, N_ANS) + random.sample(unans, N_UNANS)
random.shuffle(sample)
print(f"sampled {len(sample)} questions ({N_ANS} answerable / {N_UNANS} not)", flush=True)

need = set()
for q in sample:
    need.update(q["DOC_IDS"])
print(f"unique candidate docs: {len(need)}", flush=True)

print("loading technotes...", flush=True)
tn = json.load(open("data/training_dev_technotes.json"))
subset = {d: tn[d] for d in need if d in tn}

gold = {q["DOCUMENT"] for q in sample if q["ANSWERABLE"] == "Y"}
print(f"gold docs: {len(gold)}, present: {len(gold & set(subset))}", flush=True)

json.dump(sample, open("data/dev_sample.json", "w"))
json.dump(subset, open("data/dev_corpus.json", "w"))

lens = sorted(len(d["text"]) for d in subset.values())
n = len(lens)
total = sum(lens)
print(f"\nchars: median={lens[n//2]} p90={lens[int(n*0.9)]} max={lens[-1]}")
print(f"total: {total:,} chars (~{total//4:,} tokens)")
print(f"est. chunks at 500 tok / 100 overlap: ~{int(total/4/400):,}")
