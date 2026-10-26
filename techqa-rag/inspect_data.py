import json
from collections import Counter

for split in ["training_Q_A", "dev_Q_A"]:
    qa = json.load(open(f"data/{split}.json"))
    print(f"\n=== {split}: {len(qa)} instances ===")
    ans = Counter(q["ANSWERABLE"] for q in qa)
    print("ANSWERABLE:", dict(ans))
    ndocs = [len(q["DOC_IDS"]) for q in qa]
    print(f"DOC_IDS per question: min={min(ndocs)} max={max(ndocs)} avg={sum(ndocs)/len(ndocs):.1f}")

q = json.load(open("data/dev_Q_A.json"))[0]
print("\n=== sample instance (keys) ===")
print(list(q.keys()))
print("TITLE:", q["QUESTION_TITLE"][:150])
print("BODY :", q["QUESTION_TEXT"][:250])
print("ANSWERABLE:", q["ANSWERABLE"], "| DOCUMENT:", q["DOCUMENT"])
print("ANSWER:", str(q["ANSWER"])[:200])

print("\n=== technotes (loading 278MB, ~30s) ===")
tn = json.load(open("data/training_dev_technotes.json"))
print("count:", len(tn))
k = next(iter(tn))
d = tn[k]
print("doc keys:", list(d.keys()))
print("metadata keys:", list(d["metadata"].keys()))
print("title:", d["title"][:100])
print("text len:", len(d["text"]))
print("text head:", d["text"][:300].replace("\n", " "))
