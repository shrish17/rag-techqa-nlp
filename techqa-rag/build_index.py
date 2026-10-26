import json, time
from collections import Counter
from sentence_transformers import SentenceTransformer
import chromadb
from entity_stats import extract

HIGH = {"ERROR_CODE", "APAR", "CVE", "RETCODE"}
LOW  = {"VERSION", "FIXPACK"}

chunks = json.load(open("data/chunks.json"))
N = len(chunks)
print(f"{N:,} chunks", flush=True)

print("extracting entities...", flush=True)
df = Counter()
ents_per_chunk = []
for c in chunks:
    e = extract(c["text"])
    keep = {v for k, vs in e.items() if k in HIGH | LOW for v in vs}
    ents_per_chunk.append(keep)
    for v in keep:
        df[v] += 1
json.dump(df, open("data/df.json", "w"))

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
texts = [c["text"] for c in chunks]

print("embedding (this is the slow part)...", flush=True)
t0 = time.time()
emb = model.encode(texts, batch_size=32, show_progress_bar=True,
                   normalize_embeddings=True)
print(f"done in {time.time()-t0:.0f}s", flush=True)

client = chromadb.PersistentClient(path="data/chroma")
try:
    client.delete_collection("techqa")
except Exception:
    pass
col = client.create_collection("techqa", metadata={"hnsw:space": "cosine"})

B = 2000
for i in range(0, N, B):
    sl = slice(i, min(i + B, N))
    col.add(
        ids=[c["chunk_id"] for c in chunks[sl]],
        embeddings=emb[sl].tolist(),
        documents=[c["text"] for c in chunks[sl]],
        metadatas=[{
            "doc_id": c["doc_id"],
            "title": c["title"][:200],
            "product": (c.get("product") or "")[:100],
            "entities": "|".join(sorted(e)),
        } for c, e in zip(chunks[sl], ents_per_chunk[sl])],
    )
    print(f"  indexed {min(i+B, N):,}/{N:,}", flush=True)

print("collection count:", col.count())
