import json, math
from sentence_transformers import SentenceTransformer
import chromadb
from entity_stats import extract

HIGH = {"ERROR_CODE", "APAR", "CVE", "RETCODE"}
LOW  = {"VERSION", "FIXPACK"}
QPREFIX = "Represent this sentence for searching relevant passages: "

_model = None
def model():
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return _model

col = chromadb.PersistentClient(path="data/chroma").get_collection("techqa")
DF = json.load(open("data/df.json"))
N  = col.count()

def q_entities(text):
    e = extract(text)
    out = {}
    for lbl, vals in e.items():
        if lbl in HIGH: out.update({v: 1.0 for v in vals})
        elif lbl in LOW: out.update({v: 0.3 for v in vals})
    return out

def idf(term):
    return math.log(N / (1 + DF.get(term, 0)))

def search(question, doc_ids=None, k=10, boost=0.0, pool=50):
    qv = model().encode(QPREFIX + question, normalize_embeddings=True).tolist()
    where = {"doc_id": {"$in": list(doc_ids)}} if doc_ids else None
    r = col.query(query_embeddings=[qv], n_results=pool, where=where,
                  include=["metadatas", "distances", "documents"])
    hits = []
    qe = q_entities(question) if boost else {}
    for cid, md, dist, doc in zip(r["ids"][0], r["metadatas"][0],
                                  r["distances"][0], r["documents"][0]):
        score = 1.0 - dist                      # cosine similarity
        bonus = 0.0
        if qe:
            ce = set((md.get("entities") or "").split("|")) - {""}
            for t, w in qe.items():
                if t in ce:
                    bonus += w * idf(t)
        hits.append({"chunk_id": cid, "doc_id": md["doc_id"], "title": md["title"],
                     "sim": score, "score": score + boost * bonus,
                     "bonus": bonus, "text": doc})
    hits.sort(key=lambda h: -h["score"])
    return hits[:k]
