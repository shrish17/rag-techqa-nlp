import json, re, sys

CHUNK_CHARS = 2000      # ~500 tokens
OVERLAP     = 400       # ~100 tokens
MAX_DOC     = 60000     # truncate pathological docs

def clean(t):
    t = re.sub(r"\[\s*(?:https?://|/)[^\]]*\]", " ", t)   # strip link boilerplate
    t = re.sub(r"(?:https?://|www\.)\S+", " ", t)     # bare URLs
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def chunk(text):
    text = clean(text)[:MAX_DOC]
    out, start = [], 0
    while start < len(text):
        end = start + CHUNK_CHARS
        if end < len(text):                      # prefer a paragraph/sentence break
            for sep in ("\n\n", "\n", ". "):
                p = text.rfind(sep, start + CHUNK_CHARS // 2, end)
                if p != -1:
                    end = p + len(sep)
                    break
        piece = text[start:end].strip()
        if len(piece) > 50:
            out.append((piece, start))
        if end >= len(text):
            break
        start = max(start + 1, end - OVERLAP)
    return out

corpus = json.load(open("data/dev_corpus.json"))
dry = "--dry" in sys.argv

if dry:
    for did in list(corpus)[:2]:
        d = corpus[did]
        cs = chunk(d["text"])
        print(f"\n=== {did} | {len(d['text'])} chars -> {len(cs)} chunks ===")
        print("TITLE:", d["title"][:90])
        for i, (c, off) in enumerate(cs[:2]):
            print(f"\n--- chunk {i} @{off} ({len(c)} chars) ---")
            print(c[:400].replace("\n", " "))
    sys.exit()

chunks = []
for did, d in corpus.items():
    for i, (text, off) in enumerate(chunk(d["text"])):
        chunks.append({
            "chunk_id": f"{did}::{i}",
            "doc_id": did,
            "title": d["title"],
            "product": (d.get("metadata") or {}).get("productName", ""),
            "offset": off,
            "text": f"{d['title']}\n\n{text}",
            "raw_text": text,
        })

json.dump(chunks, open("data/chunks.json", "w"))
lens = [len(c["text"]) for c in chunks]
print(f"{len(chunks):,} chunks from {len(corpus):,} docs")
print(f"chars/chunk: min={min(lens)} avg={sum(lens)//len(lens)} max={max(lens)}")
