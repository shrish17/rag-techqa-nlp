import json, re
from collections import Counter, defaultdict

# ordered: first match wins, so specific patterns beat generic ones
PATTERNS = [
    ("CVE",        r"\bCVE-\d{4}-\d{4,7}\b"),
    ("APAR",       r"\b(?:PI|PM|PK|IV|IT|IJ|LI)\d{5,6}\b"),
    ("FIXPACK",    r"\b(?:FP\d+|Fix\s?Pack\s?\d+|iFix\s?\d+|IF\d{3,4})\b"),
    ("RETCODE",    r"\b(?:RC|rc|return code)[= ]?-?\d{1,5}\b"),
    ("ERROR_CODE", r"\b[A-Z]{2,5}\d{3,5}[A-Z]?\b"),
    ("IPADDR",     r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("VERSION",    r"\b\d+\.\d+(?:\.\d+){0,2}\b"),
]
COMPILED = [(l, re.compile(p)) for l, p in PATTERNS]

def extract(text):
    taken, found = [], {}
    for lbl, rx in COMPILED:
        for m in rx.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue                      # overlaps an earlier, higher-priority match
            taken.append((m.start(), m.end()))
            found.setdefault(lbl, set()).add(m.group(0))
    return {k: sorted(v) for k, v in found.items()}

if __name__ == "__main__":
    chunks = json.load(open("data/chunks.json"))
    N = len(chunks)
    df = defaultdict(Counter)
    for c in chunks:
        for lbl, vals in extract(c["text"]).items():
            for v in vals:
                df[lbl][v] += 1

    print(f"corpus: {N:,} chunks\n")
    for lbl, cnt in df.items():
        print(f"=== {lbl}: {len(cnt):,} unique ===")
        print("  most common:", [f"{v}({n})" for v, n in cnt.most_common(10)])
        rare = sum(1 for n in cnt.values() if n <= 5)
        print(f"  appearing in <=5 chunks: {rare:,} ({rare/len(cnt)*100:.0f}%)\n")

    json.dump({l: dict(c) for l, c in df.items()}, open("data/entity_df.json", "w"))
