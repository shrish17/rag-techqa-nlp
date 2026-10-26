import spacy, re, json, random
from spacy.matcher import Matcher

PATTERNS = [
    # DB2/IBM message codes: SQL0803N, DIA3202C, CEE0374C
    ("ERROR_CODE", r"\b[A-Z]{2,5}\d{3,5}[A-Z]?\b"),
    # CVE identifiers
    ("CVE",        r"\bCVE-\d{4}-\d{4,7}\b"),
    # APAR / fix IDs: PI12345, IV98765, IT01234
    ("APAR",       r"\b(?:PI|PM|PK|IV|IT|IJ|LI)\d{5,6}\b"),
    # dotted versions: 8.1, 11.5.4, 7.0.0.37
    ("VERSION",    r"\b\d+(?:\.\d+){1,3}\b"),
    # fixpack notation: FP7, Fix Pack 3, iFix 4
    ("FIXPACK",    r"\b(?:FP\d+|Fix\s?Pack\s?\d+|iFix\s?\d+|IF\d{3,4})\b"),
    # HTTP-ish / numeric return codes stated as such
    ("RETCODE",    r"\b(?:RC|rc|return code)[= ]?-?\d{1,5}\b"),
]
COMPILED = [(lbl, re.compile(p)) for lbl, p in PATTERNS]

def extract(text):
    found = {}
    for lbl, rx in COMPILED:
        for m in rx.finditer(text):
            found.setdefault(lbl, set()).add(m.group(0))
    return {k: sorted(v) for k, v in found.items()}

if __name__ == "__main__":
    chunks = json.load(open("data/chunks.json"))
    random.seed(7)

    print("=== sanity check ===")
    t = "Error SQL0803N occurred after upgrading to version 11.5.4 with FP7. See CVE-2015-3183 and APAR PI45678, rc=-1042."
    for k, v in extract(t).items():
        print(f"  {k}: {v}")

    print("\n=== on 5 random corpus chunks ===")
    for c in random.sample(chunks, 5):
        e = extract(c["text"])
        print(f"\n[{c['chunk_id']}] {c['title'][:70]}")
        if e:
            for k, v in e.items():
                print(f"  {k}: {v[:6]}")
        else:
            print("  (none)")

    print("\n=== coverage over 2000 chunks ===")
    from collections import Counter
    cnt, withany = Counter(), 0
    for c in random.sample(chunks, 2000):
        e = extract(c["text"])
        if e: withany += 1
        for k, v in e.items():
            cnt[k] += len(v)
    print(f"chunks with >=1 entity: {withany}/2000 ({withany/20:.0f}%)")
    for k, n in cnt.most_common():
        print(f"  {k}: {n} total")
