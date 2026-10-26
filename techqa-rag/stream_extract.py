import tarfile, requests, os

URL = "https://huggingface.co/datasets/PrimeQA/TechQA/resolve/main/TechQA.tar.gz"
OUT = "data"
MAX_MB = 800  # skip anything bigger (the full technote corpus)

print("Streaming... this takes ~15 min at 3MB/s. Do not interrupt.\n", flush=True)

with requests.get(URL, stream=True, timeout=60) as r:
    r.raise_for_status()
    r.raw.decode_content = False
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            mb = m.size / 1e6
            if mb > MAX_MB:
                print(f"SKIP  {m.name}  ({mb:.1f} MB)", flush=True)
                continue
            print(f"KEEP  {m.name}  ({mb:.1f} MB)", flush=True)
            f = tar.extractfile(m)
            dest = os.path.join(OUT, os.path.basename(m.name))
            with open(dest, "wb") as out:
                while chunk := f.read(1 << 20):
                    out.write(chunk)

print("\nDone.", flush=True)
os.system(f"ls -lh {OUT}")
