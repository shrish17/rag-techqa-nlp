from datasets import load_dataset

candidates = ["PrimeQA/TechQA", "rojagtap/techqa", "techqa"]

for name in candidates:
    print(f"\n--- trying {name} ---", flush=True)
    try:
        ds = load_dataset(name)
        print("SUCCESS:", ds, flush=True)
        break
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
