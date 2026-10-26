from huggingface_hub import list_repo_files

for repo in ["rojagtap/techqa", "PrimeQA/TechQA"]:
    print(f"\n--- {repo} ---", flush=True)
    try:
        for f in list_repo_files(repo, repo_type="dataset"):
            print("  ", f, flush=True)
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
