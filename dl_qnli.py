import os
from datasets import load_dataset
for repo in ["nyu-mll/glue", "glue"]:
    try:
        ds = load_dataset(repo, "qnli")
        print("OK repo =", repo)
        for k in ds:
            print(f"  {k}: {len(ds[k])} 条  列={ds[k].column_names}")
        print(ds["train"][0])
        break
    except Exception as e:
        print("FAIL", repo, type(e).__name__, str(e)[:200])
