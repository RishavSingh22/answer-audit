from pathlib import Path

import pandas as pd

data = Path("data")
out_dir = Path("app") / "data"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data / "labelled_unblinded.csv", dtype=str, encoding="utf-8-sig").fillna("")
judge = pd.read_csv(data / "judge_answers.csv", dtype=str).fillna("")
errs = pd.read_csv(data / "error_tagged.csv", dtype=str, encoding="utf-8-sig").fillna("")

m = df.merge(judge[["item", "judge_verdict"]], on="item", how="left")
m = m.merge(errs[["item", "error_type"]], on="item", how="left")
m = m.fillna("")

m.to_csv(out_dir / "final.csv", index=False, encoding="utf-8-sig")
print(f"Saved {len(m)} rows to {(out_dir / 'final.csv').resolve()}")