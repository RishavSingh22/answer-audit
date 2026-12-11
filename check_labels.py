import re
from pathlib import Path

import pandas as pd

data = Path("data")
df = pd.read_csv(data / "labelled_unblinded.csv", dtype=str, encoding="utf-8-sig").fillna("")
df["is_impossible"] = df["is_impossible"].str.lower() == "true"

ABSTAIN = re.compile(
    r"not stated|not mention|no mention|does not (say|state|give|provide|specify|mention)|"
    r"doesn't|cannot|can't|not provided|not specified|no information|unknown",
    re.I,
)

sus = df[df["is_impossible"] & (df["label"] == "correct")
         & ~df["model_answer"].apply(lambda a: bool(ABSTAIN.search(a)))]
print(f"Unanswerable rows labelled 'correct' that do NOT look like abstentions: {len(sus)}")
print(sus.groupby(["model", "prompt_style"]).size())

sus[["item", "sample_id", "model", "prompt_style", "question", "model_answer", "notes"]].to_csv(
    data / "label_review2.csv", index=False, encoding="utf-8-sig"
)
print("\nSaved: data\\label_review2.csv")