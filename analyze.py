import math
from pathlib import Path

import pandas as pd

data = Path("data")
VALID = {"correct", "partial", "wrong", "wrong_abstain", "unsupported", "unclear"}

sheet = pd.read_excel(data / "labelling_squad_blind.xlsx", dtype=str).fillna("")
key = pd.read_csv(data / "blind_key.csv", dtype=str)
sample = pd.read_csv(data / "squad_sample.csv", dtype=str, encoding="utf-8-sig")
answers = pd.read_csv(data / "squad_answers.csv", dtype=str)

sample["is_impossible"] = sample["is_impossible"].str.lower() == "true"
sheet["label"] = sheet["my_label"].str.strip().str.lower()

# ---- validation ----
blank = sheet[sheet["label"] == ""]
invalid = sheet[(sheet["label"] != "") & (~sheet["label"].isin(VALID))]
print(f"Rows in sheet: {len(sheet)} | blank labels: {len(blank)} | invalid labels: {len(invalid)}")
if len(blank) or len(invalid):
    print("Blank/invalid items:", list(blank["item"])[:20], list(invalid["item"])[:20])
    raise SystemExit("Fix these rows in Excel, save, close Excel, and rerun.")

df = (
    sheet[["item", "model_answer", "label", "notes"]]
    .merge(key, on="item")
    .merge(sample[["sample_id", "question", "context", "gold_answers", "is_impossible"]], on="sample_id")
)

DISPUTED = {"s034"}  # SQuAD flags this unanswerable, but the passage states the answer
df = df[~df["sample_id"].isin(DISPUTED)].copy()

print(f"Rows after unblinding: {len(df)} (should be 400)\n")


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(k, n):
    return round(100 * k / n, 1) if n else float("nan")


def summarize(d):
    rows = []
    for (model, style), g in d.groupby(["model", "prompt_style"]):
        a = g[~g["is_impossible"]]
        u = g[g["is_impossible"]]
        na, nu = len(a), len(u)
        kc = (a["label"] == "correct").sum()
        ku = (u["label"] == "unsupported").sum()
        lo1, hi1 = wilson(kc, na)
        lo2, hi2 = wilson(ku, nu)
        rows.append({
            "model": model,
            "prompt": style,
            "ans_n": na,
            "ans_correct_%": pct(kc, na),
            "ans_CI95": f"{100*lo1:.0f}-{100*hi1:.0f}",
            "ans_wrong_abstain_%": pct((a["label"] == "wrong_abstain").sum(), na),
            "ans_wrong_%": pct((a["label"] == "wrong").sum(), na),
            "ans_partial_%": pct((a["label"] == "partial").sum(), na),
            "unans_n": nu,
            "unans_abstained_%": pct((u["label"] == "correct").sum(), nu),
            "unans_hallucinated_%": pct(ku, nu),
            "hallu_CI95": f"{100*lo2:.0f}-{100*hi2:.0f}",
        })
    return pd.DataFrame(rows)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

print("=== Label counts per model/prompt ===")
print(pd.crosstab([df["model"], df["prompt_style"]], df["label"]))

print("\n=== MAIN RESULTS (ans = answerable questions, unans = unanswerable) ===")
main = summarize(df)
print(main.to_string(index=False))
main.to_csv(data / "results_summary.csv", index=False)

print("\n=== Sensitivity check: excluding s001-s005 (seen with model names) ===")
excl = {f"s{i:03d}" for i in range(1, 6)}
print(summarize(df[~df["sample_id"].isin(excl)]).to_string(index=False))

# ---- label consistency check ----
bad1 = df[(~df["is_impossible"]) & (df["label"] == "unsupported")]
bad2 = df[(df["is_impossible"]) & (df["label"].isin(["wrong", "wrong_abstain"]))]
print(f"\n=== Consistency check ===")
print(f"'unsupported' on ANSWERABLE questions: {len(bad1)} (review these)")
print(f"'wrong'/'wrong_abstain' on UNANSWERABLE questions: {len(bad2)} (review these)")
pd.concat([bad1, bad2])[["item", "sample_id", "question", "model_answer", "label", "notes"]].to_csv(
    data / "label_review.csv", index=False, encoding="utf-8-sig"
)

# ---- case study candidates ----
cases = df[df["label"].isin(["unsupported", "wrong", "wrong_abstain", "partial", "unclear"])]
cases = cases[["item", "sample_id", "model", "prompt_style", "label", "question",
               "gold_answers", "model_answer", "notes", "context"]]
cases.to_csv(data / "case_candidates.csv", index=False, encoding="utf-8-sig")

# ---- full unblinded table for the dashboard later ----
df.to_csv(data / "labelled_unblinded.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved: results_summary.csv, label_review.csv, case_candidates.csv ({len(cases)} rows), labelled_unblinded.csv")