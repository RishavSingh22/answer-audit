from pathlib import Path

import pandas as pd

data = Path("data")
VALID = {"near_match", "wrong_span", "outside_knowledge", "over_abstained", "other"}

sheet = pd.read_excel(data / "error_types_blind.xlsx", dtype=str).fillna("")
sheet["error_type"] = sheet["error_type"].str.strip().str.lower()

blank = sheet[sheet["error_type"] == ""]
invalid = sheet[(sheet["error_type"] != "") & (~sheet["error_type"].isin(VALID))]
print(f"Rows tagged: {len(sheet)} | blank: {len(blank)} | invalid: {len(invalid)}")
if len(blank) or len(invalid):
    print("Blank:", list(blank["item"])[:20], "Invalid:", list(invalid["item"])[:20])
    raise SystemExit("Fix these rows in Excel, save, close Excel, and rerun.")

df = pd.read_csv(data / "labelled_unblinded.csv", dtype=str, encoding="utf-8-sig").fillna("")
df["is_impossible"] = df["is_impossible"].str.lower() == "true"

m = (
    sheet[["item", "error_type", "notes"]]
    .rename(columns={"notes": "error_notes"})
    .merge(
        df[["item", "sample_id", "model", "label", "question", "gold_answers",
            "model_answer", "context", "is_impossible"]],
        on="item",
    )
)

pd.set_option("display.width", 200)

print("\n=== Error types by model (strict prompt failures only) ===")
print(pd.crosstab(m["model"], m["error_type"], margins=True))

print("\n=== Error types by question kind ===")
m["kind"] = m["is_impossible"].map({True: "unanswerable", False: "answerable"})
print(pd.crosstab(m["kind"], m["error_type"], margins=True))

print("\n=== Earlier label vs error type ===")
print(pd.crosstab(m["label"], m["error_type"], margins=True))

# rows where the two labelling passes disagree logically
r1 = m[(m["error_type"] == "near_match") & (~m["is_impossible"])]
r2 = m[(m["error_type"] == "wrong_span") & (m["is_impossible"])]
r3 = m[(m["error_type"] == "over_abstained") & (m["label"] != "wrong_abstain")]
review = pd.concat([r1, r2, r3])
print(f"\n=== Consistency check: {len(review)} rows to re-check ===")
print(f"near_match on answerable: {len(r1)} | wrong_span on unanswerable: {len(r2)} "
      f"| over_abstained but label != wrong_abstain: {len(r3)}")
review[["item", "question", "model_answer", "label", "error_type", "error_notes"]].to_csv(
    data / "error_review.csv", index=False, encoding="utf-8-sig"
)

m.to_csv(data / "error_tagged.csv", index=False, encoding="utf-8-sig")
print("\nSaved: error_tagged.csv, error_review.csv")