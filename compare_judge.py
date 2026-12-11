from pathlib import Path

import pandas as pd

data = Path("data")
df = pd.read_csv(data / "labelled_unblinded.csv", dtype=str, encoding="utf-8-sig").fillna("")
judge = pd.read_csv(data / "judge_answers.csv", dtype=str).fillna("")
df["is_impossible"] = df["is_impossible"].str.lower() == "true"

m = df.merge(judge[["item", "judge_verdict"]], on="item")
print(f"Rows compared: {len(m)} | UNPARSED judge replies: {(m['judge_verdict'] == 'UNPARSED').sum()}")
m = m[m["judge_verdict"] != "UNPARSED"].copy()

# partial counts as not-correct for both sides
m["human_ok"] = m["label"] == "correct"
m["judge_ok"] = m["judge_verdict"] == "CORRECT"


def kappa(a, b):
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report(d, title):
    agree = (d["human_ok"] == d["judge_ok"]).mean()
    print(f"{title}: n={len(d)} | agreement {100*agree:.1f}% | kappa {kappa(d['human_ok'], d['judge_ok']):.2f}")


print("\n=== Overall ===")
report(m, "All")
report(m[~m["is_impossible"]], "Answerable questions")
report(m[m["is_impossible"]], "Unanswerable questions")

print("\n=== Confusion matrix (rows = you, columns = judge) ===")
print(pd.crosstab(m["human_ok"].map({True: "you: correct", False: "you: not correct"}),
                  m["judge_ok"].map({True: "judge: CORRECT", False: "judge: INCORRECT"})))

print("\n=== Does the judge give the same picture as you? (% rated correct) ===")
rows = []
for (model, style), g in m.groupby(["model", "prompt_style"]):
    a, u = g[~g["is_impossible"]], g[g["is_impossible"]]
    rows.append({
        "model": model, "prompt": style,
        "you_answerable_%": round(100 * a["human_ok"].mean(), 1),
        "judge_answerable_%": round(100 * a["judge_ok"].mean(), 1),
        "you_unanswerable_%": round(100 * u["human_ok"].mean(), 1),
        "judge_unanswerable_%": round(100 * u["judge_ok"].mean(), 1),
    })
print(pd.DataFrame(rows).to_string(index=False))

dis = m[m["human_ok"] != m["judge_ok"]][
    ["item", "model", "prompt_style", "is_impossible", "label", "judge_verdict",
     "question", "gold_answers", "model_answer", "notes"]
]
dis.to_csv(data / "judge_disagreements.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved {len(dis)} disagreements to data\\judge_disagreements.csv")