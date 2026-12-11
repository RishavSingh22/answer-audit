from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

data = Path("data")
df = pd.read_csv(data / "labelled_unblinded.csv", dtype=str, encoding="utf-8-sig").fillna("")

bad = df[
    (df["prompt_style"] == "strict")
    & (df["label"].isin(["unsupported", "wrong", "wrong_abstain", "partial"]))
].copy()
bad = bad.sample(frac=1, random_state=11).reset_index(drop=True)
print(f"Failure rows to tag: {len(bad)}")


def safe(t):
    return " " + t if t.startswith("=") else t


columns = ["item", "passage", "question", "reference_answer", "model_answer",
           "my_earlier_label", "error_type", "notes"]
widths = [8, 60, 32, 26, 45, 16, 18, 35]

wb = Workbook()
ws = wb.active
ws.title = "error_types"
ws.append(columns)
for _, r in bad.iterrows():
    ref = r["gold_answers"] if r["gold_answers"] else "(NO ANSWER in passage)"
    ws.append([r["item"], safe(r["context"]), safe(r["question"]), safe(ref),
               safe(r["model_answer"]), r["label"], "", ""])

for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="1F4E79")
for i, w in enumerate(widths, start=1):
    ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w
for row in ws.iter_rows():
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
for row in ws.iter_rows(min_row=2, min_col=7, max_col=7):
    for cell in row:
        cell.fill = PatternFill("solid", fgColor="FFF2CC")

dv = DataValidation(type="list",
                    formula1='"near_match,wrong_span,outside_knowledge,over_abstained,other"',
                    allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"G2:G{ws.max_row}")
ws.freeze_panes = "A2"

out = data / "error_types_blind.xlsx"
wb.save(out)
print(f"Saved: {out.resolve()}")