import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

data_dir = Path("data")
latest = sorted(data_dir.glob("run_2*.csv"))[-1]
print(f"Reading: {latest.name}")

with latest.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: (r["case_id"], r["model"]))

columns = ["case_id", "model", "passage", "question", "expected", "model_answer", "my_verdict"]
widths = [8, 16, 45, 35, 25, 50, 18]

wb = Workbook()
ws = wb.active
ws.title = "labelling"
ws.append(columns)

for r in rows:
    ws.append([r[c] for c in columns])

header_fill = PatternFill("solid", fgColor="1F4E79")
for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = header_fill

for i, w in enumerate(widths, start=1):
    ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w

for row in ws.iter_rows(min_row=1):
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")

# colour the column you must fill in
fill_me = PatternFill("solid", fgColor="FFF2CC")
for row in ws.iter_rows(min_row=2, min_col=7, max_col=7):
    for cell in row:
        cell.fill = fill_me

# dropdown for my_verdict
dv = DataValidation(
    type="list",
    formula1='"correct,partial,wrong_abstain,unsupported,acceptable"',
    allow_blank=True,
)
ws.add_data_validation(dv)
dv.add(f"G2:G{ws.max_row}")

ws.freeze_panes = "A2"

out = data_dir / "labelling_v1.xlsx"
wb.save(out)
print(f"Saved: {out.resolve()}")