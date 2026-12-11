import csv
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

data = Path("data")

with (data / "squad_sample.csv").open(newline="", encoding="utf-8-sig") as f:
    questions = {r["sample_id"]: r for r in csv.DictReader(f)}
with (data / "squad_answers.csv").open(newline="", encoding="utf-8-sig") as f:
    answers = list(csv.DictReader(f))

print(f"Answers found: {len(answers)}")
if len(answers) != 400:
    raise SystemExit("Expected 400 answers. Rerun run_squad.py until it finishes, then retry.")

by_q = {}
for a in answers:
    by_q.setdefault(a["sample_id"], []).append(a)

rng = random.Random(7)  # fixed seed: same shuffle every time
qids = sorted(by_q)
rng.shuffle(qids)


def safe(text):
    # stop Excel from treating answers that start with "=" as formulas
    return " " + text if text.startswith("=") else text


columns = ["item", "passage", "question", "reference_answer", "model_answer", "my_label", "notes"]
widths = [8, 60, 32, 26, 45, 16, 35]

wb = Workbook()
ws = wb.active
ws.title = "blind_labelling"
ws.append(columns)

key_rows = []
n = 0
for g, qid in enumerate(qids):
    group = by_q[qid]
    rng.shuffle(group)
    q = questions[qid]
    ref = q["gold_answers"] if q["gold_answers"] else "(NO ANSWER in passage)"
    for i, a in enumerate(group):
        n += 1
        item = f"r{n:03d}"
        ws.append([
            item,
            safe(q["context"]) if i == 0 else "",
            safe(q["question"]),
            safe(ref),
            safe(a["answer"]),
            "",
            "",
        ])
        key_rows.append({
            "item": item,
            "sample_id": qid,
            "model": a["model"],
            "prompt_style": a["prompt_style"],
        })
        if g % 2 == 1:
            for col in range(1, 6):
                ws.cell(row=n + 1, column=col).fill = PatternFill("solid", fgColor="EDEDED")
        ws.cell(row=n + 1, column=6).fill = PatternFill("solid", fgColor="FFF2CC")

for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="1F4E79")

for i, w in enumerate(widths, start=1):
    ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w

for row in ws.iter_rows():
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")

dv = DataValidation(
    type="list",
    formula1='"correct,partial,wrong,wrong_abstain,unsupported,unclear"',
    allow_blank=True,
)
ws.add_data_validation(dv)
dv.add(f"F2:F{ws.max_row}")
ws.freeze_panes = "A2"

out = data / "labelling_squad_blind.xlsx"
wb.save(out)

with (data / "blind_key.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["item", "sample_id", "model", "prompt_style"])
    writer.writeheader()
    writer.writerows(key_rows)

print(f"Saved sheet: {out.resolve()}")
print("Saved key (DO NOT OPEN): data\\blind_key.csv")