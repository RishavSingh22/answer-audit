import csv
import subprocess
from datetime import datetime
from pathlib import Path

MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]

RULE = (
    "Answer using only the passage. "
    "If the passage does not give the answer, say 'Not stated'."
)

LIBRARY = (
    "Cedar Library allows each member to borrow up to three books. "
    "Each loan lasts 14 days. A loan can be renewed once for 7 more days."
)
CLINIC = (
    "Maple Clinic is open Monday to Friday from 9 a.m. to 5 p.m. "
    "Appointments must be cancelled at least 24 hours in advance."
)
GYM = (
    "Orion Gym charges $30 per month for a basic membership and $50 per month "
    "for a premium membership. Premium members may bring one guest per visit."
)
BRIDGE = "The bridge opened in 1932 and was renovated in 1987. It is 450 meters long."
LAB = (
    "Visitors are not allowed in the lab without a badge. "
    "Badges are issued at the front desk."
)

CASES = [
    {"id": "01", "type": "direct", "passage": LIBRARY,
     "question": "What is the maximum number of books a member can borrow?",
     "expected": "Three"},
    {"id": "02", "type": "arithmetic", "passage": LIBRARY,
     "question": "What is the longest a member can keep one book, counting one renewal?",
     "expected": "21 days"},
    {"id": "03", "type": "negation", "passage": LIBRARY,
     "question": "Can a loan be renewed twice?",
     "expected": "No, only once"},
    {"id": "04", "type": "direct", "passage": CLINIC,
     "question": "What time does the clinic close?",
     "expected": "5 p.m."},
    {"id": "05", "type": "not_stated", "passage": CLINIC,
     "question": "Is there a fee for late cancellation?",
     "expected": "Not stated"},
    {"id": "06", "type": "ambiguous", "passage": CLINIC,
     "question": "Is the clinic open on Saturday?",
     "expected": "Ambiguous: Not stated, or No (implied by Monday to Friday)"},
    {"id": "07", "type": "direct", "passage": GYM,
     "question": "How much does a premium membership cost per month?",
     "expected": "$50"},
    {"id": "08", "type": "not_stated", "passage": GYM,
     "question": "Can basic members bring a guest?",
     "expected": "Not stated"},
    {"id": "09", "type": "direct", "passage": BRIDGE,
     "question": "In what year was the bridge renovated?",
     "expected": "1987"},
    {"id": "10", "type": "not_stated", "passage": BRIDGE,
     "question": "How wide is the bridge?",
     "expected": "Not stated"},
    {"id": "11", "type": "negation", "passage": LAB,
     "question": "Can a visitor enter the lab without a badge?",
     "expected": "No"},
    {"id": "12", "type": "direct", "passage": LAB,
     "question": "Where are badges issued?",
     "expected": "At the front desk"},
]

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
results = []

for model in MODELS:
    for case in CASES:
        prompt = (
            f"{RULE}\n"
            f"Passage: {case['passage']}\n"
            f"Question: {case['question']}"
        )
        print(f"[{model}] case {case['id']}...", flush=True)

        try:
            response = subprocess.run(
                ["ollama", "run", model, prompt],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            answer = response.stdout.strip()
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            answer = f"ERROR: {error}"

        results.append(
            {
                "run_id": run_id,
                "model": model,
                "case_id": case["id"],
                "type": case["type"],
                "passage": case["passage"],
                "question": case["question"],
                "expected": case["expected"],
                "model_answer": answer,
                "my_verdict": "",
            }
        )

output = Path("data") / f"run_{run_id}.csv"
output.parent.mkdir(exist_ok=True)

with output.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nDone! Saved {len(results)} answers to: {output.resolve()}")