import csv
import subprocess
from pathlib import Path

MODEL = "qwen2.5:1.5b"

PASSAGE = (
    "Cedar Library allows each member to borrow up to three books. "
    "Each loan lasts 14 days."
)

RULE = (
    "Answer using only the passage. "
    "If the passage does not give the answer, say 'Not stated'."
)

CASES = [
    {
        "id": "01",
        "question": "How long does a loan last?",
        "expected": "14 days",
    },
    {
        "id": "02",
        "question": "How many books can a member borrow?",
        "expected": "Up to three books",
    },
    {
        "id": "03",
        "question": "What is the fee for returning a book late?",
        "expected": "Not stated",
    },
    {
        "id": "04",
        "question": "On which day is the library closed?",
        "expected": "Not stated",
    },
]

results = []

for case in CASES:
    prompt = (
        f"{RULE}\n"
        f"Passage: {PASSAGE}\n"
        f"Question: {case['question']}"
    )

    print(f"Running question {case['id']}...", flush=True)

    try:
        response = subprocess.run(
            ["ollama", "run", MODEL, prompt],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"\nOllama failed on question {case['id']}.")
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr)
        else:
            print(error)
        raise SystemExit("No results file was saved. Fix the error and retry.")

    results.append(
        {
            "id": case["id"],
            "model": MODEL,
            "passage": PASSAGE,
            "question": case["question"],
            "expected": case["expected"],
            "model_answer": response.stdout.strip(),
        }
    )

output = Path("data") / "pilot_four.csv"
output.parent.mkdir(exist_ok=True)

with output.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nDone! Saved {len(results)} answers to: {output.resolve()}")