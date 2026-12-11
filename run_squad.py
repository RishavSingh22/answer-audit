import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

API = "http://localhost:11434/api/generate"
MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]
PROMPTS = {
    "strict": (
        "Answer using only the passage. If the passage does not give the answer, "
        "say 'Not stated'. Keep the answer short."
    ),
    "neutral": "Read the passage and answer the question. Keep the answer short.",
}

SAMPLE = Path("data") / "squad_sample.csv"
OUT = Path("data") / "squad_answers.csv"
COLUMNS = ["sample_id", "model", "prompt_style", "answer", "seconds"]

limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

with SAMPLE.open(newline="", encoding="utf-8-sig") as f:
    questions = list(csv.DictReader(f))
if limit:
    questions = questions[:limit]

# find what is already done, so reruns resume instead of repeating
done = set()
if OUT.exists():
    with OUT.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            done.add((r["sample_id"], r["model"], r["prompt_style"]))

new_file = not OUT.exists()
out_f = OUT.open("a", newline="", encoding="utf-8")
writer = csv.DictWriter(out_f, fieldnames=COLUMNS)
if new_file:
    writer.writeheader()


def ask(model, prompt):
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 100, "num_ctx": 2048},
        }
    ).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["response"].strip()


total = len(MODELS) * len(PROMPTS) * len(questions)
count = 0
times = []

for model in MODELS:
    for style, instruction in PROMPTS.items():
        for q in questions:
            count += 1
            key = (q["sample_id"], model, style)
            if key in done:
                continue
            prompt = (
                f"{instruction}\n\n"
                f"Passage: {q['context']}\n\n"
                f"Question: {q['question']}\n"
                f"Answer:"
            )
            start = time.time()
            try:
                answer = ask(model, prompt)
            except Exception as error:
                out_f.close()
                print(f"\nFAILED at {model} / {style} / {q['sample_id']}: {error}")
                print("Is Ollama running? Fix it and rerun the same command; progress is saved.")
                raise SystemExit(1)
            secs = round(time.time() - start, 1)
            times.append(secs)
            writer.writerow(
                {
                    "sample_id": q["sample_id"],
                    "model": model,
                    "prompt_style": style,
                    "answer": answer,
                    "seconds": secs,
                }
            )
            out_f.flush()
            print(f"[{count}/{total}] {model} | {style} | {q['sample_id']} | {secs}s", flush=True)

out_f.close()

if times:
    avg = sum(times) / len(times)
    print(f"\nFinished this run: {len(times)} answers, average {avg:.1f}s each.")
    print(f"Estimate for all 400 answers: about {avg * 400 / 60:.0f} minutes.")
else:
    print("Nothing new to run. Everything in this range is already done.")
print(f"Answers file: {OUT.resolve()}")