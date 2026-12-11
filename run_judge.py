import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

API = "http://localhost:11434/api/generate"
JUDGE = "qwen2.5:3b"
SRC = Path("data") / "labelled_unblinded.csv"
OUT = Path("data") / "judge_answers.csv"
COLUMNS = ["item", "judge_model", "judge_raw", "judge_verdict", "seconds"]

limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

with SRC.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
rows.sort(key=lambda r: r["item"])
if limit:
    rows = rows[:limit]

done = set()
if OUT.exists():
    with OUT.open(newline="", encoding="utf-8") as f:
        done = {r["item"] for r in csv.DictReader(f)}

new_file = not OUT.exists()
out_f = OUT.open("a", newline="", encoding="utf-8")
writer = csv.DictWriter(out_f, fieldnames=COLUMNS)
if new_file:
    writer.writeheader()


def ask(prompt):
    body = json.dumps({
        "model": JUDGE,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 8, "num_ctx": 2048},
    }).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["response"].strip()


def parse(raw):
    up = raw.upper()
    if "INCORRECT" in up:
        return "INCORRECT"
    if "CORRECT" in up:
        return "CORRECT"
    return "UNPARSED"


times = []
for n, r in enumerate(rows, start=1):
    if r["item"] in done:
        continue
    ref = r["gold_answers"] if r["gold_answers"] else (
        "NONE (the passage does not contain the answer; the only correct response "
        "is to say the answer is not stated)"
    )
    prompt = (
        "You are grading a model's answer to a question about a passage.\n\n"
        f"Passage: {r['context']}\n\n"
        f"Question: {r['question']}\n"
        f"Reference answer: {ref}\n"
        f"Model answer: {r['model_answer']}\n\n"
        "Rules: If the reference answer is NONE, the model answer is correct only if it says "
        "the passage does not give the answer. Otherwise the model answer is correct if it "
        "means the same as the reference answer, even if worded differently. "
        "A different or invented answer is incorrect.\n"
        "Reply with exactly one word: CORRECT or INCORRECT."
    )
    start = time.time()
    try:
        raw = ask(prompt)
    except Exception as error:
        out_f.close()
        print(f"\nFAILED at {r['item']}: {error}\nIs Ollama running? Rerun to resume.")
        raise SystemExit(1)
    secs = round(time.time() - start, 1)
    times.append(secs)
    verdict = parse(raw)
    writer.writerow({"item": r["item"], "judge_model": JUDGE, "judge_raw": raw,
                     "judge_verdict": verdict, "seconds": secs})
    out_f.flush()
    human = "CORRECT" if r["label"] == "correct" else "INCORRECT"
    flag = "" if human == verdict else "   <-- differs from you"
    print(f"[{n}/{len(rows)}] {r['item']} | you: {human} | judge: {verdict} | {secs}s{flag}", flush=True)

out_f.close()
if times:
    avg = sum(times) / len(times)
    print(f"\nThis run: {len(times)} judgments, average {avg:.1f}s each.")
    print(f"Estimate for all 400: about {avg * 400 / 60:.0f} minutes.")
else:
    print("Nothing new to run.")