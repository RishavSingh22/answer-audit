import csv
import json
import random
import urllib.request
from pathlib import Path

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
raw_path = Path("data") / "dev-v2.0.json"
raw_path.parent.mkdir(exist_ok=True)

if not raw_path.exists():
    print("Downloading SQuAD 2.0 dev set (about 4 MB)...")
    urllib.request.urlretrieve(URL, raw_path)

with raw_path.open(encoding="utf-8") as f:
    data = json.load(f)

items = []
for article in data["data"]:
    for para in article["paragraphs"]:
        context = para["context"]
        if len(context.split()) > 200:  # keep passages short so the small models run faster
            continue
        for qa in para["qas"]:
            golds = sorted({a["text"] for a in qa["answers"]})
            items.append(
                {
                    "qid": qa["id"],
                    "title": article["title"],
                    "context": context,
                    "question": qa["question"],
                    "gold_answers": " | ".join(golds),
                    "is_impossible": bool(qa["is_impossible"]),
                }
            )

answerable = [i for i in items if not i["is_impossible"]]
unanswerable = [i for i in items if i["is_impossible"]]
print(f"Usable questions: {len(answerable)} answerable, {len(unanswerable)} unanswerable")

random.seed(42)  # fixed seed, so anyone re-running this gets the same 100 questions
sample = random.sample(answerable, 50) + random.sample(unanswerable, 50)
random.shuffle(sample)

for n, item in enumerate(sample, start=1):
    item["sample_id"] = f"s{n:03d}"

columns = ["sample_id", "qid", "title", "question", "gold_answers", "is_impossible", "context"]
out = Path("data") / "squad_sample.csv"
with out.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(sample)

print(f"Saved {len(sample)} questions to: {out.resolve()}")
print("\nFirst two examples:")
for item in sample[:2]:
    print("-" * 60)
    print("Passage :", item["context"][:300], "...")
    print("Question:", item["question"])
    print("Gold    :", item["gold_answers"] or "(none, unanswerable)")