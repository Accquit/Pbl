import json
import os

combined = []
raw_dir = "dataset/raw"

for filename in os.listdir(raw_dir):
    if filename.endswith(".json"):
        with open(os.path.join(raw_dir, filename), "r", encoding="utf-8") as f:
            data = json.load(f)
            combined.extend(data)

os.makedirs("dataset/combined", exist_ok=True)

with open("dataset/combined/full_dataset.json", "w", encoding="utf-8") as f:
    json.dump(combined, f, ensure_ascii=False, indent=2)

print(f"Total samples: {len(combined)}")

texts = [d["text"].lower().strip() for d in combined]
duplicates = len(texts) - len(set(texts))
print(f"Duplicates found: {duplicates}")
