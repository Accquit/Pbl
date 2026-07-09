import json
import random

with open("dataset/combined/full_dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

random.shuffle(data)

split = int(len(data) * 0.8)
train = data[:split]
test = data[split:]

with open("dataset/combined/train.json", "w", encoding="utf-8") as f:
    json.dump(train, f, ensure_ascii=False, indent=2)

with open("dataset/combined/test.json", "w", encoding="utf-8") as f:
    json.dump(test, f, ensure_ascii=False, indent=2)

print(f"Train: {len(train)} | Test: {len(test)}")
