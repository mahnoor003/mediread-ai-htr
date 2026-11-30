import json
from collections import Counter

file_path = "training_data.json"

label_counter = Counter()
total_samples = 0

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

    for item in data:
        total_samples += 1

        # 🔥 try common possible keys safely
        label = (
            item.get("label")
            or item.get("Label")
            or item.get("text")
            or item.get("word")
        )

        if label:
            label_counter[label] += 1

print("\n✅ Total Samples:", total_samples)
print("✅ Total Unique Labels:", len(label_counter))

print("\n📊 Label Frequencies:\n")
for label, count in label_counter.items():
    print(f"{label}: {count}")