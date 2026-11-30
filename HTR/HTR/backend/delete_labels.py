import os
import json

# Make sure this path matches your backend structure
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')   # adjust if needed

def delete_samples_by_label(target_label="200mg"):
    path = os.path.join(DATA_DIR, 'training_data.json')

    if not os.path.exists(path):
        print("❌ training_data.json not found")
        return

    with open(path, 'r') as f:
        data = json.load(f)

    original_count = len(data)

    # Remove samples with matching label
    filtered_data = [
        s for s in data
        if (s.get('label') or s.get('text')) != target_label
    ]

    removed_count = original_count - len(filtered_data)

    with open(path, 'w') as f:
        json.dump(filtered_data, f, indent=2)

    print(f"✅ Removed {removed_count} samples with label '{target_label}'")


# 🔥 Run directly
if __name__ == "__main__":
    delete_samples_by_label("panadol 120mg 2x daily")