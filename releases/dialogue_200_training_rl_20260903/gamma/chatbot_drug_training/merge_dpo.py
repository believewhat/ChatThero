import os
import json

input_dir = "dpo_data"
output_path = "dpo_data/merged.jsonl"

merged = []

for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith(".json"):
        continue

    fpath = os.path.join(input_dir, fname)
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            first_line = f.readline()
            f.seek(0)

            # Case 1: Proper JSON list
            if first_line.strip().startswith("["):
                data = json.load(f)
                for item in data:
                    if all(k in item for k in ["prompt", "chosen", "rejected"]):
                        merged.append(item)

            # Case 2: JSON lines format
            elif first_line.strip().startswith("{"):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if all(k in item for k in ["prompt", "chosen", "rejected"]):
                        merged.append(item)

            else:
                print(f"⚠️ Unknown format in {fname}, skipped.")

    except Exception as e:
        print(f"❌ Failed to read {fname}: {e}")

print(f"✅ Total merged: {len(merged)} samples")
with open(output_path, "w", encoding="utf-8") as out:
    for item in merged:
        json.dump(item, out, ensure_ascii=False)
        out.write("\n")
print(f"💾 Written to {output_path}")
