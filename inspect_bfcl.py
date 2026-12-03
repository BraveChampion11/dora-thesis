import json
from pathlib import Path

dataset_dir = Path("data/BFCL")

for file_path in sorted(dataset_dir.glob("BFCL_v3_*.json")):

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    try:
        data = json.loads(content)
        if isinstance(data, dict):
            data = [data]
    except json.JSONDecodeError:
        data = [
            json.loads(line)
            for line in content.splitlines()
            if line.strip()
        ]

    print(f"{file_path.name:45} {len(data):6} examples")