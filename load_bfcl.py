import json
from pathlib import Path

def load_bfcl(category="simple"):
    file_path = Path("data/BFCL") / f"BFCL_v3_{category}.json"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path.resolve()}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    return data


if __name__ == "__main__":
    dataset = load_bfcl("simple")

    print("Total examples:", len(dataset))
    print(json.dumps(dataset[0], indent=4))