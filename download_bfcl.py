from huggingface_hub import snapshot_download

dataset_path = snapshot_download(
    repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
    repo_type="dataset",
    local_dir="./data/BFCL"
)

print("Download completed!")
print("Dataset location:", dataset_path)