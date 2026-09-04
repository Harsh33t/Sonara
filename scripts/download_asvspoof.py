#!/usr/bin/env python3
"""Download ASVspoof 2019 parquet files from Hugging Face mirror."""

from huggingface_hub import hf_hub_download

from kavach.utils.paths import data_dir, load_dotenv

load_dotenv()
raw_dir = data_dir() / "raw" / "asvspoof2019_hf"
data_target = raw_dir / "data"
data_target.mkdir(parents=True, exist_ok=True)

repo_id = "Bisher/ASVspoof_2019_LA"
files = [
    "data/train-00000-of-00001.parquet",
    "data/validation-00000-of-00001.parquet",
]

for filename in files:
    dest = raw_dir / filename
    if dest.exists() and dest.stat().st_size > 100 * 1024 * 1024:
        print(f"Already downloaded: {dest} ({dest.stat().st_size / 1024**3:.2f} GB)")
        continue
    print(f"Downloading {filename} from {repo_id}...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(raw_dir),
    )
    print(f"Downloaded to: {downloaded}")

print("All ASVspoof parquet downloads complete!")
