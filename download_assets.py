import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    config_path = Path(__file__).resolve().parent / "configs" / "base.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_id = config["dataset"]
    print(f"Downloading dataset: {dataset_id}", flush=True)
    dataset_path = snapshot_download(
        repo_id=dataset_id,
        repo_type="dataset",
        revision=config["dataset_revision"],
    )
    print(f"Dataset snapshot: {dataset_path}")

    model_id = config["model"]
    print(f"Downloading model: {model_id}", flush=True)
    model_path = snapshot_download(repo_id=model_id, revision=config["model_revision"])
    print(f"Model snapshot: {model_path}")


if __name__ == "__main__":
    main()
