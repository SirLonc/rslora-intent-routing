import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

from validate_route import model_identity, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_adapters(root, model_path, model, revision, config, epochs):
    grid = {}
    expected = set(product(config["support_sizes"], config["seeds"], (4, 8, 16)))
    for path in sorted((root / "rslora-training").glob("*/*/run.json"), reverse=True):
        record = read_json(path)
        key = record.get("shots_per_intent"), record.get("seed"), record.get("rank")
        if key not in expected or key in grid:
            continue
        if (
            record.get("method") != "rslora"
            or record.get("model") != model
            or record.get("model_revision") != revision
            or (revision is None and record.get("model_path") != str(model_path))
            or record.get("dataset") != config["dataset"]
            or record.get("dataset_revision") != config["dataset_revision"]
            or record.get("split_seed") != config["split_seed"]
            or record.get("validation_per_class") != config["validation_per_class"]
            or record.get("training", {}).get("epochs") != epochs
            or record.get("lora") != (config["lora"] | {"r": key[2], "use_rslora": True})
        ):
            continue
        adapter = path.parent / "adapter"
        if (
            (path.parent / "training_metrics.json").is_file()
            and (adapter / "adapter_config.json").is_file()
            and any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin"))
        ):
            grid[key] = path, record

    if missing := expected - grid.keys():
        combinations = ", ".join(f"{shots}/seed {seed}/r{rank}" for shots, seed, rank in sorted(missing))
        raise ValueError(f"Missing complete adapters with {epochs} epochs: {combinations}")

    shared_validation = next(iter(grid.values()))[1]["validation_ids"]
    for (shots, seed, _), (path, record) in grid.items():
        if (
            record["validation_ids"] != shared_validation
            or record["training_examples"] != grid[shots, seed, 4][1]["training_examples"]
        ):
            raise ValueError(f"Inconsistent validation or training examples in {path}")
    return grid


def completed_evaluation(parent, expected):
    for path in sorted(parent.glob("*/run.json"), reverse=True):
        metrics = path.parent / "metrics.json"
        if metrics.is_file() and (path.parent / "predictions.json").is_file():
            record = read_json(path)
            if all(record.get(key) == value for key, value in expected.items()):
                return path.parent, read_json(metrics), record.get("exact_test_matches", 0)
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained Banking77 grid and matching few-shot baselines.")
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--epochs", type=int, help="Training epochs to select (default: from configs/base.json)")
    parser.add_argument("--method", choices=("all", "rslora", "prompting"), default="all")
    parser.add_argument(
        "--include-hybrid", action="store_true",
        help="Also evaluate every adapter with its training examples in the prompt",
    )
    parser.add_argument("--dry-run", action="store_true", help="Check the grid and list work without running inference")
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    model_path = args.model_path.resolve()
    if not model_path.is_dir():
        parser.error(f"Model snapshot directory not found: {model_path}")
    config = read_json(project / "configs" / "base.json")
    epochs = args.epochs if args.epochs is not None else config["support_epochs"]
    model, revision, slug = model_identity(model_path)
    root = project / "results" / slug
    try:
        grid = find_adapters(root, model_path, model, revision, config, epochs)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    jobs = []
    hybrid_jobs = []
    for (shots, seed, rank), (path, record) in sorted(grid.items()):
        expected = {key: record[key] for key in (
            "model", "model_revision", "dataset", "dataset_revision", "validation_ids", "seed",
        )}
        if revision is None:
            expected["model_path"] = str(model_path)
        expected["split"] = args.split
        adapter = path.parent / "adapter"
        adapter_group = f"rslora-r{rank}-samples-per-intent-{shots}"
        adapter_identity = expected | {"adapter": str(adapter.resolve())}
        adapter_flags = ["--adapter", str(adapter)]
        if args.method in ("all", "rslora"):
            identity = adapter_identity | {"method": "rslora-eval"}
            jobs.append((adapter_group, shots, seed, rank, identity, adapter_flags))
        if rank == 4 and args.method in ("all", "prompting"):
            group = f"shots-per-intent-{shots}"
            identity = expected | {
                "method": "prompting",
                "shots_per_intent": shots,
                "demonstrations": record["training_examples"],
            }
            jobs.append((group, shots, seed, None, identity, ["--training-run", str(path)]))
        if args.include_hybrid:
            identity = adapter_identity | {
                "method": "rslora-few-shot",
                "shots_per_intent": shots,
                "demonstrations": record["training_examples"],
            }
            hybrid_jobs.append((
                f"{adapter_group}/with-demonstrations", shots, seed, rank, identity,
                [*adapter_flags, "--with-demonstrations"],
            ))
    jobs.extend(hybrid_jobs)

    summary = []
    for index, (group, shots, seed, rank, identity, flags) in enumerate(jobs, start=1):
        parent = root / group
        if args.split == "test":
            parent /= "test"
        result = completed_evaluation(parent, identity)
        status = "already complete" if result else "pending"
        print(f"[{index}/{len(jobs)}] {group}, seed={seed}: {status}", flush=True)
        if args.dry_run:
            continue
        if not result:
            subprocess.run([
                sys.executable, str(project / "validate_route.py"), str(model_path),
                "--split", args.split, *flags,
            ], check=True)
            result = completed_evaluation(parent, identity)
            if not result:
                raise RuntimeError(f"Evaluation finished without matching results in {parent}")
        directory, metrics, overlap = result
        summary.append({
            "method": identity["method"],
            "rank": rank,
            "examples_per_intent": shots,
            "seed": seed,
            "results": str(directory.relative_to(project)),
            "exact_test_matches": overlap,
            **metrics,
        })

    if not args.dry_run:
        methods = f"{args.method}-with-hybrid" if args.include_hybrid else args.method
        destination = root / f"grid-{args.split}-{methods}-{epochs}epochs.json"
        write_json(destination, {
            "model": model,
            "model_revision": revision,
            "split": args.split,
            "epochs": epochs,
            "runs": summary,
        })
        print(f"Grid results: {destination}")


if __name__ == "__main__":
    main()
