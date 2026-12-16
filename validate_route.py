import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from tempfile import mkdtemp

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

from demo_route import build_messages, build_route_tool, generate_response, load_model
from route_data import load_train, read_support_run, select_support, support_examples


TOOL_CALL = re.compile(
    r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*(?:<\|(?:im_end|endoftext)\|>\s*)?",
    re.DOTALL,
)


def parse_intent(response):
    match = TOOL_CALL.fullmatch(response)
    if match is None:
        return None
    try:
        payload = json.loads(match[1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("name") != "route":
        return None
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        return None
    intent = arguments.get("intent")
    return intent if isinstance(intent, str) else None


def model_identity(model_path):
    snapshot = model_path.resolve()
    repo_directory = snapshot.parent.parent.name
    if (
        snapshot.parent.name == "snapshots"
        and repo_directory.startswith("models--")
        and re.fullmatch(r"[0-9a-f]{40}", snapshot.name)
    ):
        model_id = repo_directory.removeprefix("models--").replace("--", "/", 1)
        model_slug = re.sub(r"[^A-Za-z0-9._-]", "-", model_id)[:80]
        return model_id, snapshot.name, model_slug

    # Two local model directories can have the same basename.
    path_hash = hashlib.sha256(str(snapshot).encode("utf-8")).hexdigest()[:8]
    model_slug = re.sub(r"[^A-Za-z0-9._-]", "-", snapshot.name)[:64]
    return snapshot.name, None, f"local-{model_slug}-{path_hash}"


def write_json(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def new_run_dir(parent, seed):
    started_at = datetime.now(timezone.utc)
    parent.mkdir(parents=True, exist_ok=True)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{timestamp}-seed-{seed}-", dir=parent)), started_at.isoformat()


def main():
    parser = argparse.ArgumentParser(description="Evaluate prompting or an rsLoRA adapter on Banking77.")
    parser.add_argument("model_path", type=Path, help="Local Hugging Face model snapshot")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--shots", type=int, help="Demonstrations per intent in each prompt (default: 0)")
    modes.add_argument("--few-shot-run", type=Path, help="Replay demonstrations from a prompting run.json")
    modes.add_argument("--adapter", type=Path, help="Adapter directory produced by train_rslora.py")
    modes.add_argument("--training-run", type=Path, help="Use training examples from this adapter run.json as demonstrations")
    parser.add_argument(
        "--with-demonstrations", action="store_true",
        help="With --adapter, also show its training examples in every prompt",
    )
    parser.add_argument("--seed", type=int, help="Seed for selecting demonstrations (default: 42)")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if args.shots is not None and args.shots < 0:
        parser.error("--shots must be nonnegative")
    if args.seed is not None and (args.few_shot_run or args.adapter or args.training_run):
        parser.error("The seed is read from the saved run when replaying its examples")
    if args.with_demonstrations and not args.adapter:
        parser.error("--with-demonstrations requires --adapter")
    if not args.model_path.is_dir():
        parser.error(f"Model snapshot directory not found: {args.model_path}")
    if not torch.cuda.is_available():
        parser.error("This validator requires a CUDA-enabled PyTorch installation and GPU.")

    config_path = Path(__file__).resolve().parent / "configs" / "base.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    train, intents, labels, validation_ids, pool_ids = load_train(config)
    model_id, model_revision, model_slug = model_identity(args.model_path)
    manifest = None
    try:
        if args.adapter and not (args.adapter / "adapter_config.json").is_file():
            parser.error(f"Adapter directory not found: {args.adapter}")
        if args.adapter or args.training_run:
            training_run = args.adapter.parent / "run.json" if args.adapter else args.training_run
            manifest, shot_ids = read_support_run(
                training_run, config, train, intents, validation_ids, pool_ids,
                method="rslora",
            )
            if (
                (manifest["model"], manifest["model_revision"]) != (model_id, model_revision)
                or (model_revision is None and manifest["model_path"] != str(args.model_path.resolve()))
            ):
                parser.error("The adapter was trained with a different base model snapshot")
        elif args.few_shot_run:
            manifest, shot_ids = read_support_run(
                args.few_shot_run, config, train, intents, validation_ids, pool_ids
            )
        else:
            shots = args.shots or 0
            seed = args.seed if args.seed is not None else 42
            shot_ids = select_support(pool_ids, labels, intents, shots, seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    if manifest is not None:
        shots, seed = manifest["shots_per_intent"], manifest["seed"]
    samples = support_examples(train, intents, shot_ids)
    prompt_samples = samples if not args.adapter or args.with_demonstrations else []
    demonstrations = [(item["text"], item["intent"]) for item in prompt_samples]
    evaluation_ids = validation_ids
    evaluation = train.select(validation_ids)
    exact_test_matches = 0
    if args.split == "test":
        evaluation = load_dataset(config["dataset"], revision=config["dataset_revision"], split="test")
        if evaluation.features["label"].names != intents:
            parser.error("The test split has a different intent mapping")
        evaluation_ids = range(len(evaluation))
        support_texts = {" ".join(item["text"].casefold().split()) for item in samples}
        exact_test_matches = sum(" ".join(text.casefold().split()) in support_texts for text in evaluation["text"])
        if exact_test_matches:
            print(f"Test rows with a normalized exact match in support: {exact_test_matches}", flush=True)

    runs_dir = config_path.parent.parent / "results" / model_slug
    if args.adapter:
        runs_dir /= f"rslora-r{manifest['rank']}-samples-per-intent-{shots}"
        method = "rslora-eval"
        if args.with_demonstrations:
            runs_dir /= "with-demonstrations"
            method = "rslora-few-shot"
    else:
        runs_dir /= f"shots-per-intent-{shots}"
        method = "prompting"
    if args.split == "test":
        runs_dir /= "test"
    run_dir, started_at = new_run_dir(runs_dir, seed)
    write_json(run_dir / "run.json", {
        "started_at": started_at,
        "method": method,
        "model": model_id,
        "model_revision": model_revision,
        "model_path": str(args.model_path.resolve()),
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "split": args.split,
        "source_split": "train" if args.split == "validation" else "test",
        "validation_per_class": config["validation_per_class"],
        "split_seed": config["split_seed"],
        "validation_ids": validation_ids,
        "shots_per_intent": shots if prompt_samples else 0,
        "shots_total": len(demonstrations),
        "seed": seed,
        "demonstrations": prompt_samples,
        "exact_test_matches": exact_test_matches,
        **({
            "rank": manifest["rank"],
            "adapter": str(args.adapter.resolve()),
            "training_examples_per_intent": shots,
            "training_ids": shot_ids,
        } if args.adapter else {}),
    })

    print(f"Results: {run_dir}", flush=True)
    print(
        f"{args.split.capitalize()}: {len(evaluation)} rows | Support per intent: {shots} "
        f"| Demonstrations in prompt: {len(demonstrations)}",
        flush=True,
    )
    print(f"Support row IDs (seed {seed}): {shot_ids}", flush=True)
    print("Loading model...", flush=True)
    model, tokenizer = load_model(args.model_path)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval()
    route_tool = build_route_tool(intents)
    allowed_intents = set(intents)

    predictions = []
    for evaluated, (row_id, example) in enumerate(zip(evaluation_ids, evaluation, strict=True), start=1):
        messages = build_messages(example["text"], demonstrations)
        response = generate_response(model, tokenizer, messages, route_tool)
        expected_intent = intents[example["label"]]
        parsed_intent = parse_intent(response)
        predicted_intent = parsed_intent if parsed_intent in allowed_intents else None
        predictions.append({
            "row_id": row_id,
            "text": example["text"],
            "expected_intent": expected_intent,
            "predicted_intent": predicted_intent,
            "correct": predicted_intent == expected_intent,
            "raw_output": response,
        })
        if evaluated % 25 == 0:
            print(f"Evaluated {evaluated}/{len(evaluation)}", flush=True)

    gold = [row["expected_intent"] for row in predictions]
    # An empty label represents an invalid call and is outside the Banking77 label set.
    predicted = [row["predicted_intent"] or "" for row in predictions]
    accuracy = accuracy_score(gold, predicted)
    macro_f1 = f1_score(gold, predicted, average="macro", labels=intents, zero_division=0)
    invalid_calls = predicted.count("")
    write_json(run_dir / "predictions.json", predictions)
    write_json(run_dir / "metrics.json", {
        "count": len(gold),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "invalid_calls": invalid_calls,
        "invalid_rate": invalid_calls / len(gold),
    })

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro-F1: {macro_f1:.2%}")
    print(f"Invalid calls: {invalid_calls}/{len(gold)}")


if __name__ == "__main__":
    main()
