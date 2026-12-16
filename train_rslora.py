import argparse
import gc
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from demo_route import build_messages, build_route_tool, load_base_model, route_reply
from route_data import load_train, read_support_run, select_support, support_examples
from validate_route import model_identity, new_run_dir, write_json


def encode_example(tokenizer, route_tool, example, max_length):
    messages = build_messages(example["text"])
    prompt = tokenizer.apply_chat_template(
        messages, tools=[route_tool], tokenize=True, add_generation_prompt=True,
    )
    full = tokenizer.apply_chat_template(
        [*messages, route_reply(example["intent"])],
        tools=[route_tool], tokenize=True, add_generation_prompt=False,
    )
    if full[:len(prompt)] != prompt:
        raise ValueError(f"Train row {example['row_id']}: chat template token boundary differs")
    try:
        end = full.index(tokenizer.eos_token_id, len(prompt)) + 1
    except ValueError as exc:
        raise ValueError(f"Train row {example['row_id']}: assistant answer has no end token") from exc

    input_ids = full[:end]
    if len(input_ids) > max_length:
        raise ValueError(f"Train row {example['row_id']}: {len(input_ids)} tokens exceed {max_length}")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt) + input_ids[len(prompt):],
    }


def train_adapter(model_path, tokenizer, dataset, config, rank, seed, epochs, run_dir):
    lora = LoraConfig(**(config["lora"] | {"r": rank, "use_rslora": True}))
    set_seed(seed)
    base = load_base_model(model_path)
    base.config.use_cache = False
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_train_epochs=epochs,
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no",
        logging_first_step=True,
        logging_steps=10,
        report_to="none",
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
        processing_class=tokenizer,
    )
    outcome = trainer.train()
    model.save_pretrained(run_dir / "adapter")
    write_json(run_dir / "training_metrics.json", outcome.metrics)
    write_json(run_dir / "history.json", trainer.state.log_history)


def main():
    config_path = Path(__file__).resolve().parent / "configs" / "base.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Train the Banking77 rsLoRA rank and data grid.")
    parser.add_argument("model_path", type=Path, help="Local Hugging Face model snapshot")
    parser.add_argument("--ranks", nargs="+", type=int, choices=(4, 8, 16), default=[4, 8, 16])
    parser.add_argument("--shots", nargs="+", type=int, choices=(1, 4, 8), default=config["support_sizes"])
    parser.add_argument("--seeds", nargs="+", type=int, default=config["seeds"])
    parser.add_argument("--epochs", type=int, default=config["support_epochs"])
    parser.add_argument(
        "--few-shot-run", type=Path, action="append", default=[],
        help="Reuse the exact demonstrations in this prompting run.json. Can be repeated.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use a positive epoch count and seeds between 0 and 4294967295")
    if not args.model_path.is_dir():
        parser.error(f"Model snapshot directory not found: {args.model_path}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Training requires a CUDA GPU with BF16 support")

    train, intents, labels, validation_ids, pool_ids = load_train(config)
    model_id, model_revision, model_slug = model_identity(args.model_path)
    replay = {}
    try:
        for path in args.few_shot_run:
            manifest, row_ids = read_support_run(path, config, train, intents, validation_ids, pool_ids)
            key = manifest["shots_per_intent"], manifest["seed"]
            if key in replay or key[0] not in args.shots or key[1] not in args.seeds:
                parser.error(f"{path}: duplicate support run or shots/seed outside the requested grid")
            replay[key] = (row_ids, str(path.resolve()))
        support_grid = {}
        for shots in dict.fromkeys(args.shots):
            for seed in dict.fromkeys(args.seeds):
                support_grid[shots, seed] = replay.get((shots, seed)) or (
                    select_support(pool_ids, labels, intents, shots, seed), None
                )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    route_tool = build_route_tool(intents)
    ranks = list(dict.fromkeys(args.ranks))
    total = len(support_grid) * len(ranks)
    current = 0
    for (shots, seed), (row_ids, few_shot_run) in support_grid.items():
        samples = support_examples(train, intents, row_ids)
        dataset = Dataset.from_list([
            encode_example(tokenizer, route_tool, example, config["max_seq_length"])
            for example in samples
        ])
        for rank in ranks:
            current += 1
            parent = (
                config_path.parent.parent / "results" / model_slug / "rslora-training"
                / f"r{rank}-samples-per-intent-{shots}"
            )
            run_dir, started_at = new_run_dir(parent, seed)
            write_json(run_dir / "run.json", {
                "started_at": started_at,
                "method": "rslora",
                "model": model_id,
                "model_revision": model_revision,
                "model_path": str(args.model_path.resolve()),
                "dataset": config["dataset"],
                "dataset_revision": config["dataset_revision"],
                "validation_per_class": config["validation_per_class"],
                "split_seed": config["split_seed"],
                "validation_ids": validation_ids,
                "shots_per_intent": shots,
                "shots_total": len(samples),
                "seed": seed,
                "rank": rank,
                "lora": config["lora"] | {"r": rank, "use_rslora": True},
                "training_examples": samples,
                "few_shot_run": few_shot_run,
                "training": {
                    "epochs": args.epochs,
                    "batch_size": 1,
                    "gradient_accumulation_steps": config["gradient_accumulation_steps"],
                    "learning_rate": config["learning_rate"],
                    "weight_decay": config["weight_decay"],
                    "warmup_ratio": config["warmup_ratio"],
                    "max_seq_length": config["max_seq_length"],
                    "precision": "bf16",
                    "gradient_checkpointing": True,
                    "saved_checkpoint": "last",
                },
            })
            print(f"[{current}/{total}] r={rank} | examples/intent={shots} | seed={seed}", flush=True)
            print(f"Results: {run_dir}", flush=True)
            train_adapter(args.model_path, tokenizer, dataset, config, rank, seed, args.epochs, run_dir)
            print(f"Adapter: {run_dir / 'adapter'}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
