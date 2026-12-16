import json
from pathlib import Path
import random

from datasets import load_dataset


def load_train(config):
    train = load_dataset(config["dataset"], revision=config["dataset_revision"], split="train")
    intents = train.features["label"].names
    labels = list(train["label"])
    rows_by_intent = [[] for _ in intents]
    for row_id, label in enumerate(labels):
        rows_by_intent[label].append(row_id)

    rng = random.Random(config["split_seed"])
    validation_ids = sorted(
        row_id
        for rows in rows_by_intent
        for row_id in rng.sample(rows, config["validation_per_class"])
    )
    texts = list(train["text"])
    validation_texts = {texts[row_id] for row_id in validation_ids}
    pool_ids = [row_id for row_id, text in enumerate(texts) if text not in validation_texts]
    return train, intents, labels, validation_ids, pool_ids


def select_support(pool_ids, labels, intents, shots, seed):
    shuffled = list(pool_ids)
    random.Random(seed).shuffle(shuffled)
    counts = [0] * len(intents)
    selected = []
    for row_id in shuffled:
        label = labels[row_id]
        if counts[label] < shots:
            selected.append(row_id)
            counts[label] += 1

    minimum = min(counts)
    if minimum < shots:
        limiting_intent = intents[counts.index(minimum)]
        raise ValueError(f"--shots must be at most {minimum} per intent (limited by {limiting_intent})")
    return selected


def support_examples(train, intents, row_ids):
    return [
        {"row_id": row_id, "text": row["text"], "intent": intents[row["label"]]}
        for row_id, row in zip(row_ids, train.select(row_ids), strict=True)
    ]


def read_support_run(path, config, train, intents, validation_ids, pool_ids, method="prompting"):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        record.get("dataset") != config["dataset"]
        or record.get("dataset_revision") != config["dataset_revision"]
        or record.get("validation_ids") != validation_ids
        or record.get("method", "prompting") != method
    ):
        raise ValueError(f"{path}: expected a {method} run for the same dataset and validation split")

    shots = record.get("shots_per_intent")
    seed = record.get("seed")
    examples = record.get("demonstrations" if method == "prompting" else "training_examples")
    if type(shots) is not int or shots < 0 or type(seed) is not int or not isinstance(examples, list):
        raise ValueError(f"{path}: missing per-intent shots, seed, or demonstration records")
    if any(not isinstance(item, dict) or type(item.get("row_id")) is not int for item in examples):
        raise ValueError(f"{path}: every demonstration must have an integer row_id")

    row_ids = [item["row_id"] for item in examples]
    unique_ids = set(row_ids)
    if len(unique_ids) != len(row_ids) or not unique_ids <= set(pool_ids):
        raise ValueError(f"{path}: demonstration IDs must be unique and belong to the training pool")
    current = support_examples(train, intents, row_ids)
    if current != examples:
        raise ValueError(f"{path}: demonstration text or labels differ from the current dataset")
    counts = {intent: 0 for intent in intents}
    for item in current:
        counts[item["intent"]] += 1
    if any(count != shots for count in counts.values()):
        raise ValueError(f"{path}: expected {shots} demonstrations for every intent")
    return record, row_ids
