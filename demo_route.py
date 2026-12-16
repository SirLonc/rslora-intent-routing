import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_route_tool(intents):
    return {
        "type": "function",
        "function": {
            "name": "route",
            "description": "Route a banking request to its Banking77 intent.",
            "parameters": {
                "type": "object",
                "properties": {"intent": {"type": "string", "enum": intents}},
                "required": ["intent"],
            },
        },
    }


def route_reply(intent):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "route", "arguments": {"intent": intent}},
            }
        ],
    }


def build_messages(request, demonstrations=()):
    messages = [
        {
            "role": "system",
            "content": "Classify the banking request by calling route exactly once with the best matching intent.",
        },
    ]
    for text, intent in demonstrations:
        messages += [
            {"role": "user", "content": text},
            route_reply(intent),
        ]
    messages.append({"role": "user", "content": request})
    return messages


def load_base_model(model_path):
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
    )


def load_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    return load_base_model(model_path).eval(), tokenizer


def generate_response(model, tokenizer, messages, route_tool):
    inputs = tokenizer.apply_chat_template(
        messages,
        tools=[route_tool],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    # generate() returns the prompt followed by the model's new tokens.
    prompt_length = inputs["input_ids"].shape[-1]
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description="Try one Banking77 tool call with Qwen.")
    parser.add_argument("model_path", type=Path, help="Local Hugging Face model snapshot")
    parser.add_argument("--row", type=int, default=0, help="Index in the train split")
    parser.add_argument(
        "--one-shot-row", type=int, help="Train row to show as a labeled example before the request"
    )
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error(f"Model snapshot directory not found: {args.model_path}")
    if not torch.cuda.is_available():
        parser.error("This demo requires a CUDA-enabled PyTorch installation and GPU.")

    config_path = Path(__file__).resolve().parent / "configs" / "base.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    train = load_dataset(config["dataset"], revision=config["dataset_revision"], split="train")
    if not 0 <= args.row < len(train):
        parser.error(f"--row must be between 0 and {len(train) - 1}")
    example = train[args.row]
    intents = train.features["label"].names

    demonstrations = []
    if args.one_shot_row is not None:
        if not 0 <= args.one_shot_row < len(train):
            parser.error(f"--one-shot-row must be between 0 and {len(train) - 1}")
        if args.one_shot_row == args.row:
            parser.error("--one-shot-row must differ from --row")
        demonstration = train[args.one_shot_row]
        demonstration_intent = intents[demonstration["label"]]
        demonstrations.append((demonstration["text"], demonstration_intent))
        print(f"One-shot example (row {args.one_shot_row}): {demonstration['text']}")
        print(f"One-shot intent: {demonstration_intent}", flush=True)

    model, tokenizer = load_model(args.model_path)
    messages = build_messages(example["text"], demonstrations)
    raw_response = generate_response(model, tokenizer, messages, build_route_tool(intents))
    print(f"Request: {example['text']}")
    print(f"Expected intent: {intents[example['label']]}")
    print(f"Raw response:\n{raw_response}")


if __name__ == "__main__":
    main()
