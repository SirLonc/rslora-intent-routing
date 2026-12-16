# Few-shot prompting vs. rsLoRA on Banking77

[Results](#results) · [Error analysis](reports/error_analysis.md) · [Experimental design](#experimental-design) · [Reproduce](#reproduce) · [References](#references)

**Does an adapter help when the model already sees the same examples in its prompt?** Adding rsLoRA improved accuracy at four and eight examples per intent across every tested rank and seed. With one example, the effect depended on rank and seed.

![Test accuracy by method, label budget, and adapter rank](reports/05_accuracy_by_method.png)

This project compares few-shot prompting, rank-stabilized LoRA (rsLoRA), and their combination on [Banking77](https://huggingface.co/datasets/PolyAI/banking77) using [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

Given a bank customer query, the model must emit exactly one `route(intent)` call and select the correct intent from 77 allowed labels. A wrong intent or malformed call counts as an error.

## Results

At eight labeled examples per intent, adding rsLoRA to the **same few-shot prompt** raised test accuracy from **85.95% to 88.97%** (+3.02 percentage points, paired 95% CI +2.48 to +3.56). The combined model reached **88.86% macro-F1**.

| Labeled examples per intent | Few-shot | rsLoRA, `r=16` | rsLoRA + few-shot, `r=16` | Gain over few-shot |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **73.53%** | 71.47% | 73.13% | -0.40 pp |
| 4 | 81.49% | 81.07% | **85.42%** | +3.93 pp |
| 8 | 85.95% | 85.83% | **88.97%** | +3.02 pp |

Values are mean test accuracy across three seeds. The table reports `r=16` for both adapter conditions. Bold marks the highest mean in each row.

<details>
<summary><strong>How much did adapter rank matter?</strong></summary>

Increasing the rank from 4 to 16 with 8 examples per intent added only 0.40 pp to the combined method.

![Paired accuracy gain when adding rsLoRA to the same few-shot prompt](reports/04_adapter_gain_with_matched_prompts.png)

[Vector accuracy figure](reports/05_accuracy_by_method.pdf) · [Vector paired comparison](reports/04_adapter_gain_with_matched_prompts.pdf) · [Adapter-only rank figure](reports/01_accuracy_by_rank.pdf)

</details>

## Which predictions changed?

With eight examples per intent, the rank-16 adapter corrected 410 few-shot errors and turned 131 correct predictions into errors. That gives 279 additional correct calls across 9,240 query–seed pairs. With one example per intent, the adapter introduced more errors than it corrected (446 vs. 409).

At eight examples per intent, all 1,019 remaining errors were valid calls to the wrong intent. The most common mix-up was predicting `card_arrival` for `card_delivery_estimate` (29 times).

The [paired error analysis](reports/error_analysis.md) breaks down all three budgets and lists the most frequent intent confusions for the combined model.

## Experimental design

| Mode | Adaptation | Prompt at evaluation |
| --- | --- | --- |
| Few-shot | Frozen base model | Labeled demonstrations |
| rsLoRA | Adapter trained on the labeled examples | Query and tool schema |
| rsLoRA + few-shot | Same trained adapter | Identical demonstrations in the same order as few-shot |

The grid crosses **1, 4, and 8 examples per intent**, **ranks 4, 8, and 16**, and **seeds 13, 42, and 2026**. Within each budget and seed, every method uses the same labeled examples. The 27 adapters use BF16, three epochs, and fixed `lora_alpha=32`. Training loss is applied to the assistant's target tool call and end-of-turn token.

Training examples come from the official training split. We reserved 10 queries per intent for validation and evaluated all methods on the same 3,080 official test queries. The original adapter-only comparison and the later matched-prompt experiment together cover **63 evaluations**. Accuracy is the primary metric, with macro-F1 and invalid call counts as secondary metrics.

Paired 95% intervals use 10,000 stratified bootstrap samples of test queries with all three seeds held fixed. One test text matched a training example after normalization. Excluding it changed the paired accuracy gaps by less than 0.01 pp.

**Limitations.** The intervals describe test-query uncertainty with seeds held fixed. Overfitting could explain the lower one-example accuracy at rank 16, but testing that explanation would require training and validation curves.

## Reproduce

### Explore the results on CPU

The repository ships [run metrics and support row IDs](reports/benchmark_runs.json) and [compact per-query predictions](reports/benchmark_predictions.npz). The archive contains numeric intent IDs rather than utterance text. Matrix rows follow the order of `runs` in the JSON, and columns follow the official test row order. Prediction `-1` represents an invalid call. The figures can be regenerated without the original checkpoints.

```bash
git clone https://github.com/SirLonc/rslora-intent-routing.git
cd rslora-intent-routing
python3 -m venv .venv
source .venv/bin/activate

# Check all 63 runs and rebuild the error report
python -m pip install numpy
python reports/analyze_errors.py

# Optional figures
python -m pip install matplotlib
python reports/plot_experiment.py --published
python reports/plot_hybrid.py --published
```

<details>
<summary><strong>Train 27 adapters and run all evaluations on CUDA</strong></summary>

Use Python 3.11 or newer and a BF16-capable NVIDIA GPU. The commands below show a CUDA 12.6 build. Choose a [PyTorch CUDA build](https://pytorch.org/get-started/previous-versions/) that matches the installed driver.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python download_assets.py
```

Set `MODEL_PATH` to the local snapshot path printed by `download_assets.py`. The [experiment config](configs/base.json) pins the Qwen checkpoint used in the reported runs.

```bash
export MODEL_PATH="/path/to/local/qwen-snapshot"

# Check the tool-call format on one example
python demo_route.py "$MODEL_PATH"

# Train the full grid
python train_rslora.py "$MODEL_PATH" --epochs 3

# Check the checkpoints, then evaluate all three modes on test
python evaluate_grid.py "$MODEL_PATH" --epochs 3 --split test --include-hybrid --dry-run
python evaluate_grid.py "$MODEL_PATH" --epochs 3 --split test --include-hybrid
```

Training and evaluation write run manifests, predictions, metrics, and adapters under `results/`. Evaluation reuses matching completed results when restarted.

</details>

## Repository guide

| Task | Files |
| --- | --- |
| Configure the experiment | [Grid and hyperparameters](configs/base.json) |
| Prepare data | [Download assets](download_assets.py) · [Splits and prompts](route_data.py) |
| Inspect routing | [Demo](demo_route.py) · [Validation](validate_route.py) |
| Run experiments | [Training](train_rslora.py) · [Evaluation](evaluate_grid.py) |
| Analyze results | [Errors](reports/analyze_errors.py) · [Rank comparison](reports/plot_experiment.py) · [Matched prompts](reports/plot_hybrid.py) |

## References

- Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807) · [Banking77 dataset card (CC BY 4.0)](https://huggingface.co/datasets/PolyAI/banking77)
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732)
- Qwen Team, [Qwen3-4B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

