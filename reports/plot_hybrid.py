import argparse
from collections import defaultdict
from itertools import product
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
from plot_experiment import (
    BUDGETS, COLORS, GRID, INK, MARKERS, MUTED, PROJECT, RANKS, SEEDS,
    few_shot_chart, load_published_results, normalize, paired_intervals, paper_style, save_figure, plt,
)
from matplotlib.ticker import MultipleLocator


FEW_SHOT = "prompting"
ADAPTER = "rslora-eval"
HYBRID = "rslora-few-shot"
RUN_FILES = ("run.json", "metrics.json", "predictions.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def complete_runs(root):
    paths = defaultdict(list)
    for metadata in root.rglob("run.json"):
        directory = metadata.parent
        if all((directory / filename).is_file() for filename in RUN_FILES):
            paths[directory.name].append(directory)
    return paths


def locate_run(declared, directories):
    canonical = PROJECT / declared.replace("\\", "/")
    copies = sorted(directories[canonical.name], key=lambda path: (path != canonical, path))
    if not copies:
        raise FileNotFoundError(f"Missing artifacts for {canonical.name}")
    for copy in copies[1:]:
        if any((copy / filename).read_bytes() != (copies[0] / filename).read_bytes()
               for filename in RUN_FILES):
            raise ValueError(f"Conflicting copies of {canonical.name}")
    return copies[0]


def load_grid(summary_path):
    summary = read_json(summary_path)
    if summary["split"] != "test":
        raise ValueError("Expected a test summary")
    directories = complete_runs(PROJECT / "results")
    manifests, correctness, invalid, scores = {}, {}, {}, {}
    truth = None
    for row in summary["runs"]:
        key = (row["method"], row["examples_per_intent"], row["rank"], row["seed"])
        path = locate_run(row["results"], directories)
        meta = read_json(path / "run.json")
        metrics = read_json(path / "metrics.json")
        budget = meta.get("training_examples_per_intent", meta["shots_per_intent"])
        if key in manifests or key != (meta["method"], budget, meta.get("rank"), meta["seed"]):
            raise ValueError(f"Duplicate run or inconsistent metadata in {path}")
        if any(meta[field] != summary[field] for field in ("model", "model_revision", "split")):
            raise ValueError(f"Inconsistent test split or model in {path}")

        predictions = read_json(path / "predictions.json")
        rows = [(item["row_id"], item["text"], item["expected_intent"]) for item in predictions]
        if truth is None:
            truth = rows
        if rows != truth or len(rows) != row["count"] or [item[0] for item in rows] != list(range(len(rows))):
            raise ValueError(f"Inconsistent test rows in {path}")
        matches = np.array([
            item["predicted_intent"] == item["expected_intent"] for item in predictions
        ], dtype=float)
        invalid_count = sum(item["predicted_intent"] is None for item in predictions)
        if not np.isclose(matches.mean(), row["accuracy"]) or invalid_count != row["invalid_calls"]:
            raise ValueError(f"Metrics do not match predictions in {path}")
        if any(row[field] != metrics[field] for field in ("accuracy", "macro_f1", "count", "invalid_calls")):
            raise ValueError(f"Metrics do not match the summary in {path}")
        manifests[key] = meta
        correctness[key] = matches
        invalid[key] = invalid_count
        scores[key] = metrics

    grid = {(FEW_SHOT, b, None, s) for b, s in product(BUDGETS, SEEDS)}
    grid |= set(product((ADAPTER, HYBRID), BUDGETS, RANKS, SEEDS))
    if set(manifests) != grid:
        raise ValueError("The summary must contain the 63 planned evaluations")

    support_texts = set()
    for b, s in product(BUDGETS, SEEDS):
        baseline = manifests[FEW_SHOT, b, None, s]
        examples = baseline["demonstrations"]
        support_texts.update(normalize(example["text"]) for example in examples)
        for rank in RANKS:
            adapter = manifests[ADAPTER, b, rank, s]
            hybrid = manifests[HYBRID, b, rank, s]
            if (
                hybrid["demonstrations"] != examples
                or hybrid["adapter"] != adapter["adapter"]
                or hybrid["training_ids"] != adapter["training_ids"]
                or hybrid["training_ids"] != [example["row_id"] for example in examples]
            ):
                raise ValueError(f"Unpaired demonstrations or adapter at budget={b}, rank={rank}, seed={s}")

    labels = np.array([label for _, _, label in truth])
    clean = np.array([normalize(text) not in support_texts for _, text, _ in truth])
    return correctness, invalid, scores, labels, clean


def methods_chart(averages, output):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.35), sharey=True)
    fig.subplots_adjust(left=0.106, right=0.98, top=0.795, bottom=0.224, wspace=0.12)
    x = np.arange(len(BUDGETS))
    modes = (FEW_SHOT, ADAPTER, HYBRID)
    names = ("Few-shot", "rsLoRA", "rsLoRA + few-shot")
    for rank, ax in zip(RANKS, axes):
        for mode, name, color, marker, style in zip(modes, names, COLORS, MARKERS, ("-", "--", "-.")):
            line_rank = None if mode == FEW_SHOT else rank
            values = [averages[mode, budget, line_rank] for budget in BUDGETS]
            ax.plot(x, values, marker=marker, color=color, linestyle=style, lw=1.3, ms=4.5, label=name)
        ax.set(
            title=rf"$r={rank}$", xlim=(-0.17, 2.17), ylim=(68.0, 90.3),
            xticks=x, xticklabels=BUDGETS,
        )
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set(visible=True, color=INK, linewidth=0.65)
        ax.tick_params(direction="in", length=3.0, width=0.65, pad=4)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.supxlabel("Labeled examples per intent", y=0.102, fontsize=10.5)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.54, 0.98), ncols=3, frameon=False)
    fig.text(0.106, 0.03, "Means across three paired seeds on the same 3,080 Banking77 test queries.",
             color=MUTED, fontsize=8.5)
    save_figure(fig, output, "05_accuracy_by_method")


def main():
    parser = argparse.ArgumentParser(description="Compare rsLoRA with and without matched demonstrations.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--summary", type=Path)
    sources.add_argument("--published", action="store_true", help="Use the distributed benchmark data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.published:
        correctness, invalid, scores, labels, clean = load_published_results()
    else:
        filename = "grid-test-all-with-hybrid-3epochs.json"
        local_summary = PROJECT / "results" / "Qwen-Qwen3-4B-Instruct-2507" / filename
        fallback = PROJECT / "results" / filename
        summary_path = args.summary or (local_summary if local_summary.is_file() else fallback)
        correctness, invalid, scores, labels, clean = load_grid(summary_path)
    groups = sorted({key[:3] for key in correctness}, key=lambda group: (group[1], group[0], group[2] or 0))
    predictions = {group: np.stack([correctness[group + (seed,)] for seed in SEEDS]) for group in groups}
    averages = {group: values.mean() * 100 for group, values in predictions.items()}
    delta = {
        (b, r, comparison): predictions[HYBRID, b, r] - predictions[reference, b, reference_rank]
        for b, r in product(BUDGETS, RANKS)
        for comparison, reference, reference_rank in (("few-shot", FEW_SHOT, None), (ADAPTER, ADAPTER, r))
    }
    intervals = paired_intervals(delta, labels)

    paper_style()
    plotted = [bound for key, bound in intervals.items() if key[2] == "few-shot"]
    few_shot_chart(
        delta, intervals, args.output_dir,
        xlabel="Test accuracy gain over few-shot (pp)",
        xlim=(floor(min(bound[0] for bound in plotted) - 0.15), ceil(max(bound[1] for bound in plotted) + 0.15)),
        name="04_adapter_gain_with_matched_prompts",
    )
    methods_chart(averages, args.output_dir)
    print(json.dumps({
        "averages": [{
            "method": method, "budget": b, "rank": r, "accuracy_pct": averages[method, b, r],
            "macro_f1_pct": float(np.mean([scores[method, b, r, s]["macro_f1"] for s in SEEDS]) * 100),
            "invalid_calls": sum(invalid[method, b, r, s] for s in SEEDS),
        } for method, b, r in groups],
        "paired_deltas": [{
            "budget": b, "rank": r, "reference": comparison,
            "mean_pp": float(values.mean() * 100), "ci95_pp": intervals[b, r, comparison].tolist(),
            "seed_deltas_pp": (values.mean(axis=1) * 100).tolist(),
            "net_correct": int(values.sum()),
            "invalid_calls_avoided": sum(
                invalid[FEW_SHOT if comparison == "few-shot" else ADAPTER,
                        b, None if comparison == "few-shot" else r, s]
                - invalid[HYBRID, b, r, s] for s in SEEDS
            ),
        } for (b, r, comparison), values in delta.items()],
        "exact_overlap_rows": int((~clean).sum()),
        "max_delta_change_without_overlap_pp": 100 * max(
            abs(values[:, clean].mean() - values.mean()) for values in delta.values()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
