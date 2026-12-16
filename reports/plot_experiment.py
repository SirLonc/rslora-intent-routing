import argparse
from itertools import product
import json
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
BUDGETS = (1, 4, 8)
RANKS = (4, 8, 16)
SEEDS = (13, 42, 2026)
INK = "#171717"
MUTED = "#575757"
GRID = "#D9D9D9"
COLORS = ("#17679C", "#AD4C12", "#007B63")
MARKERS = ("o", "s", "^")
REFERENCE = "#333333"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text):
    return " ".join(text.casefold().split())


def load_published_results():
    """Load the compact release data without model weights or raw query text."""
    directory = Path(__file__).resolve().parent
    summary = read_json(directory / "benchmark_runs.json")
    with np.load(directory / "benchmark_predictions.npz", allow_pickle=False) as data:
        truth = data["expected_intent"]
        predictions = data["predicted_intent"]
        clean = ~data["support_overlap"]

    runs = summary["runs"]
    class_count = len(summary["intent_names"])
    if (
        predictions.shape != (len(runs), len(truth))
        or clean.shape != truth.shape
        or len(truth) != summary["test_examples"]
        or np.any((truth < 0) | (truth >= class_count))
        or np.any((predictions < -1) | (predictions >= class_count))
    ):
        raise ValueError("Unexpected shapes or label IDs in the published predictions")

    gold_counts = np.bincount(truth, minlength=class_count)
    scores, correctness, invalid = {}, {}, {}
    for row, predicted in zip(runs, predictions, strict=True):
        key = (row["method"], row["examples_per_intent"], row["rank"], row["seed"])
        correct = predicted == truth
        counts = np.bincount(predicted[predicted >= 0], minlength=class_count)
        true_positives = np.bincount(truth[correct], minlength=class_count)
        invalid_calls = int((predicted == -1).sum())
        macro_f1 = np.mean(2 * true_positives / (gold_counts + counts))
        if (
            key in scores
            or row["count"] != len(truth)
            or row["invalid_calls"] != invalid_calls
            or not np.isclose(row["accuracy"], correct.mean(), rtol=0, atol=1e-12)
            or not np.isclose(row["macro_f1"], macro_f1, rtol=0, atol=1e-12)
        ):
            raise ValueError(f"Published metrics are inconsistent for {key}")
        correctness[key] = correct.astype(float)
        invalid[key] = invalid_calls
        scores[key] = row
    expected = {("prompting", b, None, s) for b, s in product(BUDGETS, SEEDS)}
    expected |= set(product(("rslora-eval", "rslora-few-shot"), BUDGETS, RANKS, SEEDS))
    if set(scores) != expected:
        raise ValueError("The published results must contain all 63 test evaluations")
    return correctness, invalid, scores, truth, clean


def load_experiment(path):
    summary = read_json(path)
    training = {p.parent.name: read_json(p) for p in (path.parent / "rslora-training").glob("*/*/run.json")}
    runs = {}
    correctness = {}
    support = {}
    truth = None
    for run in summary["runs"]:
        key = (run["examples_per_intent"], run["rank"], run["seed"])
        directory = PROJECT / run["results"]
        manifest = read_json(directory / "run.json")
        predictions = read_json(directory / "predictions.json")
        rows = [(row["row_id"], row["text"], row["expected_intent"]) for row in predictions]
        if truth is None:
            truth = rows
        if key in runs or rows != truth:
            raise ValueError(f"Duplicate run or inconsistent test rows in {directory}")
        labels_correct = np.array([row["predicted_intent"] == row["expected_intent"] for row in predictions])
        if not np.isclose(labels_correct.mean(), run["accuracy"]):
            raise ValueError(f"Accuracy does not match predictions in {directory}")
        if run["rank"] is None:
            examples = manifest["demonstrations"]
        else:
            origin = PurePosixPath(manifest["adapter"]).parent.name
            examples = training[origin]["training_examples"]
        scope = (key[0], key[2])
        if support.setdefault(scope, examples) != examples:
            raise ValueError(f"Different support examples at budget and seed {scope}")
        runs[key] = run
        correctness[key] = labels_correct

    if set(runs) != set(product(BUDGETS, (None, *RANKS), SEEDS)):
        raise ValueError("The summary must contain the 36 planned evaluations.")
    labels = np.array([row[2] for row in truth])
    support_texts = {normalize(item["text"]) for examples in support.values() for item in examples}
    clean = np.array([normalize(text) not in support_texts for _, text, _ in truth])
    return runs, correctness, labels, clean


def paired_intervals(delta, labels):
    # Use the same resampled rows for every comparison and keep all three seeds fixed.
    rows_by_label = np.array([np.flatnonzero(labels == label) for label in np.unique(labels)])
    classes, rows_per_class = rows_by_label.shape
    rng = np.random.default_rng(42)
    means = np.stack([pair.mean(axis=0) for pair in delta.values()])
    resampled = []
    for _ in range(40):
        draw = rng.integers(rows_per_class, size=(250, classes, rows_per_class))
        indices = rows_by_label[np.arange(classes)[None, :, None], draw].reshape(250, -1)
        resampled.append(means[:, indices].mean(axis=2) * 100)
    bounds = np.percentile(np.concatenate(resampled, axis=1), [2.5, 97.5], axis=1).T
    return dict(zip(delta, bounds))


def figure(footer, rect):
    fig = plt.figure(figsize=(7.0, 3.35), facecolor="white")
    ax = fig.add_axes(rect, facecolor="white")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(visible=True, color=INK, linewidth=0.65)
    ax.tick_params(direction="in", length=3.0, width=0.65, pad=4)
    ax.set_axisbelow(True)
    fig.text(rect[0], 0.033, footer, color=MUTED, fontsize=8.5, va="bottom")
    return fig, ax


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=300)
    plt.close(fig)


def paper_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 10.5,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
    })


def rank_chart(accuracy, output):
    fig, ax = figure(
        "Banking77 test set (3,080 queries). Markers show means and whiskers show ranges across three seeds.",
        rect=(0.115, 0.235, 0.84, 0.615),
    )
    x = np.arange(len(RANKS))
    ax.set(
        xlim=(-0.15, 2.27), ylim=(67.1, 97.7), xticks=x, xticklabels=RANKS,
        xlabel=r"Adapter rank $r$", ylabel="Test accuracy (%)",
    )
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.axhline(95, ls=(0, (4, 3)), lw=0.85, color=REFERENCE)
    ax.text(2.21, 95.65, "95% target at 8 examples per intent", color=REFERENCE, fontsize=8.5, ha="right")

    styles = ("-", "--", "-.")
    labels = ("1 example per intent", "4 examples per intent", "8 examples per intent")
    for budget, label, color, marker, style in zip(BUDGETS, labels, COLORS, MARKERS, styles):
        values = np.array([accuracy[budget, r] for r in RANKS])
        avg = values.mean(axis=1)
        ax.errorbar(
            x, avg, yerr=[avg - values.min(axis=1), values.max(axis=1) - avg],
            fmt="none", ecolor=color, elinewidth=0.8, capsize=2, capthick=0.8, alpha=0.55,
        )
        ax.plot(x, avg, color=color, linestyle=style, lw=1.3, marker=marker, ms=4.7, label=label)
        for position, score in zip(x, avg):
            ax.annotate(
                f"{score:.2f}", (position, score), xytext=(7, 4),
                textcoords="offset points", color=color, fontsize=8.5,
            )
    fig.legend(loc="upper center", bbox_to_anchor=(0.53, 0.976), ncols=3, frameon=False)
    save_figure(fig, output, "01_accuracy_by_rank")


def few_shot_chart(
    delta, intervals, output, *,
    xlabel="Test accuracy difference (rsLoRA - few-shot, pp)",
    xlim=(-4.1, 1.1),
    name="02_rsLoRA_vs_few_shot",
):
    fig, ax = figure(
        "Bars show paired 95% bootstrap CIs with three seeds held fixed. Negative values favor few-shot.",
        rect=(0.132, 0.235, 0.77, 0.615),
    )
    centers = [6, 3, 0]
    ax.set(
        xlim=xlim, ylim=(-1.1, 7.25), yticks=centers, yticklabels=BUDGETS,
        xlabel=xlabel,
        ylabel="Examples per intent",
    )
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.axvline(0, color=REFERENCE, lw=0.85, ls=(0, (4, 3)))
    ax.axhline(1.5, color=GRID, lw=0.55)
    ax.axhline(4.5, color=GRID, lw=0.55)
    ax.text(1.025, 1.018, "Mean", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5)
    for center, budget in zip(centers, BUDGETS):
        for offset, rank, color, marker in zip((0.66, 0, -0.66), RANKS, COLORS, MARKERS):
            key = (budget, rank, "few-shot")
            average = delta[key].mean() * 100
            low, high = intervals[key]
            y = center + offset
            ax.errorbar(
                average, y, xerr=[[average - low], [high - average]],
                color=color, fmt=marker, ms=4.5, linewidth=1.05, capsize=2, capthick=0.8, zorder=3,
            )
            ax.text(1.025, y, f"{average:+.2f}", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=color, fontsize=8.5)
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", ms=5, label=rf"$r={rank}$")
        for rank, color, marker in zip(RANKS, COLORS, MARKERS)
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.976), ncols=3, frameon=False)
    save_figure(fig, output, name)


def hypothesis_chart(delta, intervals, accuracy, output):
    actual = accuracy[8, 16].mean()
    fig, ax = figure(
        rf"At 8 examples per intent, $r=16$ reached {actual:.2f}% accuracy (target $>95\%$).",
        rect=(0.22, 0.235, 0.735, 0.615),
    )
    ax.set(
        xlim=(-1.17, 5.53), ylim=(-0.53, 1.60), yticks=[1, 0],
        yticklabels=(r"$r=16$ vs. $r=4$", r"$r=16$ vs. $r=8$"),
        xlabel="Test accuracy gain (pp)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.axvline(0, color=REFERENCE, lw=0.85, ls=(0, (4, 3)))
    for y, rank, target in ((1, 4, 5), (0, 8, 2)):
        key = (8, 16, f"r{rank}")
        average = delta[key].mean() * 100
        low, high = intervals[key]
        mean_handle = ax.errorbar(
            average, y, xerr=[[average - low], [high - average]],
            fmt="o", color=COLORS[2], ms=4.8, lw=1.15, capsize=2.5, capthick=0.8,
        )
        seed_handle = ax.scatter(delta[key].mean(axis=1) * 100, [y - 0.18] * 3, s=13,
                                 edgecolors=COLORS[2], facecolors="white", linewidths=0.75)
        ax.annotate(f"{average:+.2f}", (average, y), xytext=(0, 8),
                    textcoords="offset points", ha="center", color=COLORS[2], fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7})
        target_handle = ax.scatter(target, y, marker="D", s=23, color=REFERENCE, zorder=3)
        ax.annotate(f"+{target}", (target, y), xytext=(0, 8),
                    textcoords="offset points", ha="center", color=REFERENCE, fontsize=9)
    fig.legend(
        handles=(mean_handle, seed_handle, target_handle),
        labels=("Mean and paired 95% CI", "Individual seed", "Prespecified threshold"),
        loc="upper center", bbox_to_anchor=(0.56, 0.976), ncols=3, frameon=False,
    )
    save_figure(fig, output, "03_rank_hypothesis")


def main():
    parser = argparse.ArgumentParser(description="Analyze and plot the Banking77 rsLoRA experiment.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--summary", type=Path, default=(
        PROJECT / "results" / "Qwen-Qwen3-4B-Instruct-2507" / "grid-test-all-3epochs.json"
    ))
    sources.add_argument("--published", action="store_true", help="Use the distributed benchmark data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.published:
        all_correctness, _, all_runs, labels, clean = load_published_results()
        runs = {key[1:]: row for key, row in all_runs.items() if key[0] != "rslora-few-shot"}
        correctness = {key[1:]: values for key, values in all_correctness.items()
                       if key[0] != "rslora-few-shot"}
    else:
        runs, correctness, labels, clean = load_experiment(args.summary)
    predictions = {
        (budget, rank): np.stack([correctness[budget, rank, seed] for seed in SEEDS]).astype(float)
        for budget, rank in product(BUDGETS, (None, *RANKS))
    }
    accuracy = {key: values.mean(axis=1) * 100 for key, values in predictions.items()}
    delta = {
        (budget, rank, "few-shot"): predictions[budget, rank] - predictions[budget, None]
        for budget, rank in product(BUDGETS, RANKS)
    }
    for rank in (4, 8):
        delta[8, 16, f"r{rank}"] = predictions[8, 16] - predictions[8, rank]
    intervals = paired_intervals(delta, labels)

    paper_style()
    rank_chart(accuracy, args.output_dir)
    few_shot_chart(delta, intervals, args.output_dir)
    hypothesis_chart(delta, intervals, accuracy, args.output_dir)

    summary = [{
        "examples_per_intent": budget,
        "rank": rank,
        "accuracy_pct": float(accuracy[budget, rank].mean()),
        "macro_f1_pct": 100 * float(np.mean([runs[budget, rank, seed]["macro_f1"] for seed in SEEDS])),
        "accuracy_per_seed_pct": accuracy[budget, rank].tolist(),
    } for budget, rank in predictions]
    print(json.dumps({
        "runs": summary,
        "paired_differences_pp": [{
            "comparison": key,
            "mean": float(values.mean() * 100),
            "ci95": intervals[key].tolist(),
            "by_seed": (values.mean(axis=1) * 100).tolist(),
        } for key, values in delta.items()],
        "overlap_count": int((~clean).sum()),
        "max_accuracy_change_without_overlap_pp": 100 * max(
            abs(values[:, clean].mean() - values.mean()) for values in predictions.values()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
