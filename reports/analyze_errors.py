"""Compare published few-shot and matched rsLoRA predictions on CPU."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "benchmark_runs.json").read_text())
    names = data["intent_names"]
    runs = data["runs"]
    with np.load(ROOT / "benchmark_predictions.npz") as archive:
        truth = archive["expected_intent"]
        predictions = archive["predicted_intent"]

    if predictions.shape != (len(runs), len(truth)):
        raise ValueError("Prediction dimensions disagree with the run or test count")
    groups = {}
    for run, pred in zip(runs, predictions):
        if not np.isclose(np.mean(pred == truth), run["accuracy"]):
            raise ValueError(f"Accuracy mismatch for {run}")
        if np.sum(pred == -1) != run["invalid_calls"]:
            raise ValueError(f"Invalid call count mismatch for {run}")
        if run["method"] == "prompting" or (
            run["method"] == "rslora-few-shot" and run["rank"] == 16
        ):
            key = run["examples_per_intent"], run["method"]
            group = groups.setdefault(key, {})
            if run["seed"] in group:
                raise ValueError(f"Duplicate seed for {key}")
            group[run["seed"]] = pred

    lines = [
        "[← Benchmark overview](../README.md) · [Run metrics](benchmark_runs.json) · [Analysis code](analyze_errors.py)",
        "",
        "# Paired error analysis at rank 16",
        "",
        "A **fix** turns a wrong few-shot prediction into a correct one. "
        "A **regression** turns a correct prediction into an error. "
        "Both methods see the same demonstrations in the same order.",
        "",
        "Each row pools 3,080 test queries across three matched seeds. "
        "The same query contributes once per seed. Invalid calls count as errors.",
        "",
        "| Examples per intent | Both correct | Fixes | Regressions | Both wrong | Net accuracy change |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    details = []
    for budget in (1, 4, 8):
        base = groups[budget, "prompting"]
        hybrid = groups[budget, "rslora-few-shot"]
        if base.keys() != hybrid.keys() or len(base) != 3:
            raise ValueError(f"Expected three matched seeds for budget {budget}")
        before = np.stack([base[s] for s in sorted(base)]) == truth
        pred = np.stack([hybrid[s] for s in sorted(base)])
        after = pred == truth
        fixed = ~before & after
        lost = before & ~after
        gain = 100 * (fixed.mean() - lost.mean())
        lines.append(
            f"| {budget} | {(before & after).sum():,} | {fixed.sum():,} | "
            f"{lost.sum():,} | {(~before & ~after).sum():,} | {gain:+.2f} pp |"
        )
        wrong = ~after & (pred != -1)
        pairs = Counter(zip(np.broadcast_to(truth, pred.shape)[wrong], pred[wrong]))
        details.extend([
            "", f"### {budget} example{'s' if budget != 1 else ''} per intent", "",
            f"**{wrong.sum():,}** wrong intents · "
            f"**{(pred == -1).sum()}** invalid calls", "",
            "| Expected intent | Predicted intent | Count |", "| --- | --- | ---: |",
        ])
        for (actual, guess), count in pairs.most_common(5):
            details.append(f"| `{names[actual]}` | `{names[guess]}` | {count} |")

    (ROOT / "error_analysis.md").write_text("\n".join(lines + [
        "", "## Five most common confusions per budget", "",
        "Counts refer to the combined model. Each pair is directional and excludes invalid calls.",
    ] + details) + "\n")


if __name__ == "__main__":
    main()
