"""Generate final-report comparison figures and verified qualitative examples.

This script reads saved evaluation JSON and trained checkpoints only. It does not
train or modify any model. Run from the repository root with:

    MPLCONFIGDIR=/tmp/mpl-cache python final_report_figures/make_final_report_assets.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final_report_figures"
sys.path.insert(0, str(ROOT))

from data.dataset import ScrambleDataset, collate, decode, load_anagrams, read_words
from eval import load_model


MODELS = ["baseline", "orth", "perm", "full"]
LABELS = {
    "baseline": "Baseline",
    "orth": "Orthographic (H1)",
    "perm": "Permutation (H2)",
    "full": "Combined (H3)",
}
MODEL_COLORS = {
    "baseline": "#4C78A8",
    "orth": "#F58518",
    "perm": "#54A24B",
    "full": "#B279A2",
}
FAILURE_COLORS = ["#4C78A8", "#72B7B2", "#F2CF5B", "#E45756"]
FAILURE_LABELS = [
    "Exact match",
    "Alternative valid anagram",
    "Incorrect ordering",
    "Incorrect character multiset",
]


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def load_results() -> dict:
    return {
        name: json.loads((ROOT / "results" / name / "eval.json").read_text())
        for name in MODELS
    }


def failure_parts(metrics: dict) -> np.ndarray:
    """Return mutually exclusive outcome probabilities in documented order."""
    exact = metrics["exact"]
    alternative = metrics["any_valid"] - metrics["exact"]
    wrong_order = metrics["perm_valid"] - metrics["any_valid"]
    wrong_multiset = 1.0 - metrics["perm_valid"]
    parts = np.array([exact, alternative, wrong_order, wrong_multiset])
    if np.any(parts < -1e-10) or not np.isclose(parts.sum(), 1.0, atol=1e-10):
        raise ValueError(f"Invalid failure decomposition: {metrics} -> {parts}")
    return np.maximum(parts, 0.0)


def plot_failure_modes(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), sharex=True)
    panels = [("test", "Real words"), ("nonwords_test", "Nonwords")]
    y = np.arange(len(MODELS))
    for ax, (split, title) in zip(axes, panels):
        left = np.zeros(len(MODELS))
        values = np.vstack([failure_parts(results[m][split]["all"]) for m in MODELS])
        for j, (category, color) in enumerate(zip(FAILURE_LABELS, FAILURE_COLORS)):
            widths = 100 * values[:, j]
            bars = ax.barh(y, widths, left=left, color=color, height=0.62, label=category)
            for bar, width in zip(bars, widths):
                if width >= 5.0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{width:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="black",
                    )
            left += widths
        if not np.allclose(left, 100.0, atol=1e-8):
            raise AssertionError(f"Failure categories do not sum to 100% for {split}")
        ax.set_title(title)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of predictions (%)")
        ax.set_yticks(y, [LABELS[m] for m in MODELS])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
    )
    fig.subplots_adjust(top=0.78, bottom=0.18, left=0.17, right=0.98, wspace=0.25)
    fig.savefig(OUT / "results_failure_modes_comparison.png", dpi=400)
    plt.close(fig)


def plot_by_length(results: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.1), sharex=True, sharey="row")
    panels = [
        ("test", "exact", "Real words: exact match"),
        ("nonwords_test", "exact", "Nonwords: exact match"),
        ("test", "char_acc", "Real words: character accuracy"),
        ("nonwords_test", "char_acc", "Nonwords: character accuracy"),
    ]
    lengths = list(range(3, 11))
    for ax, (split, metric, title) in zip(axes.flat, panels):
        for model in MODELS:
            vals = [100 * results[model][split][str(length)][metric] for length in lengths]
            ax.plot(
                lengths,
                vals,
                marker="o",
                markersize=4,
                linewidth=1.7,
                color=MODEL_COLORS[model],
                label=LABELS[model],
            )
        ax.set_title(title)
        ax.set_xticks(lengths)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="both")
    for ax in axes[-1]:
        ax.set_xlabel("Word length (characters)")
    for ax in axes[0]:
        ax.set_ylim(0, 80)
    for ax in axes[1]:
        ax.set_ylim(20, 90)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
    )
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.08, right=0.98, hspace=0.28, wspace=0.16)
    fig.savefig(OUT / "results_by_length_comparison.png", dpi=400)
    plt.close(fig)


def plot_generalization_gap(results: dict) -> None:
    train = np.array([100 * results[m]["train_sub"]["all"]["exact"] for m in MODELS])
    test = np.array([100 * results[m]["test"]["all"]["exact"] for m in MODELS])
    gaps = train - test
    x = np.arange(len(MODELS))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    b1 = ax.bar(x - width / 2, train, width, color="#4C78A8", label="Training subset")
    b2 = ax.bar(x + width / 2, test, width, color="#F58518", label="Held-out test")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{bar.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    for i, gap in enumerate(gaps):
        ax.text(i, max(train[i], test[i]) + 7.0, f"gap: {gap:.1f} pp", ha="center", fontsize=8)
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.set_ylabel("Exact-match accuracy (%)")
    ax.set_ylim(0, 78)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(bottom=0.19, left=0.11, right=0.98, top=0.95)
    fig.savefig(OUT / "results_generalization_gap.png", dpi=400)
    plt.close(fig)


@torch.no_grad()
def predict_all(models: dict, words: list[str], device: torch.device) -> list[dict]:
    """Predict one fixed seed-123 scramble per word with every saved checkpoint."""
    dataset = ScrambleDataset(words, train=False, seed=123)
    loader = DataLoader(dataset, batch_size=512, shuffle=False, collate_fn=collate)
    rows: list[dict] = []
    offset = 0
    for batch in loader:
        src = batch["src"].to(device)
        decoded_inputs = [decode(x) for x in batch["src"]]
        batch_rows = [
            {"target": word, "input": inp, "length": len(word), "predictions": {}}
            for word, inp in zip(batch["words"], decoded_inputs)
        ]
        for name, model in models.items():
            predictions = model.generate(src).cpu()
            for row, ids in zip(batch_rows, predictions):
                row["predictions"][name] = decode(ids)
        rows.extend(batch_rows)
        offset += len(batch_rows)
    return rows


def classify(prediction: str, target: str, inp: str, valid: set[str]) -> str:
    if prediction == target:
        return "exact"
    if prediction in valid:
        return "alternative_valid"
    if sorted(prediction) == sorted(inp):
        return "incorrect_order"
    return "incorrect_multiset"


def select_examples(real_rows: list[dict], nonword_rows: list[dict], anagrams: dict) -> list[dict]:
    """Select diverse, deterministic examples without hardcoding predictions."""
    for row in real_rows:
        valid = {row["target"], *anagrams.get(row["target"], [])}
        row["classes"] = {
            m: classify(row["predictions"][m], row["target"], row["input"], valid) for m in MODELS
        }
        row["split"] = "Real"
    for row in nonword_rows:
        valid = {row["target"]}
        row["classes"] = {
            m: classify(row["predictions"][m], row["target"], row["input"], valid) for m in MODELS
        }
        row["split"] = "Nonword"

    pools = real_rows + nonword_rows
    rules = [
        lambda r: r["classes"]["orth"] == "exact" and r["classes"]["baseline"] != "exact",
        lambda r: r["classes"]["baseline"] == "exact" and r["classes"]["orth"] != "exact",
        lambda r: r["classes"]["perm"] == "exact" and r["classes"]["baseline"] != "exact",
        lambda r: r["classes"]["full"] == "exact" and r["classes"]["baseline"] != "exact",
        lambda r: "alternative_valid" in r["classes"].values(),
        lambda r: r["split"] == "Nonword" and len(set(r["classes"].values())) > 1,
    ]
    chosen: list[dict] = []
    used_targets: set[str] = set()
    for rule in rules:
        candidates = [r for r in pools if rule(r) and r["target"] not in used_targets]
        if not candidates:
            continue
        # Prefer mid/long examples and disagreement among models.
        candidates.sort(
            key=lambda r: (len(set(r["predictions"].values())), r["length"], r["target"]), reverse=True
        )
        row = candidates[0]
        chosen.append(row)
        used_targets.add(row["target"])
    return chosen[:6]


def make_qualitative_examples() -> None:
    device = torch.device("cpu")
    models = {}
    checkpoint_epochs = {}
    for name in MODELS:
        model, checkpoint = load_model(ROOT / "results" / name / "best.pt", device)
        model.eval()
        models[name] = model
        checkpoint_epochs[name] = checkpoint["epoch"]

    # All held-out real words plus a fixed 5,000-word nonword subset are ample
    # for finding diverse verified examples while keeping this script quick.
    real_rows = predict_all(models, read_words("test"), device)
    nonword_rows = predict_all(models, read_words("nonwords_test")[:5000], device)
    examples = select_examples(real_rows, nonword_rows, load_anagrams())
    payload = {
        "evaluation_scramble_seed": 123,
        "checkpoint_epochs": checkpoint_epochs,
        "selection_note": "Examples selected algorithmically from identical seed-123 inputs; predictions are unedited.",
        "examples": examples,
    }
    (OUT / "qualitative_examples.json").write_text(json.dumps(payload, indent=2))


def write_verified_summary(results: dict) -> None:
    summary = {}
    for model in MODELS:
        summary[model] = {}
        for split in ("train_sub", "test", "nonwords_test"):
            metrics = results[model][split]["all"]
            summary[model][split] = {
                **metrics,
                "failure_percent": dict(
                    zip(FAILURE_LABELS, (100 * failure_parts(metrics)).tolist())
                ),
            }
        summary[model]["generalization_gap_pp"] = 100 * (
            results[model]["train_sub"]["all"]["exact"]
            - results[model]["test"]["all"]["exact"]
        )
    (OUT / "verified_comparative_metrics.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    set_style()
    results = load_results()
    plot_failure_modes(results)
    plot_by_length(results)
    plot_generalization_gap(results)
    write_verified_summary(results)
    make_qualitative_examples()
    print(f"Wrote final-report assets to {OUT}")


if __name__ == "__main__":
    main()
