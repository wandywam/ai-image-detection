import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (roc_curve, ConfusionMatrixDisplay)


RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS = {"cnn": "Custom CNN", "resnet18": "Frozen ResNet18", "resnet18_finetuned": "Fine-tuned ResNet18"}
COLORS = {
    "cnn": "#4C78A8",
    "resnet18": "#F58518",
    "resnet18_finetuned": "#54A24B"}
CONDITIONS = ["clean", "jpeg", "blur"]
CONDITION_LABELS = {"clean": "Clean", "jpeg": "JPEG", "blur": "Gaussian Blur"}


def save_figure(fig, filename):
    if filename == "robustness_comparison.png":
        fig.tight_layout(rect=[0, 0, 1, 0.85])
    else:
        fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


def load_results():
    with open(RESULTS_DIR / "evaluation_results.json") as file:
        return json.load(file)


def plot_learning_curves():
    fig, axes = plt.subplots(3, 2, figsize=(11, 11))

    for row, (model, name) in enumerate(MODELS.items()):
        with open(RESULTS_DIR / f"{model}_history.json") as file:
            history = json.load(file)

        epochs = [h["epoch"] for h in history]
        train_acc = [h["train_accuracy"] * 100 for h in history]
        val_acc = [h["val_accuracy"] * 100 for h in history]
        train_loss = [h["train_loss"] for h in history]
        val_loss = [h["val_loss"] for h in history]

        best_index = np.argmax(val_acc)
        best_epoch = epochs[best_index]

        ax = axes[row, 0]
        ax.plot(epochs, train_acc, marker="o", label="Training")
        ax.plot(epochs, val_acc, marker="s", label="Validation")
        ax.axvline(best_epoch, linestyle="--", color="gray", alpha=0.6)
        ax.set_title(f"{name}: Accuracy")
        ax.set_xlabel("Epoch within training stage")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(epochs)
        ax.legend()
        ax.grid(alpha=0.2)
        ax = axes[row, 1]
        ax.plot(epochs, train_loss, marker="o", label="Training")
        ax.plot(epochs, val_loss, marker="s", label="Validation")
        ax.axvline(best_epoch, linestyle="--", color="gray", alpha=0.6)
        ax.set_title(f"{name}: Loss")
        ax.set_xlabel("Epoch within training stage")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_xticks(epochs)
        ax.legend()
        ax.grid(alpha=0.2)

    save_figure(fig, "learning_curves.png")


def plot_robustness(results):
    metrics = {"accuracy": "Accuracy", "f1": "F1 Score", "roc_auc": "ROC-AUC"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    x = np.arange(len(CONDITIONS))
    width = 0.25

    for ax, (metric, title) in zip(axes, metrics.items()):
        for i, (model, name) in enumerate(MODELS.items()):
            values = [results[model][condition][metric] for condition in CONDITIONS]

            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=name,
                color=COLORS[model])

            ax.bar_label(
                bars,
                fmt="%.3f",
                fontsize=7,
                padding=2)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["Clean", "JPEG", "Blur"])
        ax.set_ylim(0, 1.10)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", ncol=3) #key
    save_figure(fig, "robustness_comparison.png")


def plot_confusion_matrices(results):
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))

    for row, (model, name) in enumerate(MODELS.items()):
        for col, condition in enumerate(CONDITIONS):
            matrix = np.array(results[model][condition]["confusion_matrix"])


            display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["FAKE", "REAL"])
            display.plot(
                ax=axes[row, col],
                cmap="Blues",
                colorbar=False,
                values_format="d",
                im_kw={"vmin": 0, "vmax": 10000})

            axes[row, col].set_title(
                f"{name}\n"
                f"{CONDITION_LABELS[condition]}",
                fontsize=10)

    save_figure(fig, "confusion_matrices.png")


def plot_roc_curves():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, condition in zip(axes, CONDITIONS):
        for model, name in MODELS.items():
            path = (RESULTS_DIR / f"{model}_{condition}_predictions.npz")

            with np.load(path) as data:
                labels = (data["labels"] == 0).astype(int)
                probabilities = data["probabilities"]

            fpr, tpr, _ = roc_curve(labels, probabilities)

            auc = np.trapezoid(tpr, fpr)
            ax.plot(fpr, tpr, color=COLORS[model], label=f"{name} ({auc:.3f})")

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
        ax.set_title(CONDITION_LABELS[condition])
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.2)

    save_figure(fig, "roc_curves.png")


def plot_fake_recall(results):
    fig, ax = plt.subplots(figsize=(8, 5))

    for model, name in MODELS.items():
        values = [results[model][condition]["recall"] * 100 for condition in CONDITIONS]

        ax.plot(["Clean", "JPEG", "Blur"], values, marker="o", linewidth=2, color=COLORS[model], label=name)

        for i, value in enumerate(values):
            ax.annotate(
                f"{value:.1f}%",
                (i, value),
                xytext={"cnn": (0, 10), "resnet18": (0, -16), "resnet18_finetuned": (0, 10 if i == 2 else -16)}[model], #percents overlap in graph
                textcoords="offset points",
                ha="center",
                fontsize=9)

    ax.set_title("AI-Generated Image Detection Recall")
    ax.set_ylabel("Fake Image Recall (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(fig, "fake_recall.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()

    plot_learning_curves()
    plot_robustness(results)
    plot_confusion_matrices(results)
    plot_roc_curves()
    plot_fake_recall(results)

    print("\n--- Visualization Complete ---")


if __name__ == "__main__":
    main()
