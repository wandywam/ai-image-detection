import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import datasets
from dataset import (DATA_DIR, CLEAN_INDICES, SEED, apply_modification)

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS = {"cnn": "Custom CNN", "resnet18": "Frozen ResNet18", "resnet18_finetuned": "Fine-tuned ResNet18"}

CLASS_NAMES = {
    0: "FAKE",
    1: "REAL"}


def load_test_samples():
    dataset = datasets.ImageFolder(root=f"{DATA_DIR}/test")

    with open(CLEAN_INDICES, "r") as file:
        indices = json.load(file)["test"]

    return [dataset.samples[i] for i in indices]


def load_predictions(model, condition):
    path = (RESULTS_DIR / f"{model}_{condition}_predictions.npz")

    with np.load(path) as data:
        return (data["labels"], data["predictions"], data["probabilities"])


def load_image(samples, index, condition="clean"):
    path, _ = samples[index]

    with Image.open(path) as image:
        image = image.convert("RGB")

    return apply_modification(image, condition)


def verify_alignment(samples, labels):
    expected = np.array([label for _, label in samples])

    if not np.array_equal(expected, labels):
        raise ValueError("Prediction labels do not match test samples.")


def save_figure(fig, filename):
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


def plot_prediction_examples(model, samples):
    labels, predictions, probabilities = (load_predictions(model, "clean"))
    verify_alignment(samples, labels)

    categories = {
        "True Positive": ((labels == 0) & (predictions == 0)),
        "True Negative": ((labels == 1) & (predictions == 1)),
        "False Positive": ((labels == 1) & (predictions == 0)),
        "False Negative": ((labels == 0) & (predictions == 1))}

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(4, 4, figsize=(10, 11))

    fig.suptitle(f"{MODELS[model]}: Clean Test Predictions", fontsize=15)

    for row, (category, mask) in enumerate(categories.items()):
        candidates = np.flatnonzero(mask)
        selected = rng.choice(candidates, size=min(4, len(candidates)), replace=False)

        for ax in axes[row]:
            ax.axis("off")

        for col, index in enumerate(selected):
            ax = axes[row, col]
            image = load_image(samples, index)
            ax.imshow(image, interpolation="nearest")

            actual = CLASS_NAMES[labels[index]]
            predicted = CLASS_NAMES[predictions[index]]
            fake_probability = probabilities[index]

            ax.set_title(
                f"{category}\n"
                f"Actual: {actual} | Pred: {predicted}\n"
                f"P(Fake): {fake_probability:.1%}",
                fontsize=9,
                color=("darkgreen" if labels[index] == predictions[index] else "darkred"))

    save_figure(fig, f"{model}_prediction_examples.png")


def plot_blur_failures(model, samples):
    labels, clean_pred, clean_prob = (load_predictions(model, "clean"))
    blur_labels, blur_pred, blur_prob = (load_predictions(model, "blur"))

    verify_alignment(samples, labels)
    verify_alignment(samples, blur_labels)

    mask = (
        (labels == 0)
        & (clean_pred == 0)
        & (blur_pred == 1))

    candidates = np.flatnonzero(mask)

    print(
        f"{MODELS[model]}: "
        f"{len(candidates)} fake images changed "
        "from correct to incorrect after blur")

    rng = np.random.default_rng(SEED)
    selected = rng.choice(candidates, size=min(5, len(candidates)), replace=False)

    if len(selected) == 0:
        return

    fig, axes = plt.subplots(
        2,
        len(selected),
        figsize=(12, 5),
        squeeze=False)

    fig.suptitle(
        f"{MODELS[model]}: Gaussian Blur Failures",
        fontsize=15)

    for col, index in enumerate(selected):
        clean_image = load_image(samples, index, "clean")

        blurred_image = load_image(samples, index, "blur")

        axes[0, col].imshow(clean_image, interpolation="nearest")

        axes[0, col].set_title(
            f"Clean: FAKE\n"
            f"P(Fake): {clean_prob[index]:.1%}",
            color="darkgreen",
            fontsize=10)

        axes[1, col].imshow(blurred_image, interpolation="nearest")

        axes[1, col].set_title(
            f"Blurred: REAL\n"
            f"P(Fake): {blur_prob[index]:.1%}",
            color="darkred",
            fontsize=10)

        axes[0, col].axis("off")
        axes[1, col].axis("off")

    save_figure(fig, f"{model}_blur_failures.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_test_samples()

    print("Test samples:", len(samples))

    for model in MODELS:
        plot_prediction_examples(model, samples)
        plot_blur_failures(model, samples)

    print("\n--- Error Analysis Complete ---")


if __name__ == "__main__":
    main()
