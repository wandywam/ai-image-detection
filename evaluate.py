import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)
from dataset import get_test_loader
from models import CustomCNN, build_resnet18
from train import get_device, set_seed
from dataset import SEED


MODEL_NAMES = ["cnn", "resnet18", "resnet18_finetuned"]
MODIFICATIONS = ["clean", "jpeg", "blur"]


def load_model(model_name, device):
    if model_name == "cnn":
        model = CustomCNN()
    else:
        model = build_resnet18(pretrained=False)

    checkpoint_path = f"models/{model_name}_best.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model = model.to(device)
    model.eval()

    return model


def evaluate(model, loader, device):
    all_labels = []
    all_predictions = []
    all_probabilities = []

    start = time.time()

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())

            #fake  = 0
            all_probabilities.extend(probabilities[:, 0].cpu().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_prob = np.array(all_probabilities)

    #fake into positive class for roc
    y_binary = (y_true == 0).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_binary, y_prob)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]
        ).tolist(),

        "samples": len(y_true),
        "duration": time.time() - start}

    predictions = {"labels": y_true, "predictions": y_pred, "probabilities": y_prob}

    return metrics, predictions


def run_evaluation(args):
    set_seed(SEED)
    device = get_device()

    print("Device:", device)
    Path("results").mkdir(exist_ok=True)

    selected_models = (MODEL_NAMES if args.model == "all" else [args.model])
    selected_modifications = (MODIFICATIONS if args.modification == "all" else [args.modification])
    results_path = Path("results/evaluation_results.json")

    if results_path.exists():
        with open(results_path, "r") as file:
            results = json.load(file)
    else:
        results = {}

    for model_name in selected_models:
        model = load_model(model_name, device)

        if model_name not in results:
            results[model_name] = {}

        for modification in selected_modifications:
            print(f"\nModel: {model_name}")
            print(f"Condition: {modification}")

            loader = get_test_loader(modification=modification, batch_size=args.batch_size)
            metrics, predictions = evaluate(model, loader, device)
            results[model_name][modification] = metrics

            print(f"Samples: {metrics['samples']}")
            print(f"Accuracy: {metrics['accuracy']:.2%}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            print(f"F1 score: {metrics['f1']:.4f}")
            print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
            print("Confusion matrix:")
            print(np.array(metrics["confusion_matrix"]))
            print(f"Duration: {metrics['duration']:.2f}s")

            #save each predictions
            np.savez_compressed(f"results/{model_name}_{modification}_predictions.npz", **predictions)
            with open(results_path, "w") as file:
                json.dump(results, file, indent=4)

    print("\n--- Evaluation Complete ---")
    print("Results saved to:", results_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES + ["all"], default="all")
    parser.add_argument("--modification", choices=MODIFICATIONS + ["all"], default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run_evaluation(args)
