import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataset import get_dataloaders, SEED
from models import (CustomCNN, build_resnet18, build_finetuned_resnet18,count_parameters)

def set_seed(seed): #get same seed (dataset.py)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    #ptorch docs: cuda for nvidia & mps for mac
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu") #docs: cpu is default


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    if hasattr(model, "fc"):
        model.eval()
    #training for classifier
        model.fc.train()

    #training for layer4 if it unfrozen
        if any(p.requires_grad for p in model.layer4.parameters()):
            model.layer4.train()

    total_loss = 0
    correct = 0
    total = 0
    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad() #clear prev grads; PUT BEFORE
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (predictions == labels).sum().item() #prediction vs lables
        total += labels.size(0)

        progress.set_postfix(loss=f"{total_loss / total:.4f}", accuracy=f"{100 * correct / total:.2f}%")

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)
            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train(args):
    set_seed(SEED)
    device = get_device()

    print("Device:", device)
    print("Random seed:", SEED)

    train_loader, val_loader, _ = get_dataloaders(batch_size=args.batch_size)

    if args.model == "cnn":
        model = CustomCNN()
    elif args.model == "resnet18":
        model = build_resnet18(pretrained=True)
    else:
        model = build_finetuned_resnet18()

    model = model.to(device)

    print("Model:", args.model)
    print("Trainable parameters:", count_parameters(model))

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    best_accuracy = -1
    history = []
    checkpoint_path = f"models/{args.model}_best.pth"
    history_path = f"results/{args.model}_history.json"

    training_start = time.time() #time start

    for epoch in range(1, args.epochs + 1):
        start = time.time()

        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = validate(model, val_loader, criterion, device)

        duration = time.time() - start

        print(f"Train loss: {train_loss:.4f}")
        print(f"Train accuracy: {train_accuracy:.2%}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy:.2%}")
        print(f"Epoch duration: {duration:.2f} seconds")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "duration": duration})

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy #ONLY saving highest accuracy

            torch.save(model.state_dict(), checkpoint_path)

            print("Saved best model:", checkpoint_path)

        with open(history_path, "w") as file:
            json.dump(history, file, indent=4)

    print("\n--- Training Complete ---")
    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Total training time: {time.time() - training_start:.2f} seconds")
    print("Model saved to:", checkpoint_path)
    print("History saved to:", history_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    #so can change my way settings easier thru terminal

    parser.add_argument("--model", choices=["cnn", "resnet18", "resnet18_finetuned"], default="cnn")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    train(args)
