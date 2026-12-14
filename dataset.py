import json
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
BATCH_SIZE = 64 #how many imgs process before update weights
SEED = 67
CLEAN_INDICES = "results/clean_indices.json"


def get_dataloaders(batch_size=BATCH_SIZE, image_size=32):
    #image to tensor and normalize here
    transform = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    #load data
    full_train = datasets.ImageFolder(root=f"{DATA_DIR}/train", transform=transform)
    full_test = datasets.ImageFolder(root=f"{DATA_DIR}/test", transform=transform)

    #clean set indices
    with open(CLEAN_INDICES, "r") as file:
        clean_indices = json.load(file)

    clean_train_indices = clean_indices["train"]
    clean_test_indices = clean_indices["test"]

    #labels for the cleaned training imgs
    clean_train_labels = [full_train.targets[i] for i in clean_train_indices]

    #split only cleaned set
    train_indices, val_indices = train_test_split(
        clean_train_indices,
        test_size=0.2,
        random_state=SEED,
        stratify=clean_train_labels)
    train_dataset = Subset(full_train, train_indices)
    val_dataset = Subset(full_train, val_indices)
    test_dataset = Subset(full_test, clean_test_indices)

    #loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True, #randomize order
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED))

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train, val, test = get_dataloaders()

    print("Training images:", len(train.dataset))
    print("Validation images:", len(val.dataset))
    print("Testing images:", len(test.dataset))
    print("Class mapping:", test.dataset.dataset.class_to_idx)

    images, labels = next(iter(train))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
