import hashlib
import json
from pathlib import Path
from PIL import Image
from torchvision import datasets
from tqdm import tqdm


DATA_DIR = "data"
OUTPUT_FILE = "results/clean_indices.json"


def hash_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        content = str(image.size).encode() + image.tobytes()
        return hashlib.sha256(content).hexdigest()


def deduplicate():
    train_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/train")
    test_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/test")

    seen = set() #set for no dupes
    clean_train_indices = []
    clean_test_indices = []

    #test dataset remove dupes
    #remove FIRST so we dont train model to memorize img from og set
    for index, (path, label) in enumerate(tqdm(test_dataset.samples, desc="Cleaning test")):
        digest = hash_image(path)

        if digest not in seen:
            seen.add(digest)
            clean_test_indices.append(index)

    #training dataset remove dupes
    for index, (path, label) in enumerate(tqdm(train_dataset.samples, desc="Cleaning train")):
        digest = hash_image(path)

        if digest not in seen: #checking if seen hash before
            seen.add(digest)
            clean_train_indices.append(index)

    results = {
        "train": clean_train_indices,
        "test": clean_test_indices}

    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as file:
        json.dump(results, file)



    print("\n--- Deduplication Results ---")
    print("Original training:", len(train_dataset))
    print("Clean training:", len(clean_train_indices))
    print("Original testing:", len(test_dataset))
    print("Clean testing:", len(clean_test_indices))
    print("Total unique images:", len(seen))
    print("Removed duplicates:", len(train_dataset) + len(test_dataset) - len(seen))
    print("Saved indices to:", OUTPUT_FILE)


if __name__ == "__main__":
    deduplicate()
