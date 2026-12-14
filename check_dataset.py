import hashlib
from collections import defaultdict
from PIL import Image
from tqdm import tqdm
from dataset import get_dataloaders


def hash_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        content = str(image.size).encode() + image.tobytes()
        return hashlib.sha256(content).hexdigest()


def check_duplicates():
    train, val, test = get_dataloaders()

    splits = {
        "train": train.dataset,
        "validation": val.dataset,
        "test": test.dataset}

    hashes = defaultdict(list) #dict hash table (default empty list)

    for name, dataset in splits.items():
        for i in tqdm(range(len(dataset)), desc=name):

            index = dataset.indices[i]
            path, label = dataset.dataset.samples[index]

            #if name == "test":
            #    path, label = dataset.samples[i]
            #else:
            #    index = dataset.indices[i]
            #    path, label = dataset.dataset.samples[index]

            digest = hash_image(path)
            hashes[digest].append((name, path, label))

    duplicate_groups = 0
    cross_split_groups = 0
    conflicting_labels = 0

    for entries in hashes.values():
        if len(entries) > 1:
            duplicate_groups += 1

            split_names = {entry[0] for entry in entries} #checking if img repeats in both sets
            labels = {entry[2] for entry in entries}

            if len(split_names) > 1:
                cross_split_groups += 1

            if len(labels) > 1:
                conflicting_labels += 1

    print("\n--- Dataset Verification ---")
    print("Unique images:",len(hashes))
    print("Duplicate groups:", duplicate_groups)
    print("Cross-split duplicate groups:", cross_split_groups)
    print("Conflicting label groups:", conflicting_labels)


if __name__ == "__main__":
    check_duplicates()
