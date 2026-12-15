import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from dataset import apply_modification
from evaluate import load_model
from train import get_device

MODEL_NAMES = ["cnn", "resnet18", "resnet18_finetuned"]
CLASS_NAMES = {0: "FAKE", 1: "REAL"}

def predict(args):
    device = get_device()
    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = load_model(args.model, device)
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])])

    with Image.open(image_path) as image:
        image = image.convert("RGB")

    image = apply_modification(image, args.modification)

    image_tensor = (transform(image).unsqueeze(0).to(device))

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(
            outputs, dim=1)[0]
        prediction = probabilities.argmax().item()

    fake_probability = probabilities[0].item()
    real_probability = probabilities[1].item()

    print("\n--- Image Prediction ---")
    print("Image:", image_path)
    print("Model:", args.model)
    print("Device:", device)
    print("Modification:", args.modification)
    print("Prediction:", CLASS_NAMES[prediction])
    print(f"P(Fake): {fake_probability:.2%}")
    print(f"P(Real): {real_probability:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to the image")
    parser.add_argument("--model", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--modification", choices=["clean", "jpeg", "blur"], default="clean")
    args = parser.parse_args()

    predict(args)
