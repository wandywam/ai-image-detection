import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            #cov block 1
            #extract feats --> normalize --> relu --> maxpool
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            #cov block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            #cov block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2))

        #feat map
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2))

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_resnet18(pretrained=True):
    weights = (models.ResNet18_Weights.DEFAULT if pretrained else None)

    model = models.resnet18(weights=weights)

    #freeze pre parameters (imagenet)
    for param in model.parameters():
        param.requires_grad = False

    #replace og classifier with new
    model.fc = nn.Linear(model.fc.in_features, 2)

    return model

def build_finetuned_resnet18():
    model = build_resnet18(pretrained=False)

    model.load_state_dict(torch.load("models/resnet18_best.pth", map_location="cpu", weights_only=True))

    #unfreezing last block
    for param in model.layer4.parameters():
        param.requires_grad = True

    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    cnn = CustomCNN()
    resnet = build_resnet18(pretrained=False)

    x = torch.randn(64, 3, 32, 32)

    cnn.eval()
    resnet.eval()

    with torch.no_grad():
        print("Input shape:", x.shape)

        print("CNN output:", cnn(x).shape)
        print("CNN trainable parameters:", count_parameters(cnn))

        print("ResNet18 output:",resnet(x).shape)
        print("ResNet18 trainable parameters:", count_parameters(resnet))
