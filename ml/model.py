import sys
import torch
import torch.nn as nn
from torchvision import models

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

NUM_CLASSES = 7

def create_model():
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    num_features = model.fc.in_features

    model.fc = nn.Linear(
        num_features,
        NUM_CLASSES
    )

    return model

if __name__ == "__main__":

    model = create_model()

    print(model)

    dummy_input = torch.randn(
        8, 3, 224, 224
    )

    output = model(dummy_input)

    print("\nInput shape:")
    print(dummy_input.shape)

    print("\nOutput shape:")
    print(output.shape)
