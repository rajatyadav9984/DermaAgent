import sys
import torch
import torch.nn as nn
from torchvision import models

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

NUM_CLASSES = 7
NUM_SYMPTOMS = 10
SYMPTOM_FEATURES = 64

class MultimodalDermaModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_encoder = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        image_features = (
            self.image_encoder.fc.in_features
        )

        self.image_encoder.fc = nn.Identity()

        self.symptom_encoder = nn.Sequential(

            nn.Linear(
                NUM_SYMPTOMS,
                SYMPTOM_FEATURES
            ),

            nn.ReLU(),

            nn.Dropout(
                p=0.2
            )
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                image_features + SYMPTOM_FEATURES,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                p=0.3
            ),

            nn.Linear(
                128,
                NUM_CLASSES
            )
        )

    def forward(
        self,
        image,
        symptoms
    ):

        image_features = self.image_encoder(
            image
        )

        symptom_features = self.symptom_encoder(
            symptoms
        )

        fused_features = torch.cat(
            [
                image_features,
                symptom_features
            ],
            dim=1
        )

        output = self.classifier(
            fused_features
        )

        return output

if __name__ == "__main__":

    model = MultimodalDermaModel()

    print(model)

    dummy_images = torch.randn(
        4,
        3,
        224,
        224
    )

    dummy_symptoms = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
        ],
        dtype=torch.float32
    )

    output = model(
        dummy_images,
        dummy_symptoms
    )

    print("\nImage input shape:")
    print(dummy_images.shape)

    print("\nSymptom input shape:")
    print(dummy_symptoms.shape)

    print("\nModel output shape:")
    print(output.shape)
