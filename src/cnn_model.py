import torch
import torch.nn as nn

from config import CLASS_NAMES, IMG_SIZE


CONV_CHANNELS = (32, 64, 128)
DROPOUT = 0.5


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class PlantCNN(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES), dropout=DROPOUT):
        super().__init__()

        channels = (3,) + CONV_CHANNELS
        self.features = nn.Sequential(
            *[conv_block(channels[i], channels[i + 1])
              for i in range(len(CONV_CHANNELS))]
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(CONV_CHANNELS[-1], num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def model_settings(num_classes=len(CLASS_NAMES)):
    return {
        "num_classes": num_classes,
        "class_names": list(CLASS_NAMES),
        "img_size": list(IMG_SIZE),
        "conv_channels": list(CONV_CHANNELS),
        "dropout": DROPOUT,
    }


def build_model(settings=None):
    """Create a PlantCNN from saved settings (or the current defaults)."""
    if settings is None:
        settings = model_settings()
    return PlantCNN(
        num_classes=settings["num_classes"],
        dropout=settings["dropout"],
    )


if __name__ == "__main__":
    model = build_model()
    model.eval()

    dummy = torch.rand(4, 3, IMG_SIZE[0], IMG_SIZE[1])
    with torch.no_grad():
        logits = model(dummy)

    n_params = sum(p.numel() for p in model.parameters())

    print("Input shape:", tuple(dummy.shape))
    print("Output shape:", tuple(logits.shape))
    print("Trainable parameters:", f"{n_params:,}")
    print("Settings:", model_settings())