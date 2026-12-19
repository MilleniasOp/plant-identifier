import numpy as np
import pandas as pd
import torch

from config import ROOT, MODEL_DIR, SPLIT_DIR, CLASS_NAMES
from preprocessing import preprocess_image
from cnn_model import build_model


CHECKPOINT_PATH = MODEL_DIR / "cnn_model.pth"

# Loaded once on first use and reused for later calls.
_model = None
_device = torch.device("cpu")


def load_model(checkpoint_path=CHECKPOINT_PATH):
    """Rebuild the network from the checkpoint's settings and load its weights."""
    global _model

    if _model is not None:
        return _model

    checkpoint = torch.load(checkpoint_path, map_location=_device, weights_only=False)

    # Guard against the checkpoint and config.py disagreeing on class order.
    if list(checkpoint["settings"]["class_names"]) != list(CLASS_NAMES):
        raise ValueError(
            "Class order in the checkpoint does not match config.CLASS_NAMES. "
            "Retrain the model or restore the original class order."
        )

    model = build_model(checkpoint["settings"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _model = model
    return _model


def image_to_tensor(image_path):
    """
    Turn an image file into a batch of one tensor of shape (1, 3, 128, 128).

    Uses the same preprocessing as training (RGB, 128x128, values in [0, 1]),
    then moves channels first, as PlantDataset does in train_cnn.py.
    """
    image = preprocess_image(image_path)                  # H x W x C
    image = np.transpose(image, (2, 0, 1))                # C x H x W
    image = np.ascontiguousarray(image)
    return torch.from_numpy(image).unsqueeze(0)           # 1 x C x H x W


def predict_cnn(image_path):
    """Return the predicted class, confidence and per-class scores for one image."""
    model = load_model()

    tensor = image_to_tensor(image_path).to(_device)

    with torch.no_grad():
        logits = model(tensor)                             # raw scores, shape (1, 5)
        probabilities = torch.softmax(logits, dim=1)[0]    # convert to probabilities

    probabilities = probabilities.cpu().numpy()
    best_index = int(np.argmax(probabilities))

    return {
        "label": best_index,
        "class_name": CLASS_NAMES[best_index],
        "confidence": float(probabilities[best_index]),
        "scores": probabilities.tolist(),
    }


if __name__ == "__main__":

    val_df = pd.read_csv(SPLIT_DIR / "val.csv")

    for plant in CLASS_NAMES:

        sample = val_df[
            val_df["class_name"] == plant
        ].iloc[0]

        image_path = ROOT / sample["image_path"]

        result = predict_cnn(image_path)

        print("\n==============================")

        print("Actual plant:", plant)

        print("Predicted plant:", result["class_name"])

        print(f"Confidence: {result['confidence'] * 100:.2f}%")

        print("\nAll class scores:")

        for name, score in zip(CLASS_NAMES, result["scores"]):

            print(f"{name}: {score * 100:.2f}%")