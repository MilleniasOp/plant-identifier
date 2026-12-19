import joblib
import numpy as np
import pandas as pd

from config import ROOT, MODEL_DIR, SPLIT_DIR, CLASS_NAMES
from preprocessing import preprocess_image
from features import extract_features
model_path = MODEL_DIR / "baseline_model.joblib"

model = joblib.load(model_path)


def predict_baseline(image_path):

    # Preprocess the image
    image = preprocess_image(image_path)

    # Extract colour and HOG features
    features = extract_features(image)

    # Convert to a two-dimensional array
    features = features.reshape(1, -1)

    # Calculate class scores
    probabilities = model.predict_proba(features)[0]

    # Find the highest scoring class
    best_index = np.argmax(probabilities)

    predicted_label = int(model.classes_[best_index])

    predicted_class = CLASS_NAMES[predicted_label]

    confidence = float(probabilities[best_index])

    return {
        "label": predicted_label,
        "class_name": predicted_class,
        "confidence": confidence,
        "scores": probabilities.tolist()
    }
    
    
    
if __name__ == "__main__":

    val_df = pd.read_csv(SPLIT_DIR / "val.csv")

    for plant in CLASS_NAMES:

        sample = val_df[
            val_df["class_name"] == plant
        ].iloc[0]

        image_path = ROOT / sample["image_path"]

        result = predict_baseline(image_path)

        print("\n==============================")

        print("Actual plant:", plant)

        print("Predicted plant:", result["class_name"])

        print(f"Confidence: {result['confidence'] * 100:.2f}%")

        print("\nAll class scores:")

        for name, score in zip(CLASS_NAMES, result["scores"]):

            print(f"{name}: {score * 100:.2f}%")