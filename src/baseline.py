import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression #creates our clasfication model 
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from config import ROOT, SPLIT_DIR, MODEL_DIR, CLASS_NAMES
from preprocessing import preprocess_image
from features import extract_features



def load_features(csv_file):

    df = pd.read_csv(csv_file)

    X = []
    y = []

    for i, row in df.iterrows():

        image_path = ROOT / row["image_path"]

        image = preprocess_image(image_path)

        features = extract_features(image)

        X.append(features)

        y.append(row["label"])

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(df)} images")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    return X, y



if __name__ == "__main__":

    print("Extracting training features...")

    X_train, y_train = load_features(
        SPLIT_DIR / "train.csv"
    )

    print("\nExtracting validation features...")

    X_val, y_val = load_features(
        SPLIT_DIR / "val.csv"
    )

    print("\nFeature extraction completed.")

    print("\nTraining features:", X_train.shape)
    print("Training labels:", y_train.shape)

    print("\nValidation features:", X_val.shape)
    print("Validation labels:", y_val.shape)

    print("\nTraining classes:", np.unique(y_train))
    print("Validation classes:", np.unique(y_val))

    print("\nTraining features valid:", np.isfinite(X_train).all())
    print("Validation features valid:", np.isfinite(X_val).all())
    print("\nCreating logistic regression model...")

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0
        ))
    ])
    
    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Model training completed.")
    print("\nMaking predictions...")

    train_predictions = model.predict(X_train)

    val_predictions = model.predict(X_val)
    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    print("\n========== BASELINE RESULTS ==========")

    print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
    print("\nValidation Classification Report:")

    print(classification_report(
        y_val,
        val_predictions,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    ))
    
    
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "baseline_model.joblib"

    joblib.dump(model, model_path)

    print(f"\nModel saved successfully: {model_path}")
    
    print(f"\nModel saved successfully: {model_path}")
    
    
    # Create results directory
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Generate classification report
    report = classification_report(
        y_val,
        val_predictions,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    # Convert report to DataFrame
    report_df = pd.DataFrame({
        name: report[name]
        for name in CLASS_NAMES + ["macro avg", "weighted avg"]
    }).transpose()

    # Save classification report
    report_df.to_csv(
        results_dir / "baseline_validation_report.csv",
        index_label="Class"
    )

    print("Validation classification report saved.")
    
    
    # Load validation image information
    validation_df = pd.read_csv(SPLIT_DIR / "val.csv")

    # Calculate prediction confidence
    probabilities = model.predict_proba(X_val)

    confidence_scores = np.max(probabilities, axis=1)

    # Store prediction results
    validation_df["predicted_label"] = val_predictions

    validation_df["predicted_class"] = [
        CLASS_NAMES[int(label)]
        for label in val_predictions
    ]

    validation_df["confidence"] = confidence_scores

    validation_df["correct"] = (
        validation_df["label"] == validation_df["predicted_label"]
    )

    # Save predictions
    validation_df.to_csv(
        results_dir / "baseline_validation_predictions.csv",
        index=False
    )

    print("Validation predictions saved.")

    print(
        "Correct predictions:",
        validation_df["correct"].sum()
    )

    print(
        "Incorrect predictions:",
        (~validation_df["correct"]).sum()
    )