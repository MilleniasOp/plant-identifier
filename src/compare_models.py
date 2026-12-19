import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report

from config import ROOT, SPLIT_DIR, MODEL_DIR, CLASS_NAMES
from baseline import load_features
from train_cnn import PlantDataset, evaluate_on_test


RESULTS_DIR = ROOT / "results"
TEST_CSV = SPLIT_DIR / "test.csv"


def class_report(y_true, y_pred):
    """Classification report as a dictionary, covering all five classes."""
    return classification_report(
        y_true,
        y_pred,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )


def report_to_frame(report):
    """Convert a classification report dictionary to a table (classes as rows)."""
    return pd.DataFrame({
        name: report[name]
        for name in CLASS_NAMES + ["macro avg", "weighted avg"]
    }).transpose()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- baseline: features from the test images, then the saved model
    print("Extracting baseline features for the test split...")
    X_test, y_test = load_features(TEST_CSV)

    baseline_model = joblib.load(MODEL_DIR / "baseline_model.joblib")
    baseline_pred = baseline_model.predict(X_test)

    # ---- CNN: predictions on the same images, in the same order
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running the CNN on the test split...")
    test_set = PlantDataset(TEST_CSV)
    cnn_true, cnn_pred = evaluate_on_test(
        MODEL_DIR / "cnn_model.pth", test_set, device
    )

    # Both models must have seen the same images in the same order.
    if not np.array_equal(y_test, cnn_true):
        raise RuntimeError(
            "Baseline and CNN test labels do not match. "
            "Check that both used data/splits/test.csv unchanged."
        )
    y_true = y_test

    # ---- overall and per-class scores
    baseline_report = class_report(y_true, baseline_pred)
    cnn_report = class_report(y_true, cnn_pred)

    baseline_acc = accuracy_score(y_true, baseline_pred)
    cnn_acc = accuracy_score(y_true, cnn_pred)

    report_to_frame(baseline_report).to_csv(
        RESULTS_DIR / "baseline_test_report.csv", index_label="Class"
    )

    comparison = pd.DataFrame([
        {
            "Model": "Baseline (logistic regression)",
            "Test Accuracy": baseline_acc,
            "Macro Precision": baseline_report["macro avg"]["precision"],
            "Macro Recall": baseline_report["macro avg"]["recall"],
            "Macro F1": baseline_report["macro avg"]["f1-score"],
        },
        {
            "Model": "CNN",
            "Test Accuracy": cnn_acc,
            "Macro Precision": cnn_report["macro avg"]["precision"],
            "Macro Recall": cnn_report["macro avg"]["recall"],
            "Macro F1": cnn_report["macro avg"]["f1-score"],
        },
    ])
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    per_class_rows = []
    for name in CLASS_NAMES:
        per_class_rows.append({
            "Class": name,
            "Baseline Precision": baseline_report[name]["precision"],
            "Baseline Recall": baseline_report[name]["recall"],
            "Baseline F1": baseline_report[name]["f1-score"],
            "CNN Precision": cnn_report[name]["precision"],
            "CNN Recall": cnn_report[name]["recall"],
            "CNN F1": cnn_report[name]["f1-score"],
        })
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(RESULTS_DIR / "per_class_comparison.csv", index=False)

    # ---- agreement: which images each model got right
    base_right = baseline_pred == y_true
    cnn_right = cnn_pred == y_true
    agreement = pd.DataFrame([
        {"Outcome": "Both correct", "Images": int((base_right & cnn_right).sum())},
        {"Outcome": "Only CNN correct", "Images": int((~base_right & cnn_right).sum())},
        {"Outcome": "Only baseline correct", "Images": int((base_right & ~cnn_right).sum())},
        {"Outcome": "Both wrong", "Images": int((~base_right & ~cnn_right).sum())},
    ])
    agreement.to_csv(RESULTS_DIR / "prediction_agreement.csv", index=False)

    # ---- printed summary
    print("\n========== TEST SET COMPARISON ==========")
    print(f"{'Model':<32}{'Accuracy':>10}{'Macro P':>10}{'Macro R':>10}{'Macro F1':>10}")
    for _, row in comparison.iterrows():
        print(f"{row['Model']:<32}"
              f"{row['Test Accuracy'] * 100:>9.2f}%"
              f"{row['Macro Precision']:>10.4f}"
              f"{row['Macro Recall']:>10.4f}"
              f"{row['Macro F1']:>10.4f}")

    print("\n========== PER-CLASS F1 ==========")
    print(f"{'Class':<14}{'Baseline':>10}{'CNN':>10}")
    for _, row in per_class.iterrows():
        print(f"{row['Class']:<14}{row['Baseline F1']:>10.4f}{row['CNN F1']:>10.4f}")

    print("\n========== PREDICTION AGREEMENT ==========")
    print(agreement.to_string(index=False))

    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()