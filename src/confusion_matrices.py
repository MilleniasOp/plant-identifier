"""Confusion matrices and a list of errors for both models on the test split.

Run from the project folder:  python src/confusion_matrices.py
This only evaluates the saved models. It does not train or tune anything.
"""
import joblib
import matplotlib

matplotlib.use("Agg")  # save the figure without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from config import ROOT, SPLIT_DIR, MODEL_DIR, CLASS_NAMES
from baseline import load_features
from train_cnn import PlantDataset, evaluate_on_test


RESULTS_DIR = ROOT / "results"
TEST_CSV = SPLIT_DIR / "test.csv"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_test, y_true = load_features(TEST_CSV)
    baseline_pred = joblib.load(MODEL_DIR / "baseline_model.joblib").predict(X_test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_true, cnn_pred = evaluate_on_test(
        MODEL_DIR / "cnn_model.pth", PlantDataset(TEST_CSV), device
    )
    if not np.array_equal(y_true, cnn_true):
        raise RuntimeError("The two models did not see the same test images.")

    labels = range(len(CLASS_NAMES))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    models = [("baseline", "Baseline (logistic regression)", baseline_pred),
              ("cnn", "CNN", cnn_pred)]
    for axis, (short_name, title, predictions) in zip(axes, models):
        matrix = confusion_matrix(y_true, predictions, labels=labels)

        pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            RESULTS_DIR / f"confusion_matrix_{short_name}.csv",
            index_label="actual \\ predicted",
        )

        ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
            ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45
        )
        axis.set_title(title)

        print(f"\n{title} (rows = actual, columns = predicted)")
        print(pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES))

    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=200)

    # Every test image that at least one model got wrong, for error analysis.
    errors = pd.read_csv(TEST_CSV)
    errors["baseline_predicted"] = [CLASS_NAMES[i] for i in baseline_pred]
    errors["cnn_predicted"] = [CLASS_NAMES[i] for i in cnn_pred]
    errors = errors[(baseline_pred != y_true) | (cnn_pred != y_true)]
    errors.to_csv(RESULTS_DIR / "test_errors.csv", index=False)

    print(f"\n{len(errors)} images were missed by at least one model.")
    print(f"Saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
