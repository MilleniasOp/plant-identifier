import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import ROOT, SPLIT_DIR, MODEL_DIR, CLASS_NAMES, SEED
from preprocessing import preprocess_image
from cnn_model import PlantCNN, model_settings, build_model


# ---------------------------------------------------------------- settings
LEARNING_RATES = [0.01, 0.001, 0.0001]
BATCH_SIZE = 32
MOMENTUM = 0.9
MAX_EPOCHS = 50
PATIENCE = 5                  # epochs without val-loss improvement before stopping

RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------- data
class PlantDataset(Dataset):
    """
    Loads one image per index from a split CSV.

    preprocess_image returns height x width x channels. PyTorch expects
    channels x height x width, so the axes are reordered here. The
    preprocessing itself is shared with the baseline and the predictor.
    """

    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.paths = [ROOT / p for p in df["image_path"]]
        self.labels = df["label"].astype(np.int64).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = preprocess_image(self.paths[idx])          # H x W x C, float32, [0, 1]
        image = np.transpose(image, (2, 0, 1))             # C x H x W
        image = np.ascontiguousarray(image)
        return torch.from_numpy(image), self.labels[idx]


def set_seed(seed):
    """Make weight initialisation and shuffling repeatable."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_train_loader(dataset):
    """Shuffled batches. A fresh seeded generator keeps every run's order identical."""
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                      generator=generator, num_workers=0)


def make_eval_loader(dataset):
    """Unshuffled batches for validation and test."""
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


# ---------------------------------------------------------------- training
def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    One pass over a loader. Trains if an optimizer is given, otherwise only
    evaluates. Returns (average loss, accuracy).
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    seen = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)                 # raw scores, no softmax
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()              # clear old gradients
                loss.backward()                    # compute new gradients
                optimizer.step()                   # update weights

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += batch_size

    return total_loss / seen, correct / seen


def train_one_run(learning_rate, train_set, val_set, device):
    """
    Train one model with one learning rate, with early stopping.
    Returns the history rows, the best weights, and the best-epoch numbers.
    """
    set_seed(SEED)                                  # same starting weights for every run

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=learning_rate,
                                momentum=MOMENTUM)

    train_loader = make_train_loader(train_set)
    val_loader = make_eval_loader(val_set)

    history = []
    best = {"val_loss": float("inf"), "epoch": 0, "val_acc": 0.0, "state": None}
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                          device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        print(f"  lr={learning_rate:<7g} epoch {epoch:2d} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")

        if val_loss < best["val_loss"]:
            best = {
                "val_loss": val_loss,
                "epoch": epoch,
                "val_acc": val_acc,
                "state": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} "
                      f"(no val-loss improvement for {PATIENCE} epochs).")
                break

    return {
        "learning_rate": learning_rate,
        "history": history,
        "best": best,
        "epochs_run": len(history),
    }


# ---------------------------------------------------------------- test
def evaluate_on_test(checkpoint_path, test_set, device):
    """Load the saved checkpoint and evaluate it on the test split once."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = build_model(checkpoint["settings"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = make_eval_loader(test_set)
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    return np.array(y_true), np.array(y_pred)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Learning rates to try: {LEARNING_RATES}")
    print(f"Batch size: {BATCH_SIZE}, max epochs: {MAX_EPOCHS}, patience: {PATIENCE}")

    train_set = PlantDataset(SPLIT_DIR / "train.csv")
    val_set = PlantDataset(SPLIT_DIR / "val.csv")
    test_set = PlantDataset(SPLIT_DIR / "test.csv")
    print(f"\nTrain: {len(train_set)}  Val: {len(val_set)}  Test: {len(test_set)}")

    # 1. Tune the learning rate on validation data only.
    runs = []
    for lr in LEARNING_RATES:
        print(f"\n=== Training with learning rate {lr} ===")
        runs.append(train_one_run(lr, train_set, val_set, device))

    # 2. Choose the run with the lowest best validation loss.
    chosen = min(runs, key=lambda r: r["best"]["val_loss"])
    best_lr = chosen["learning_rate"]
    print(f"\nSelected learning rate: {best_lr} "
          f"(best val loss {chosen['best']['val_loss']:.4f} "
          f"at epoch {chosen['best']['epoch']})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 3. Save the tuning summary, one row per learning rate.
    summary = pd.DataFrame([{
        "learning_rate": r["learning_rate"],
        "epochs_run": r["epochs_run"],
        "best_epoch": r["best"]["epoch"],
        "best_val_loss": r["best"]["val_loss"],
        "best_val_accuracy": r["best"]["val_acc"],
        "selected": r["learning_rate"] == best_lr,
    } for r in runs])
    summary.to_csv(RESULTS_DIR / "cnn_tuning_summary.csv", index=False)

    # 4. Save the chosen run's full history.
    history_df = pd.DataFrame(chosen["history"])
    history_df.to_csv(RESULTS_DIR / "cnn_training_history.csv", index=False)

    # 5. Save the best weights and everything needed to load them later.
    checkpoint_path = MODEL_DIR / "cnn_model.pth"
    torch.save({
        "model_state_dict": chosen["best"]["state"],
        "settings": model_settings(),
        "learning_rate": best_lr,
        "batch_size": BATCH_SIZE,
        "momentum": MOMENTUM,
        "best_epoch": chosen["best"]["epoch"],
        "best_val_loss": chosen["best"]["val_loss"],
        "best_val_accuracy": chosen["best"]["val_acc"],
        "seed": SEED,
    }, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")

    # 6. Final evaluation on the test split, run once after selection.
    y_true, y_pred = evaluate_on_test(checkpoint_path, test_set, device)

    test_acc = accuracy_score(y_true, y_pred)
    print(f"\n========== CNN TEST RESULTS ==========")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(classification_report(y_true, y_pred,
                                labels=range(len(CLASS_NAMES)),
                                target_names=CLASS_NAMES,
                                digits=4, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES))))

    report = classification_report(y_true, y_pred,
                                   labels=range(len(CLASS_NAMES)),
                                   target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    report_df = pd.DataFrame({
        name: report[name]
        for name in CLASS_NAMES + ["macro avg", "weighted avg"]
    }).transpose()
    report_df.to_csv(RESULTS_DIR / "cnn_test_report.csv", index_label="Class")
    print(f"\nTest report saved: {RESULTS_DIR / 'cnn_test_report.csv'}")
