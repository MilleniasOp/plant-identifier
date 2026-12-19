from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"

CLASS_NAMES = ["apple", "bell_pepper", "cherry", "corn", "tomato"]  # alphabetical, never reorder
IMG_SIZE = (128, 128)
SEED = 42
SPLIT = (0.70, 0.15, 0.15)  # train / val / test
IMG_EXTS = {".jpg", ".jpeg", ".png"}
MAX_PER_CLASS = 600