import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    ROOT,
    RAW_DIR,
    SPLIT_DIR,
    CLASS_NAMES,
    IMG_EXTS,
    SEED,
    SPLIT
)


records = []

for label, plant in enumerate(CLASS_NAMES):
    folder = RAW_DIR / plant

    for file in sorted(folder.iterdir()):
        if file.is_file() and file.suffix.lower() in IMG_EXTS:

            records.append({
                "image_path": file.relative_to(ROOT).as_posix(),
                "class_name": plant,
                "label": label
            })

df = pd.DataFrame(records)

print(df.head())
print(f"\nTotal images: {len(df)}")


train_ratio, val_ratio, test_ratio = SPLIT
#frist split 
train_df, remaining_df = train_test_split(
    df,
    train_size=train_ratio,
    random_state=SEED,
    stratify=df["label"]
)
#second split 

val_df, test_df = train_test_split(
    remaining_df,
    test_size=test_ratio / (val_ratio + test_ratio),
    random_state=SEED,
    stratify=remaining_df["label"]
)


train_paths = set(train_df["image_path"])
val_paths = set(val_df["image_path"])
test_paths = set(test_df["image_path"])

assert train_paths.isdisjoint(val_paths)
assert train_paths.isdisjoint(test_paths)
assert val_paths.isdisjoint(test_paths)

assert len(train_paths | val_paths | test_paths) == len(df)

print("\nAll images assigned without path overlap.")



SPLIT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(SPLIT_DIR / "train.csv", index=False)
val_df.to_csv(SPLIT_DIR / "val.csv", index=False)
test_df.to_csv(SPLIT_DIR / "test.csv", index=False)

print("\nSplit files saved successfully.")




print(f"\nTraining images: {len(train_df)}")
print(f"Validation images: {len(val_df)}")
print(f"Testing images: {len(test_df)}")

distribution = pd.DataFrame({
    "Training": train_df["class_name"].value_counts(),
    "Validation": val_df["class_name"].value_counts(),
    "Testing": test_df["class_name"].value_counts()
})

print("\nClass distribution:")
print(distribution.sort_index())