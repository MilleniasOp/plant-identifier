from config import RAW_DIR, CLASS_NAMES, IMG_EXTS, ROOT
from PIL import Image
import pandas as pd

total_images = 0
total_corrupted = 0
summary = []

for plant in CLASS_NAMES:
    folder = RAW_DIR / plant

    if folder.is_dir():
        images = []
        corrupted = 0

        for file in folder.iterdir():
            if file.is_file() and file.suffix.lower() in IMG_EXTS:
                images.append(file)

                try:
                    with Image.open(file) as img:
                        img.load()

                except (OSError, ValueError):
                    print(f"Corrupted image: {file}")
                    corrupted += 1

        count = len(images)
        valid = count - corrupted

        total_images += count
        total_corrupted += corrupted

        summary.append({
            "Class": plant,
            "Total Images": count,
            "Valid Images": valid,
            "Corrupted Images": corrupted
        })

    else:
        print(f"{plant}: Folder missing")

df = pd.DataFrame(summary)

print(df)

print(f"\nTotal images: {total_images}")
print(f"Total corrupted images: {total_corrupted}")
print(f"Total valid images: {total_images - total_corrupted}")

df.to_csv(ROOT / "data" / "dataset_summary.csv", index=False)

print("\nDataset summary saved successfully.")