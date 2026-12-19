import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from config import ROOT, SPLIT_DIR, CLASS_NAMES
from preprocessing import preprocess_image

train_df = pd.read_csv(SPLIT_DIR / "train.csv")


fig, axes = plt.subplots(5, 2, figsize=(10, 16))

fig.suptitle(
    "Original vs Preprocessed Leaf Images",
    fontsize=18,
    fontweight="bold"
)


for i, plant in enumerate(CLASS_NAMES):

    plant_images = train_df[train_df["class_name"] == plant]

    image_path = ROOT / plant_images.iloc[0]["image_path"]

    with Image.open(image_path) as img:
        original = img.convert("RGB")

    processed = preprocess_image(image_path)

    # Display original image
    axes[i, 0].imshow(original)
    axes[i, 0].set_title(
        f"{plant.replace('_', ' ').title()} - Original\n"
        f"{original.width} x {original.height}"
    )
    axes[i, 0].axis("off")

    # Display processed image
    axes[i, 1].imshow(processed)
    axes[i, 1].set_title(
        f"{plant.replace('_', ' ').title()} - Processed\n"
        f"{processed.shape[1]} x {processed.shape[0]}"
    )
    axes[i, 1].axis("off")
    
    
    
results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=3.0)

plt.savefig(
    results_dir / "preprocessing_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("Preprocessing comparison saved successfully.")

plt.show()