import matplotlib.pyplot as plt
import pandas as pd

from skimage.feature import hog
from skimage.color import rgb2gray
from skimage import exposure

from config import ROOT, SPLIT_DIR, CLASS_NAMES
from preprocessing import preprocess_image


train_df = pd.read_csv(SPLIT_DIR / "train.csv")

fig, axes = plt.subplots(
    len(CLASS_NAMES),
    3,
    figsize=(12, 16),
    layout="constrained"
)

fig.suptitle(
    "Histogram of Oriented Gradients (HOG)",
    fontsize=18,
    fontweight="bold"
)


for i, plant in enumerate(CLASS_NAMES):

    plant_images = train_df[train_df["class_name"] == plant]

    image_path = ROOT / plant_images.iloc[0]["image_path"]

    image = preprocess_image(image_path)

    gray_image = rgb2gray(image)

    features, hog_image = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True
    )

    hog_image_rescaled = exposure.rescale_intensity(
        hog_image,
        in_range="image",
        out_range=(0, 1)
    )

    plant_name = plant.replace("_", " ").title()

    # Display colour image
    axes[i, 0].imshow(image)
    axes[i, 0].set_title(f"{plant_name} - RGB")
    axes[i, 0].axis("off")

    # Display grayscale image
    axes[i, 1].imshow(gray_image, cmap="gray")
    axes[i, 1].set_title(f"{plant_name} - Grayscale")
    axes[i, 1].axis("off")

    # Display HOG image
    axes[i, 2].imshow(hog_image_rescaled, cmap="gray")
    axes[i, 2].set_title(f"{plant_name} - HOG")
    axes[i, 2].axis("off")
    
results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

plt.savefig(
    results_dir / "hog_visualization.png",
    dpi=300,
    bbox_inches="tight"
)

print("HOG visualisation saved successfully.")

plt.show()