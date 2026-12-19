import numpy as np
import pandas as pd
from PIL import Image

from config import ROOT, SPLIT_DIR, IMG_SIZE


def preprocess_image(image_path):

    with Image.open(image_path) as img:

        # Convert image to RGB
        img = img.convert("RGB")

        # Resize image
        img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)

        # Convert image to a NumPy array
        img_array = np.array(img, dtype=np.float32)

        # Normalise pixel values
        img_array = img_array / 255.0

    return img_array




if __name__ == "__main__":

    train_df = pd.read_csv(SPLIT_DIR / "train.csv")

    image_path = ROOT / train_df.iloc[0]["image_path"]

    processed_image = preprocess_image(image_path)

    print("Image path:", image_path)
    print("Image shape:", processed_image.shape)
    print("Data type:", processed_image.dtype)
    print("Minimum pixel value:", processed_image.min())
    print("Maximum pixel value:", processed_image.max())
    print("First pixel RGB values:", processed_image[0, 0])