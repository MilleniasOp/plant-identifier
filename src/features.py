import numpy as np
import pandas as pd

from config import ROOT, SPLIT_DIR
from preprocessing import preprocess_image
from skimage.feature import hog
from skimage.color import rgb2gray



def extract_colour_histogram(image, bins=32):

    features = []

    for channel in range(3):

        histogram, _ = np.histogram(
            image[:, :, channel],
            bins=bins,
            range=(0, 1)
        )

        histogram = histogram.astype(np.float32)

        histogram = histogram / histogram.sum()

        features.extend(histogram)

    return np.array(features, dtype=np.float32)


def extract_hog_features(image):

    # Convert RGB image to grayscale
    gray_image = rgb2gray(image)

    # Extract HOG features
    hog_features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return hog_features.astype(np.float32)




def extract_features(image):

    colour_features = extract_colour_histogram(image)

    hog_features = extract_hog_features(image)

    combined_features = np.concatenate(
        [colour_features, hog_features]
    )

    return combined_features
if __name__ == "__main__":

    train_df = pd.read_csv(SPLIT_DIR / "train.csv")

    image_path = ROOT / train_df.iloc[0]["image_path"]

    image = preprocess_image(image_path)

    colour_features = extract_colour_histogram(image)

    hog_features = extract_hog_features(image)

    combined_features = extract_features(image)

    print("Image shape:", image.shape)

    print("Colour features:", colour_features.shape)

    print("HOG features:", hog_features.shape)

    print("Combined features:", combined_features.shape)

    print("Total features:", len(combined_features))

    print("Data type:", combined_features.dtype)

    print("Contains NaN:", np.isnan(combined_features).any())

    print("Contains infinity:", np.isinf(combined_features).any())