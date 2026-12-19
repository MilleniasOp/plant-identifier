# Dataset Documentation

## Dataset Source

The images used in this project were obtained from the
PlantVillage dataset.

This project uses a balanced subset of 3,000 images
representing five plant species.

## Class Distribution

| Class | Label | Images |
|-------|-------|--------|
| Apple | 0 | 600 |
| Bell Pepper | 1 | 600 |
| Cherry | 2 | 600 |
| Corn | 3 | 600 |
| Tomato | 4 | 600 |
| Total | | 3000 |

## Data Cleaning

The dataset was cleaned to remove duplicate and corrupted
images. A Python auditing script using Pillow verified
that all 3,000 images could be successfully decoded.

## Dataset Splitting

A stratified splitting approach was implemented using
Scikit-learn with a random seed of 42.

| Dataset | Percentage | Images |
|---------|------------|--------|
| Training | 70% | 2100 |
| Validation | 15% | 450 |
| Testing | 15% | 450 |

All three group members use the same split files to
ensure a fair comparison between models.

## Image Preprocessing

- RGB colour conversion
- Image dimensions of 128 x 128 pixels
- Bilinear resizing
- Conversion to NumPy float32 arrays
- Pixel normalisation between 0 and 1

## Dataset Limitations

The dataset contains images captured under relatively
controlled conditions. Model performance may differ
when presented with real-world photographs containing
complex backgrounds, varying lighting and multiple leaves.

The dataset is limited to five plant species.

## Dataset Reference

- Dataset name: PlantVillage
- Source platform: Kaggle
- Selected classes: Apple, Bell Pepper, Cherry, Corn and Tomato
- Number of images used: 3,000
- Images per class: 600
- Purpose: Academic research and plant species classification
- Dataset URL: [Insert Kaggle dataset link]
- Licence: [Confirm from Kaggle dataset page]




