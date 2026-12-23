# ChloroPhylter: Plant Identifier Using Image Classification

## Course
COMP3220 - Artificial Intelligence

## Project Overview

This project aims to identify plant species using leaf images
and machine learning techniques.

The system compares a traditional machine learning baseline
using logistic regression against a convolutional neural
network (CNN).

## Supported Plant Classes

- Apple
- Bell Pepper
- Cherry
- Corn
- Tomato

## Dataset

The project uses 3,000 images obtained from the PlantVillage
dataset through Kaggle.

Each class contains 600 images.

The dataset was divided using stratified sampling.

- Training: 2,100 images (70%)
- Validation: 450 images (15%)
- Testing: 450 images (15%)

See DATASET.md for additional information.

## Baseline Model

The baseline uses logistic regression with handcrafted
image features.

- RGB colour histograms: 96 features
- Histogram of Oriented Gradients (HOG): 1,764 features
- Combined feature vector: 1,860 features
- Feature standardisation: StandardScaler
- Classification algorithm: Logistic Regression

## Baseline Results

| Metric | Result |
|--------|--------|
| Training Accuracy | 100.00% |
| Validation Accuracy | 95.56% |
| Macro Precision | 95.56% |
| Macro Recall | 95.56% |
| Macro F1-Score | 95.54% |

## Test Results

Both models were evaluated on the same 450 test images.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|-------|----------|-----------------|--------------|----------|
| Baseline (logistic regression) | 96.00% | 96.05% | 96.00% | 96.01% |
| CNN | 91.56% | 91.66% | 91.56% | 91.46% |

![Confusion matrices](results/confusion_matrices.png)

## Installation and Execution

### 1. Create a virtual environment

    py -3 -m venv .venv

### 2. Activate the virtual environment

    .\.venv\Scripts\Activate.ps1

### 3. Install dependencies

    python -m pip install -r requirements.txt

### 4. Run the app

    python -m streamlit run src/app.py

The trained models are included, so no training or dataset images are
needed to use the app.

## Optional: Retraining and Evaluation

These need the dataset images in `data/raw/`, which are not stored on GitHub.

    python src/baseline.py
    python src/train_cnn.py
    python src/compare_models.py
    python src/confusion_matrices.py

## Technologies Used

- Python
- NumPy
- Pandas
- Pillow
- Scikit-learn
- Scikit-image
- Matplotlib
- Joblib

## Group Contributions

Group name: ChloroPhylter

### Deshawn Matthews - Dataset and Baseline

- Dataset collection and cleaning
- Dataset auditing
- Stratified dataset splitting
- Image preprocessing
- Handcrafted feature extraction
- Logistic regression training
- Baseline validation
- Baseline prediction function

### Miguel Davy - CNN Development

- CNN architecture
- Model training and optimisation
- CNN prediction function

### Nathan Hansle - Evaluation and Interface

- Model evaluation
- Performance comparison
- Confusion matrices
- User interface development