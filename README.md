# DermAssist – Skin Lesion Denoising and Segmentation System

A professional desktop application for **skin lesion image analysis** developed using **Python, OpenCV and Tkinter**. DermAssist provides an end-to-end workflow for dermoscopy image pre-processing, segmentation, evaluation and feature extraction, demonstrating computer vision and software engineering principles.

---

## Application Preview

### Main Interface

![Main GUI](images/main_gui.png)

---

### Segmentation Results

The application displays the original image, denoised image, binary segmentation mask and segmentation overlay.

![Segmentation Results](images/segmentation_results.png)

---

### Dataset-wide Evaluation

All segmentation methods are evaluated across the complete PH2 dataset. Average Precision, Recall, Dice and IoU are calculated automatically to identify the strongest performing algorithm.

![Dataset Evaluation](images/dataset_evaluation.png)

---

### Segmentation Method Comparison

Two segmentation methods can be compared side-by-side on an individual image. The application automatically identifies the best-performing method using the Dice coefficient and provides an interpretation of the results.

![Comparison Window](images/comparison_window.png)

---

### Side-by-Side Segmentation Preview

Visual comparison allows different segmentation algorithms to be inspected simultaneously.

![Comparison Preview](images/comparison_preview.png)

---

# Project Overview

DermAssist was developed as a computer vision application for analysing dermoscopy images. The system allows users to:

- Import dermoscopy images
- Load corresponding ground-truth masks
- Apply multiple image denoising techniques
- Perform lesion segmentation using several algorithms
- Compare segmentation performance
- Evaluate segmentation accuracy across an entire dataset
- Export evaluation results
- Generate image features for future machine learning tasks

---

# Key Features

## Image Pre-processing

- Median Filter
- Gaussian Blur
- Bilateral Filter
- Hairline Removal

## Segmentation Algorithms

- Otsu Thresholding
- K-Means Clustering
- Watershed Segmentation

## Evaluation Metrics

- Precision
- Recall
- Accuracy
- Dice Coefficient
- Intersection over Union (IoU / Jaccard Index)

## Feature Extraction

The project also includes a standalone feature extraction pipeline capable of generating machine learning feature vectors using:

- Histogram of Oriented Gradients (HOG)
- Scale-Invariant Feature Transform (SIFT)
- Harris Corner Detection

Feature vectors are exported as CSV files for downstream machine learning applications.

---

# Workflow

```
Input Image
      │
      ▼
Load Ground Truth Mask
      │
      ▼
Image Pre-processing
      │
      ▼
Image Segmentation
      │
      ▼
Evaluation Metrics
      │
      ▼
Method Comparison
      │
      ▼
Dataset Evaluation
      │
      ▼
Export Results
      │
      ▼
Feature Extraction
```

---

# Project Structure

```
DermAssist/
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── src/
│   ├── gui_layout.py
│   ├── image_processing.py
│   ├── metrics.py
│   └── feature_extraction.py
│
├── data/
│   └── Sample_Data/
│
├── features/
│   ├── FeaturesHOG.csv
│   ├── FeaturesSIFT.csv
│   └── FeaturesHARRIS.csv
│
├── outputs/
│   └── results/
│
└── images/
    ├── main_gui.png
    ├── segmentation_results.png
    ├── dataset_evaluation.png
    ├── comparison_window.png
    └── comparison_preview.png
```

---

# Installation

Clone the repository.

```bash
git clone https://github.com/YOUR_USERNAME/DermAssist.git
```

Navigate to the project directory.

```bash
cd DermAssist
```

Install the required packages.

```bash
pip install -r requirements.txt
```

---

# Running the Application

Launch the graphical user interface.

```bash
python src/gui_layout.py
```

Run feature extraction.

```bash
python src/feature_extraction.py
```

---

# Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Pillow
- Tkinter
- scikit-image
- scikit-learn

---

# Skills Demonstrated

This project demonstrates practical experience in:

- Python Software Development
- Computer Vision
- Medical Image Processing
- Image Segmentation
- Image Pre-processing
- Feature Engineering
- Performance Evaluation
- GUI Development
- Software Architecture
- Data Export
- Git & GitHub

---

# Dataset

This project was developed using the **PH2 Dermoscopy Dataset**.

The original dataset is **not included** in this repository. A small sample image is provided for demonstration purposes. Please obtain the original dataset from the official source if required.

---

# Future Improvements

Potential future enhancements include:

- Deep Learning segmentation (U-Net)
- Automatic lesion classification
- Batch image processing
- Additional feature descriptors
- PDF report generation
- Confidence score visualisation
- Export segmentation overlays
- Dark mode interface

---

# Author

**Rachel Heke**

Bachelor of Software Engineering (Artificial Intelligence)

Media Design School — Auckland, New Zealand

GitHub: https://github.com/Nice1Rach

LinkedIn: *(Add your LinkedIn profile here)*
