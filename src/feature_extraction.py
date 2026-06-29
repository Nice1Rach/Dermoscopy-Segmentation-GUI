#!/usr/bin/env python3
# -----------------------------------------
# DermAssist – Feature Extraction Pipeline
# -----------------------------------------
# File: feature_extraction.py
# Author: Rachel Heke
# Description:
#   This script evaluates the available lesion segmentation methods, selects the
#   method with the highest average Dice score, saves the segmented lesion
#   outputs, and extracts handcrafted image features from the segmented results.
#
#   Extracted feature types:
#     - HOG    : Histogram of Oriented Gradients
#     - SIFT   : Scale-Invariant Feature Transform
#     - Harris : Harris corner response features
#
#   Output CSV files are saved to:
#     outputs/features/
# --------------------------------------------------------------------------------
# Imported libraries
import os
from glob import glob

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

from image_processing import segment_otsu, segment_kmeans, segment_watershed
from metrics import compute_metrics

# --------------
# Project Paths
# --------------
# Locate the project root from inside the src/ folder.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Sample_Data")
IMAGE_DIR = os.path.join(DATA_DIR, "PH2 Training")
MASK_DIR = os.path.join(DATA_DIR, "PH2 Ground Truth")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
SEGMENTED_DIR = os.path.join(OUTPUT_DIR, "segmented")
FEATURE_DIR = os.path.join(OUTPUT_DIR, "features")

# -----------------------------
# Segmentation Method Registry
# -----------------------------
SEGMENTATION_METHODS = {
    "Otsu": segment_otsu,
    "K-Means": segment_kmeans,
    "Watershed": segment_watershed,
}

# ----------------
# Dataset Helpers
# ----------------
def get_image_paths():
    """
    Return a sorted list of dermoscopy image paths from the PH2 training folder.

    Returns:
        list[str]:
            Sorted list of .bmp image paths.
    """
    return sorted(glob(os.path.join(IMAGE_DIR, "*.bmp")))

def load_ground_truth_mask(mask_path, target_shape):
    """
    Load and prepare a ground-truth mask so it matches the input image size.

    Args:
        mask_path (str):
            Path to the ground-truth mask image.

        target_shape (tuple):
            Height and width of the image that the mask should match.

    Returns:
        numpy.ndarray:
            Binary ground-truth mask where lesion pixels are 255
            and background pixels are 0.
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Ground-truth mask could not be loaded: {mask_path}")

    height, width = target_shape
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return binary_mask

# ------------------------
# Segmentation Evaluation
# ------------------------
def evaluate_all_segmentation():
    """
    Evaluate each segmentation method across the dataset.

    Each image is segmented using Otsu, K-Means, and Watershed. The predicted
    mask is then compared with the matching ground-truth mask using the Dice
    coefficient. The method with the highest average Dice score is selected.

    Returns:
        str:
            Name of the best-performing segmentation method.
    """
    image_paths = get_image_paths()

    if not image_paths:
        raise FileNotFoundError(f"No .bmp images found in: {IMAGE_DIR}")

    dice_scores = {method_name: [] for method_name in SEGMENTATION_METHODS}

    for image_path in image_paths:
        image = cv2.imread(image_path)

        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        mask_path = os.path.join(MASK_DIR, os.path.basename(image_path))

        if not os.path.exists(mask_path):
            print(f"Skipping image because no matching GT mask was found: {image_path}")
            continue

        true_mask = load_ground_truth_mask(mask_path, image.shape[:2])

        for method_name, segmentation_function in SEGMENTATION_METHODS.items():
            _, predicted_mask = segmentation_function(image)
            metrics = compute_metrics(predicted_mask, true_mask)
            dice_scores[method_name].append(metrics["Dice"])

    average_scores = {
        method_name: float(np.mean(scores)) if scores else 0.0
        for method_name, scores in dice_scores.items()
    }

    print("\nAverage Dice Scores")
    print("-------------------")
    for method_name, score in average_scores.items():
        print(f"{method_name}: {score:.4f}")

    best_method = max(average_scores, key=average_scores.get)

    return best_method

# ----------------------
# Save Segmented Images
# ----------------------
def save_segmented_images(best_method):
    """
    Apply the best segmentation method to every image and save the resulting
    segmented lesion images.

    Args:
        best_method (str):
            Name of the selected segmentation method.
    """
    os.makedirs(SEGMENTED_DIR, exist_ok=True)

    segmentation_function = SEGMENTATION_METHODS[best_method]

    for image_path in get_image_paths():
        image = cv2.imread(image_path)

        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        segmented_image, _ = segmentation_function(image)

        image_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(SEGMENTED_DIR, f"{image_name}.png")

        cv2.imwrite(output_path, segmented_image)

    print(f"\nSegmented images saved to: {SEGMENTED_DIR}")

# -----------------------
# HOG Feature Extraction
# -----------------------
def extract_hog_features():
    """
    Extract HOG features from all segmented images and save them to CSV.

    HOG captures edge direction and texture patterns, which can be useful for
    analysing lesion shape and boundary structure.
    """
    rows = []

    for image_path in sorted(glob(os.path.join(SEGMENTED_DIR, "*.png"))):
        image_name = os.path.basename(image_path)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Skipping unreadable segmented image: {image_path}")
            continue

        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        feature_vector = hog(
            gray_image,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            orientations=9,
            block_norm="L2-Hys",
            feature_vector=True,
        )

        row = {"ImageName": image_name}

        for index, value in enumerate(feature_vector):
            row[f"hog_{index}"] = float(value)

        rows.append(row)

    output_path = os.path.join(FEATURE_DIR, "FeaturesHOG.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print(f"HOG features saved to: {output_path}")

# ------------------------
# SIFT Feature Extraction
# ------------------------
def create_sift_detector():
    """
    Create a SIFT detector using OpenCV.

    SIFT may require opencv-contrib-python depending on the installed OpenCV
    version. This helper provides a clear error message if SIFT is unavailable.

    Returns:
        cv2.SIFT:
            OpenCV SIFT detector.
    """
    sift_constructor = getattr(cv2, "SIFT_create", None)

    if sift_constructor is not None:
        return sift_constructor()

    xfeatures = getattr(cv2, "xfeatures2d", None)

    if xfeatures is not None and hasattr(xfeatures, "SIFT_create"):
        return xfeatures.SIFT_create()

    raise RuntimeError(
        "SIFT is not available. Install opencv-contrib-python using:\n"
        "pip install opencv-contrib-python"
    )

def extract_sift_features(max_descriptors=20):
    """
    Extract fixed-length SIFT descriptors from all segmented images.

    SIFT produces a variable number of descriptors per image. To make the output
    suitable for CSV storage and machine learning, each image is converted into
    a fixed-length vector by padding or truncating descriptors.

    Args:
        max_descriptors (int):
            Maximum number of 128-length SIFT descriptors to keep per image.
    """
    sift = create_sift_detector()
    fixed_length = 128 * max_descriptors
    rows = []

    for image_path in sorted(glob(os.path.join(SEGMENTED_DIR, "*.png"))):
        image_name = os.path.basename(image_path)
        gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if gray_image is None:
            print(f"Skipping unreadable segmented image: {image_path}")
            continue

        _, descriptors = sift.detectAndCompute(gray_image, None)

        if descriptors is not None and descriptors.size:
            descriptor_vector = descriptors.flatten()

            if descriptor_vector.size < fixed_length:
                descriptor_vector = np.pad(
                    descriptor_vector,
                    (0, fixed_length - descriptor_vector.size),
                    mode="constant",
                )
            else:
                descriptor_vector = descriptor_vector[:fixed_length]
        else:
            descriptor_vector = np.zeros(fixed_length, dtype=np.float32)

        row = {"ImageName": image_name}

        for index, value in enumerate(descriptor_vector):
            row[f"sift_{index}"] = float(value)

        rows.append(row)

    output_path = os.path.join(FEATURE_DIR, "FeaturesSIFT.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print(f"SIFT features saved to: {output_path}")

# --------------------------
# Harris Feature Extraction
# --------------------------
def extract_harris_features(num_features=100):
    """
    Extract Harris corner response features from all segmented images.

    Harris corner detection identifies strong local intensity changes, which can
    describe boundary and texture points around the lesion area.

    Args:
        num_features (int):
            Number of strongest Harris responses to keep for each image.
    """
    rows = []

    for image_path in sorted(glob(os.path.join(SEGMENTED_DIR, "*.png"))):
        image_name = os.path.basename(image_path)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Skipping unreadable segmented image: {image_path}")
            continue

        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_float = np.float32(gray_image)

        corner_response = cv2.cornerHarris(
            gray_float,
            blockSize=2,
            ksize=3,
            k=0.04,
        )

        dilated_response = cv2.dilate(
            corner_response,
            np.ones((3, 3), np.uint8),
        )

        flattened_response = dilated_response.flatten()

        if flattened_response.size >= num_features:
            top_indices = np.argpartition(flattened_response, -num_features)[-num_features:]
            feature_vector = flattened_response[top_indices]
        else:
            feature_vector = np.pad(
                flattened_response,
                (0, num_features - flattened_response.size),
                mode="constant",
            )

        row = {"ImageName": image_name}

        for index, value in enumerate(feature_vector):
            row[f"harris_{index}"] = float(value)

        rows.append(row)

    output_path = os.path.join(FEATURE_DIR, "FeaturesHARRIS.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print(f"Harris features saved to: {output_path}")

# --------------
# Main Pipeline
# --------------
def main():
    """
    Run the full feature extraction pipeline.

    Pipeline steps:
        1. Create output folders.
        2. Evaluate segmentation methods using Dice score.
        3. Save segmented images using the best method.
        4. Extract HOG, SIFT, and Harris features.
        5. Save all feature vectors as CSV files.
    """
    os.makedirs(SEGMENTED_DIR, exist_ok=True)
    os.makedirs(FEATURE_DIR, exist_ok=True)

    best_method = evaluate_all_segmentation()

    print(f"\nBest segmentation method by average Dice score: {best_method}")

    save_segmented_images(best_method)
    extract_hog_features()
    extract_sift_features()
    extract_harris_features()

    print("\nFeature extraction complete.")

if __name__ == "__main__":
    main()