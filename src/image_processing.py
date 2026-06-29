#!/usr/bin/env python3
# ----------------------------------------
# DermAssist – Image Processing Functions
# ----------------------------------------
# File: image_processing.py
# Author: Rachel Heke
# Description:
#   This module contains the reusable computer vision functions used by the
#   DermAssist GUI and feature extraction pipeline.
#
#   It includes:
#     - Image denoising filters
#     - Hairline artefact removal
#     - Lesion segmentation methods
#
#   Evaluation metrics are kept separately in:
#     - metrics.py
# ---------------------------------------------------------------------------
# imported libraries
import cv2
import numpy as np

# --------------------
# Denoising Functions
# --------------------
def denoise_median(img_bgr):
    """
    Apply a median blur filter to reduce salt-and-pepper noise.

    Median filtering is useful for removing small isolated bright or dark pixels
    while preserving major edges better than a simple average blur.

    Args:
        img_bgr (numpy.ndarray):
            Input image in BGR colour format.

    Returns:
        numpy.ndarray:
            Denoised BGR image.
    """
    return cv2.medianBlur(img_bgr, 5)

def denoise_gaussian(img_bgr):
    """
    Apply Gaussian blur to smooth the image and reduce general noise.

    Gaussian filtering reduces high-frequency image detail. It can make
    threshold-based segmentation more stable, but too much smoothing may blur
    important lesion boundaries.

    Args:
        img_bgr (numpy.ndarray):
            Input image in BGR colour format.

    Returns:
        numpy.ndarray:
            Smoothed BGR image.
    """
    return cv2.GaussianBlur(img_bgr, (5, 5), 0)

def denoise_bilateral(img_bgr):
    """
    Apply bilateral filtering to smooth the image while preserving edges.

    Bilateral filtering is useful for medical images because it reduces noise
    while keeping boundary information sharper than standard Gaussian blur.

    Args:
        img_bgr (numpy.ndarray):
            Input image in BGR colour format.

    Returns:
        numpy.ndarray:
            Edge-preserving denoised BGR image.
    """
    return cv2.bilateralFilter(
        img_bgr,
        d=9,
        sigmaColor=75,
        sigmaSpace=75,
    )

def remove_hairlines(img_bgr):
    """
    Remove thin dark hairline artefacts from a dermoscopy image.

    This method uses black-hat morphological filtering to detect thin dark
    structures, then applies image inpainting to fill those detected regions.

    Args:
        img_bgr (numpy.ndarray):
            Input dermoscopy image in BGR colour format.

    Returns:
        numpy.ndarray:
            BGR image with detected hairline artefacts inpainted.
    """
    # Convert to grayscale because black-hat morphology works on intensity.
    gray_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Use a rectangular kernel to highlight thin dark structures.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    # Black-hat reveals dark regions against a brighter surrounding background.
    black_hat = cv2.morphologyEx(gray_image, cv2.MORPH_BLACKHAT, kernel)

    # Threshold the black-hat response to create a binary hair mask.
    _, hair_mask = cv2.threshold(black_hat, 10, 255, cv2.THRESH_BINARY)

    # Slightly dilate the mask so the full width of the hairline is covered.
    hair_mask = cv2.dilate(hair_mask, np.ones((3, 3), np.uint8))

    # Inpaint the detected hair regions using neighbouring pixels.
    inpainted_image = cv2.inpaint(
        img_bgr,
        hair_mask,
        1,
        cv2.INPAINT_TELEA,
    )
    return inpainted_image

# -----------------------
# Segmentation Functions
# -----------------------
def segment_otsu(img_bgr):
    """
    Segment the lesion area using Otsu thresholding.

    Otsu's method automatically finds a threshold that separates foreground
    and background intensity values. Inverted thresholding is used because
    lesions are often darker than the surrounding skin.

    Args:
        img_bgr (numpy.ndarray):
            Input dermoscopy image in BGR colour format.

    Returns:
        tuple:
            roi_bgr (numpy.ndarray):
                The input image masked so only the segmented region remains.

            mask (numpy.ndarray):
                Binary segmentation mask where lesion pixels are 255 and
                background pixels are 0.
    """
    gray_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Blur before thresholding to reduce small noise effects.
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # Inverted Otsu makes the darker lesion become the white foreground.
    _, mask = cv2.threshold(
        blurred_image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    roi_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    return roi_bgr, mask

def segment_kmeans(img_bgr, k=2):
    """
    Segment the lesion area using K-Means colour clustering.

    The image pixels are grouped into colour clusters. With k=2, the algorithm
    separates the image into two dominant regions. The smaller cluster is used
    as the foreground because the lesion area is usually smaller than the
    surrounding skin/background.

    Args:
        img_bgr (numpy.ndarray):
            Input dermoscopy image in BGR colour format.

        k (int):
            Number of colour clusters to form. Default is 2.

    Returns:
        tuple:
            roi_bgr (numpy.ndarray):
                The input image masked by the selected foreground cluster.

            mask (numpy.ndarray):
                Binary segmentation mask where selected foreground pixels are
                255 and background pixels are 0.
    """
    # Reshape image into a list of pixels: [B, G, R].
    pixel_values = img_bgr.reshape((-1, 3)).astype(np.float32)

    # K-Means stopping criteria: stop after 10 iterations or small movement.
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        10,
        1.0,
    )

    _, labels, _ = cv2.kmeans(
        pixel_values,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_RANDOM_CENTERS,
    )

    labels = labels.flatten()

    # Count the pixels in each cluster and treat the smallest cluster as lesion.
    cluster_counts = np.bincount(labels)
    foreground_cluster = np.argmin(cluster_counts)

    mask = (
        labels.reshape(img_bgr.shape[:2]) == foreground_cluster
    ).astype(np.uint8) * 255

    roi_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    return roi_bgr, mask

def segment_watershed(img_bgr):
    """
    Segment the lesion area using the watershed algorithm.

    Watershed treats an image like a topographic surface and separates regions
    using marker-based boundaries. This implementation uses inverted Otsu
    thresholding, morphology, and distance transform to create markers.

    Args:
        img_bgr (numpy.ndarray):
            Input dermoscopy image in BGR colour format.

    Returns:
        tuple:
            roi_bgr (numpy.ndarray):
                The input image masked by the watershed segmentation result.

            mask (numpy.ndarray):
                Binary segmentation mask where lesion pixels are 255 and
                background pixels are 0.
    """
    # --------------------------------------------------
    # Step 1: Convert image to grayscale and smooth it.
    # --------------------------------------------------
    gray_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # -----------------------------------------------------------------------
    # Step 2: Create an initial binary threshold.
    #
    # Inverted Otsu is used so darker lesion pixels become white foreground.
    # -----------------------------------------------------------------------
    _, threshold_mask = cv2.threshold(
        blurred_image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # ----------------------------------------------------------------
    # Step 3: Clean the foreground mask and estimate sure background.
    # ----------------------------------------------------------------
    kernel = np.ones((3, 3), np.uint8)

    opening = cv2.morphologyEx(
        threshold_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2,
    )

    sure_background = cv2.dilate(
        opening,
        kernel,
        iterations=3,
    )

    # --------------------------------------------------------------------
    # Step 4: Estimate sure foreground using distance transform.
    #
    # Pixels near the centre of the foreground region have larger values.
    # --------------------------------------------------------------------
    distance_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

    _, sure_foreground = cv2.threshold(
        distance_transform,
        0.7 * distance_transform.max(),
        255,
        0,
    )
    sure_foreground = sure_foreground.astype(np.uint8)

    # ----------------------------------------------------------------------
    # Step 5: Find uncertain pixels between sure foreground and background.
    # ----------------------------------------------------------------------
    unknown_region = cv2.subtract(sure_background, sure_foreground)

    # ---------------------------------------------------------------------
    # Step 6: Create watershed markers.
    #
    # Connected components marks separate foreground objects.
    # Background is shifted to label 1, while unknown pixels are set to 0.
    # ---------------------------------------------------------------------
    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    markers[unknown_region == 255] = 0

    # --------------------------------------
    # Step 7: Apply watershed segmentation.
    # --------------------------------------
    markers = cv2.watershed(img_bgr, markers)

    # ---------------------------------------------------------------------
    # Step 8: Convert watershed markers into a binary lesion mask.
    #
    # Marker values greater than 1 represent segmented foreground regions.
    # ---------------------------------------------------------------------
    mask = (markers > 1).astype(np.uint8) * 255

    roi_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    return roi_bgr, mask