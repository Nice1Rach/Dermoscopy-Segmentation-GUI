#!/usr/bin/env python3
# ---------------------------
# DermAssist – Portfolio GUI
# ---------------------------
# File: gui_layout.py
# Author: Rachel Heke
# Description:
#   Professional Tkinter interface for dermoscopy image denoising, lesion
#   segmentation, method comparison, and segmentation metric evaluation.
# ------------------------------------------------------------------------
# Imported libraries
import os
import csv
import glob
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

import cv2
from PIL import Image, ImageTk

import image_processing as processing
from metrics import compute_metrics

# --------------
# Project Paths
# --------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "Sample_Data")
TRAINING_DIR = os.path.join(DATA_ROOT, "PH2 Training")
GT_DIR = os.path.join(DATA_ROOT, "PH2 Ground Truth")

# -------------------
# Output Directories
# -------------------
# All generated files are exported to the outputs folder.
from datetime import datetime

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------
# Theme Settings
# ---------------
APP_TITLE = "DermAssist"
APP_SUBTITLE = "Skin Lesion Denoising and Segmentation System"

BG_COLOR = "#F8FAFC"
HEADER_COLOR = "#0F172A"
CARD_COLOR = "#FFFFFF"
BORDER_COLOR = "#CBD5E1"
BUTTON_COLOR = "#2563EB"
BUTTON_GREEN = "#059669"
TEXT_COLOR = "#1E293B"
MUTED_TEXT = "#64748B"
CANVAS_BG = "#E2E8F0"

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 320
PANEL_WIDTH = 440
PANEL_HEIGHT = 180

# ------------------
# Application State
# ------------------
latest_dataset_summary = None
original_image = None
current_image = None
ground_truth_mask = None
main_canvas_photo = None

# ------------------
# Method Registries
# ------------------
DENOISING_METHODS = {
    "Median Filter": processing.denoise_median,
    "Gaussian Blur": processing.denoise_gaussian,
    "Bilateral Filter": processing.denoise_bilateral,
    "Hairline Removal": processing.remove_hairlines,
}

SEGMENTATION_METHODS = {
    "Otsu Thresholding": processing.segment_otsu,
    "K-Means Clustering": processing.segment_kmeans,
    "Watershed": processing.segment_watershed,
}

# -----------------
# Helper Functions
# -----------------
def create_card(parent, title):
    """Create a reusable labelled white card section."""
    frame = tk.LabelFrame(
        parent,
        text=title,
        bg=CARD_COLOR,
        fg=TEXT_COLOR,
        font=("Segoe UI", 11, "bold"),
        padx=14,
        pady=12,
        bd=1,
        relief=tk.SOLID,
    )
    frame.pack(fill=tk.X, padx=18, pady=10)
    return frame

def create_button(parent, text, command, colour=BUTTON_COLOR, width=18):
    """Create a consistent portfolio-style button."""
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=colour,
        fg="white",
        activebackground=colour,
        activeforeground="white",
        font=("Segoe UI", 10, "bold"),
        width=width,
        relief=tk.FLAT,
        padx=8,
        pady=6,
        cursor="hand2",
    )

def resize_for_canvas(image_bgr, width, height):
    """Resize a BGR image for Tkinter canvas display."""
    img_h, img_w = image_bgr.shape[:2]
    aspect = img_w / img_h

    new_w = width
    new_h = int(width / aspect)

    if new_h > height:
        new_h = height
        new_w = int(height * aspect)

    resized = cv2.resize(image_bgr, (new_w, new_h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    return ImageTk.PhotoImage(Image.fromarray(rgb))

def show_main_image(image_bgr):
    """Display the selected or denoised image in the main preview panel."""
    global main_canvas_photo

    main_canvas_photo = resize_for_canvas(image_bgr, CANVAS_WIDTH, CANVAS_HEIGHT)

    main_canvas.delete("all")
    main_canvas.create_image(
        CANVAS_WIDTH // 2,
        CANVAS_HEIGHT // 2,
        image=main_canvas_photo,
        anchor="center",
    )

def draw_panel(canvas_widget, title, image_bgr):
    """Display a result image inside one of the smaller result panels."""
    photo = resize_for_canvas(image_bgr, PANEL_WIDTH, PANEL_HEIGHT)

    canvas_widget.image = photo
    canvas_widget.delete("all")
    canvas_widget.create_image(
        PANEL_WIDTH // 2,
        PANEL_HEIGHT // 2,
        image=photo,
        anchor="center",
    )

    canvas_widget.create_rectangle(0, 0, PANEL_WIDTH, 28, fill="#0F172A", outline="")
    canvas_widget.create_text(
        10,
        14,
        text=title,
        anchor="w",
        fill="white",
        font=("Segoe UI", 9, "bold"),
    )

def show_result_grid(original_bgr, denoised_bgr, mask_gray):
    """Show original image, denoised image, mask, and overlay."""
    mask_bgr = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.7, mask_bgr, 0.3, 0)

    panels = {
        "Original": original_bgr,
        "Denoised": denoised_bgr,
        "Binary Mask": mask_bgr,
        "Segmentation Overlay": overlay,
    }

    for title, image in panels.items():
        draw_panel(result_canvases[title], title, image)

def load_binary_mask(mask_path, target_shape):
    """Load and prepare a binary ground-truth mask."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError("The selected mask could not be loaded.")

    height, width = target_shape
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return binary_mask

def format_metrics(method_name, values):
    """Format segmentation metrics for readable display."""
    return (
        f"Method: {method_name}\n\n"
        f"Precision      {values['Precision']:.3f}\n"
        f"Recall         {values['Recall']:.3f}\n"
        f"Accuracy       {values['Accuracy']:.3f}\n"
        f"Dice Score     {values['Dice']:.3f}\n"
        f"IoU / Jaccard  {values['Jaccard']:.3f}"
    )

# -----------------------
# GUI Callback Functions
# -----------------------
def load_image():
    """Load a dermoscopy image."""
    global original_image, current_image

    path = filedialog.askopenfilename(
        title="Select a dermoscopy image",
        initialdir=TRAINING_DIR,
        filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")],
    )

    if not path:
        return

    image = cv2.imread(path)

    if image is None:
        messagebox.showerror("Image Error", "The selected image could not be loaded.")
        return

    original_image = image
    current_image = image.copy()

    image_label.config(text=os.path.basename(path))
    status_label.config(text="Image loaded successfully.")
    show_main_image(original_image)

def load_ground_truth_mask():
    """Load a ground-truth segmentation mask."""
    global ground_truth_mask

    if original_image is None:
        messagebox.showwarning("No Image", "Please load an image first.")
        return

    path = filedialog.askopenfilename(
        title="Select the ground-truth mask",
        initialdir=GT_DIR,
        filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")],
    )

    if not path:
        return

    try:
        ground_truth_mask = load_binary_mask(path, original_image.shape[:2])
    except FileNotFoundError as error:
        messagebox.showerror("Mask Error", str(error))
        return

    mask_label.config(text=os.path.basename(path))
    status_label.config(text="Ground-truth mask loaded successfully.")

def apply_denoising():
    """Apply the selected denoising method."""
    global current_image

    if original_image is None:
        messagebox.showwarning("No Image", "Please load an image first.")
        return

    method_name = denoise_var.get()
    current_image = DENOISING_METHODS[method_name](original_image)

    status_label.config(text=f"Denoising applied: {method_name}")
    show_main_image(current_image)

def run_segmentation(method_name):
    """Run a segmentation method and update result panels."""
    if current_image is None:
        messagebox.showwarning("No Image", "Please load an image first.")
        return

    roi_bgr, predicted_mask = SEGMENTATION_METHODS[method_name](current_image)

    show_result_grid(
        original_bgr=original_image,
        denoised_bgr=current_image,
        mask_gray=predicted_mask,
    )

    if ground_truth_mask is not None:
        values = compute_metrics(predicted_mask, ground_truth_mask)
        metrics_label.config(text=format_metrics(method_name, values))
    else:
        metrics_label.config(
            text=f"Method: {method_name}\n\nSegmentation complete.\nLoad a ground-truth mask to calculate metrics."
        )

    status_label.config(text=f"Segmentation complete: {method_name}")

def bulk_evaluate():
    """Run dataset-wide evaluation for all segmentation methods."""
    global latest_dataset_summary

    image_paths = sorted(glob.glob(os.path.join(TRAINING_DIR, "*.bmp")))

    if not image_paths:
        messagebox.showerror("Dataset Error", f"No .bmp images found in:\n{TRAINING_DIR}")
        return

    status_label.config(text="Running dataset-wide evaluation. Please wait...")
    root.update_idletasks()

    results = {
        method: {"Precision": [], "Recall": [], "Dice": [], "Jaccard": []}
        for method in SEGMENTATION_METHODS
    }

    processed_count = 0

    for image_path in image_paths:
        image = cv2.imread(image_path)

        if image is None:
            continue

        mask_path = os.path.join(GT_DIR, os.path.basename(image_path))

        if not os.path.exists(mask_path):
            continue

        true_mask = load_binary_mask(mask_path, image.shape[:2])

        for method, function in SEGMENTATION_METHODS.items():
            _, pred_mask = function(image)
            values = compute_metrics(pred_mask, true_mask)

            for metric in results[method]:
                results[method][metric].append(values[metric])

        processed_count += 1

    summary = {
        method: {
            metric: sum(scores) / len(scores) if scores else 0
            for metric, scores in metric_data.items()
        }
        for method, metric_data in results.items()
    }

    latest_dataset_summary = summary

    status_label.config(
        text=f"Dataset evaluation complete. {processed_count} images evaluated."
    )

    show_bulk_window(summary, processed_count)

def compare_methods():
    """Compare two selected segmentation methods."""
    if current_image is None:
        messagebox.showwarning(
            "No Image",
            "Please load an image first."
        )
        return

    if ground_truth_mask is None:
        messagebox.showwarning(
            "No Ground Truth",
            "Please load a ground-truth mask."
        )
        return

    # Get the selected methods
    method_one = compare_var_one.get()
    method_two = compare_var_two.get()

    # Prevent comparing the same method
    if method_one == method_two:
        messagebox.showwarning(
            "Invalid Comparison",
            "Please select two different segmentation methods."
        )
        return

    roi_one, mask_one = SEGMENTATION_METHODS[method_one](current_image)
    roi_two, mask_two = SEGMENTATION_METHODS[method_two](current_image)

    draw_panel(compare_canvas_one, method_one, roi_one)
    draw_panel(compare_canvas_two, method_two, roi_two)

    metrics_one = compute_metrics(mask_one, ground_truth_mask)
    metrics_two = compute_metrics(mask_two, ground_truth_mask)

    show_compare_window(method_one, method_two, metrics_one, metrics_two)

# ----------------
# Workspace Reset
# ----------------
def clear_workspace():
    """
    Reset the application to its initial state.

    This clears the currently loaded image, ground-truth mask, segmentation
    results, comparison previews, metrics panel, status panel, and dropdown
    selections so the user can begin a new analysis without restarting the app.
    """
    global original_image
    global current_image
    global ground_truth_mask
    global latest_dataset_summary
    global main_canvas_photo

    if not messagebox.askyesno(
        "New Analysis",
        "This will clear the current image, mask, and results.\n\nContinue?"
    ):
        return

    original_image = None
    current_image = None
    ground_truth_mask = None
    latest_dataset_summary = None
    main_canvas_photo = None

    main_canvas.delete("all")

    for canvas in result_canvases.values():
        canvas.delete("all")
        canvas.image = None

    compare_canvas_one.delete("all")
    compare_canvas_one.image = None

    compare_canvas_two.delete("all")
    compare_canvas_two.image = None

    image_label.config(text="No image selected")
    mask_label.config(text="No ground-truth mask selected")

    metrics_label.config(
        text="Evaluation metrics will appear here after segmentation."
    )

    status_label.config(
        text="Workspace cleared. Ready to load a new image."
    )

    denoise_var.set("Median Filter")
    compare_var_one.set("Otsu Thresholding")
    compare_var_two.set("K-Means Clustering")

# --------------
# Popup Windows
# --------------
def show_bulk_window(summary, processed_count):
    """Display dataset-wide evaluation results with winner summary."""
    window = tk.Toplevel(root)
    window.title("Dataset-wide Evaluation Dashboard")
    window.geometry("760x520")
    window.configure(bg=BG_COLOR)

    best_method = max(summary, key=lambda method: summary[method]["Dice"])
    best_dice = summary[best_method]["Dice"]
    best_iou = summary[best_method]["Jaccard"]

    header = tk.Frame(window, bg=HEADER_COLOR, padx=18, pady=14)
    header.pack(fill=tk.X)

    tk.Label(
        header,
        text="Dataset-wide Evaluation",
        bg=HEADER_COLOR,
        fg="white",
        font=("Segoe UI", 18, "bold"),
    ).pack(anchor="w")

    tk.Label(
        header,
        text=f"{processed_count} images evaluated across all segmentation methods",
        bg=HEADER_COLOR,
        fg="#CBD5E1",
        font=("Segoe UI", 10),
    ).pack(anchor="w", pady=(4, 0))

    winner_frame = tk.Frame(window, bg=CARD_COLOR, padx=18, pady=14)
    winner_frame.pack(fill=tk.X, padx=16, pady=14)

    tk.Label(
        winner_frame,
        text="Best Overall Dataset Method",
        bg=CARD_COLOR,
        fg=TEXT_COLOR,
        font=("Segoe UI", 13, "bold"),
    ).pack(anchor="w")

    tk.Label(
        winner_frame,
        text=f"{best_method}",
        bg=CARD_COLOR,
        fg=BUTTON_GREEN,
        font=("Segoe UI", 16, "bold"),
    ).pack(anchor="w", pady=(4, 0))

    # Explain that the dataset winner is based on average Dice score across all
    # evaluated PH2 images, not just one selected example.
    tk.Label(
        winner_frame,
        text=(
            "Winner selected using the highest average Dice coefficient "
            "across the full dataset."
        ),
        bg=CARD_COLOR,
        fg=MUTED_TEXT,
        font=("Segoe UI", 9),
        wraplength=680,
        justify=tk.LEFT,
    ).pack(anchor="w", pady=(6, 0))

    table_frame = tk.Frame(window, bg=BG_COLOR)
    table_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=8)

    columns = ("Method", "Precision", "Recall", "Dice", "IoU")
    tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=5)

    for column in columns:
        tree.heading(column, text=column)
        tree.column(column, width=130, anchor="center")

    tree.tag_configure("best", background="#DCFCE7")
    tree.tag_configure("normal", background="white")

    for method, values in summary.items():
        tag = "best" if method == best_method else "normal"
        display_method = f"🏆 {method}" if method == best_method else method

        tree.insert(
            "",
            "end",
            values=(
                display_method,
                f"{values['Precision']:.3f}",
                f"{values['Recall']:.3f}",
                f"{values['Dice']:.3f}",
                f"{values['Jaccard']:.3f}",
            ),
            tags=(tag,),
        )

    tree.pack(fill=tk.BOTH, expand=True)

    chart_frame = tk.Frame(window, bg=CARD_COLOR, padx=14, pady=12)
    chart_frame.pack(fill=tk.X, padx=16, pady=12)

    tk.Label(
        chart_frame,
        text="Average Dice Score",
        bg=CARD_COLOR,
        fg=TEXT_COLOR,
        font=("Segoe UI", 12, "bold"),
    ).pack(anchor="w")

    for method, values in summary.items():
        dice = values["Dice"]
        bar_length = int(dice * 50)
        bar = "█" * bar_length

        tk.Label(
            chart_frame,
            text=f"{method:<22} {bar} {dice:.3f}",
            bg=CARD_COLOR,
            fg=TEXT_COLOR,
            font=("Consolas", 10),
        ).pack(anchor="w", pady=2)

    button_frame = tk.Frame(window, bg=BG_COLOR)
    button_frame.pack(fill=tk.X, padx=16, pady=(0, 14))

    create_button(
        button_frame,
        "💾 Export Results",
        export_dataset_results,
        colour=BUTTON_GREEN,
        width=20,
    ).pack(side=tk.RIGHT)

def export_dataset_results():
    """
    Export the latest dataset evaluation summary to the project's
    outputs/results directory.

    A timestamped folder is created for every export to avoid
    overwriting previous evaluation results.
    """
    # ----------------------------------------------
    # Ensure dataset evaluation has been performed.
    # ----------------------------------------------
    if latest_dataset_summary is None:
        messagebox.showwarning(
            "No Results",
            "Run dataset evaluation before exporting results."
        )
        return

    # ----------------------------------------
    # Create a unique folder for this export.
    # ----------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    export_folder = os.path.join(
        RESULTS_DIR,
        f"analysis_{timestamp}"
    )

    os.makedirs(export_folder, exist_ok=True)

    # ---------------------
    # Output CSV filename.
    # ---------------------
    csv_path = os.path.join(
        export_folder,
        "dataset_evaluation_results.csv"
    )

    # ----------------------------------
    # Write dataset evaluation metrics.
    # ----------------------------------
    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Method",
            "Precision",
            "Recall",
            "Dice",
            "IoU"
        ])

        for method, values in latest_dataset_summary.items():

            writer.writerow([
                method,
                f"{values['Precision']:.4f}",
                f"{values['Recall']:.4f}",
                f"{values['Dice']:.4f}",
                f"{values['Jaccard']:.4f}",
            ])

    # -----------------
    # Notify the user.
    # -----------------
    messagebox.showinfo(
        "Export Complete",
        f"Dataset evaluation exported successfully.\n\n"
        f"Location:\n{export_folder}"
    )

# --------------------------
# Comparison Results Window
# --------------------------
def show_compare_window(method_one, method_two, metrics_one, metrics_two):
    """
    Display a professional comparison of two segmentation methods.

    The comparison window presents evaluation metrics for two selected
    segmentation algorithms and automatically identifies the better
    performing method using the Dice coefficient.
    """
    # -------------------------
    # Create comparison window
    # -------------------------
    window = tk.Toplevel(root)
    window.title("Segmentation Method Comparison")
    window.geometry("760x500")
    window.resizable(False, False)
    window.configure(bg=BG_COLOR)

    # -----------------------------
    # Determine the overall winner
    # -----------------------------
    dice_one = metrics_one["Dice"]
    dice_two = metrics_two["Dice"]

    if dice_one > dice_two:
        winner = method_one
        winner_score = dice_one
    elif dice_two > dice_one:
        winner = method_two
        winner_score = dice_two
    else:
        winner = "Tie Between Both Methods"
        winner_score = dice_one

    # -------
    # Header
    # -------
    header = tk.Frame(window, bg=HEADER_COLOR, padx=20, pady=16)
    header.pack(fill=tk.X)

    tk.Label(
        header,
        text="Segmentation Method Comparison",
        bg=HEADER_COLOR,
        fg="white",
        font=("Segoe UI", 17, "bold"),
    ).pack(anchor="w")

    tk.Label(
        header,
        text=f"{method_one}   vs   {method_two}",
        bg=HEADER_COLOR,
        fg="#CBD5E1",
        font=("Segoe UI", 10),
    ).pack(anchor="w")

    # ---------------
    # Winner Summary
    # ---------------
    summary = tk.Frame(window, bg=CARD_COLOR, padx=16, pady=14)
    summary.pack(fill=tk.X, padx=16, pady=12)

    tk.Label(
        summary,
        text="Best Method for This Image",
        bg=CARD_COLOR,
        fg=TEXT_COLOR,
        font=("Segoe UI", 12, "bold"),
    ).pack(anchor="w")

    tk.Label(
        summary,
        text=winner,
        bg=CARD_COLOR,
        fg=BUTTON_GREEN,
        font=("Segoe UI", 15, "bold"),
    ).pack(anchor="w")

    tk.Label(
        summary,
        text=f"Dice Score: {winner_score:.3f}",
        bg=CARD_COLOR,
        fg=MUTED_TEXT,
        font=("Segoe UI", 10),
    ).pack(anchor="w")

    # --------------
    # Metrics Table
    # --------------
    table_frame = tk.Frame(window, bg=BG_COLOR)
    table_frame.pack(fill=tk.BOTH, expand=True, padx=16)

    columns = ("Metric", method_one, method_two)

    tree = ttk.Treeview(
        table_frame,
        columns=columns,
        show="headings",
        height=5,
    )

    for column in columns:
        tree.heading(column, text=column)
        tree.column(column, width=220, anchor="center")

    tree.pack(fill=tk.BOTH, expand=True)

    for metric in ["Precision", "Recall", "Accuracy", "Dice", "Jaccard"]:

        tree.insert(
            "",
            "end",
            values=(
                metric,
                f"{metrics_one[metric]:.3f}",
                f"{metrics_two[metric]:.3f}",
            ),
        )

    # ---------------
    # Interpretation
    # ---------------
    # This explains that the comparison result applies only to the currently
    # selected image. The dataset-wide evaluation should be used to decide the
    # best overall method across all PH2 images.
    tk.Label(
        window,
        text=(
            f"Interpretation:\n\n"
            f"{winner} achieved the highest Dice coefficient for this selected image. "
            f"This indicates the strongest overlap between the predicted lesion "
            f"segmentation and the ground-truth mask for this image only.\n\n"
            f"Note: This does not necessarily mean it is the best method across "
            f"the full dataset. Use Dataset Evaluation to identify the strongest "
            f"overall method."
        ),
        bg=BG_COLOR,
        fg=TEXT_COLOR,
        justify=tk.LEFT,
        wraplength=700,
        font=("Segoe UI", 10),
    ).pack(anchor="w", padx=18, pady=14)

# ------------------------------
# Scrollable Application Window
# ------------------------------
root = tk.Tk()
root.title(f"{APP_TITLE} - Portfolio Application")
root.geometry("1000x760")
root.configure(bg=BG_COLOR)

container = tk.Frame(root, bg=BG_COLOR)
container.pack(fill=tk.BOTH, expand=True)

scroll_canvas = tk.Canvas(container, bg=BG_COLOR, highlightthickness=0)
scrollbar = ttk.Scrollbar(container, orient="vertical", command=scroll_canvas.yview)

scrollable_frame = tk.Frame(scroll_canvas, bg=BG_COLOR)

scrollable_frame.bind(
    "<Configure>",
    lambda event: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")),
)

scroll_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
scroll_canvas.configure(yscrollcommand=scrollbar.set)

scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

root.bind_all(
    "<MouseWheel>",
    lambda event: scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"),
)

# ---------------
# Header Section
# ---------------
header = tk.Frame(scrollable_frame, bg=HEADER_COLOR, padx=22, pady=20)
header.pack(fill=tk.X)

tk.Label(
    header,
    text=APP_TITLE,
    bg=HEADER_COLOR,
    fg="white",
    font=("Segoe UI", 24, "bold"),
).pack(anchor="w")

tk.Label(
    header,
    text=APP_SUBTITLE,
    bg=HEADER_COLOR,
    fg="#CBD5E1",
    font=("Segoe UI", 12),
).pack(anchor="w", pady=(4, 0))

# ---------------------------------
# Image and Ground Truth Selection
# ---------------------------------
file_card = create_card(scrollable_frame, "Image and Ground Truth")

# ----------------
# Row 1 - Buttons
# ----------------
create_button(
    file_card,
    "📂 Import Image",
    load_image,
    width=18,
).grid(row=0, column=0, padx=8, pady=8)

create_button(
    file_card,
    "🩻 Load GT Mask",
    load_ground_truth_mask,
    width=18,
).grid(row=0, column=1, padx=8, pady=8)

create_button(
    file_card,
    "🔄 New Analysis",
    clear_workspace,
    colour="#DC2626",
    width=18,
).grid(row=0, column=2, padx=8, pady=8)

# --------------------------
# Row 2 - Image Information
# --------------------------
tk.Label(
    file_card,
    text="Selected Image:",
    bg=CARD_COLOR,
    fg=TEXT_COLOR,
    font=("Segoe UI", 10, "bold"),
).grid(row=1, column=0, sticky="w", padx=8, pady=(12,2))

image_label = tk.Label(
    file_card,
    text="No image selected",
    bg=CARD_COLOR,
    fg=MUTED_TEXT,
    font=("Segoe UI", 10),
)

image_label.grid(
    row=1,
    column=1,
    columnspan=2,
    sticky="w",
    padx=8,
)

# ---------------------------------
# Row 3 - Ground Truth Information
# ---------------------------------
tk.Label(
    file_card,
    text="Ground Truth:",
    bg=CARD_COLOR,
    fg=TEXT_COLOR,
    font=("Segoe UI", 10, "bold"),
).grid(row=2, column=0, sticky="w", padx=8, pady=(10,6))

mask_label = tk.Label(
    file_card,
    text="No ground-truth mask selected",
    bg=CARD_COLOR,
    fg=MUTED_TEXT,
    font=("Segoe UI", 10),
)

mask_label.grid(
    row=2,
    column=1,
    columnspan=2,
    sticky="w",
    padx=8,
)

# -------------------
# Denoising Controls
# -------------------
denoise_card = create_card(scrollable_frame, "Pre-processing")

denoise_var = tk.StringVar(value="Median Filter")

tk.Label(
    denoise_card,
    text="Denoising Method:",
    bg=CARD_COLOR,
    fg=TEXT_COLOR,
    font=("Segoe UI", 10, "bold"),
).pack(side=tk.LEFT, padx=8)

ttk.Combobox(
    denoise_card,
    textvariable=denoise_var,
    values=list(DENOISING_METHODS.keys()),
    state="readonly",
    width=28,
).pack(side=tk.LEFT, padx=8)

create_button(denoise_card, "Apply Denoising", apply_denoising).pack(side=tk.LEFT, padx=8)

# -------------------
# Main Image Preview
# -------------------
preview_card = create_card(scrollable_frame, "Image Preview")

main_canvas = tk.Canvas(
    preview_card,
    width=CANVAS_WIDTH,
    height=CANVAS_HEIGHT,
    bg=CANVAS_BG,
    highlightthickness=1,
    highlightbackground=BORDER_COLOR,
)
main_canvas.pack(padx=6, pady=6)

# ----------------------
# Segmentation Controls
# ----------------------
segmentation_card = create_card(scrollable_frame, "Segmentation")

for method_name in SEGMENTATION_METHODS:
    create_button(
        segmentation_card,
        method_name,
        lambda selected=method_name: run_segmentation(selected),
        width=20,
    ).pack(side=tk.LEFT, padx=8, pady=6)

create_button(
    segmentation_card,
    "Dataset Evaluation",
    bulk_evaluate,
    colour=BUTTON_GREEN,
    width=20,
).pack(side=tk.RIGHT, padx=8, pady=6)

# ---------------------------
# Segmentation Result Panels
# ---------------------------
results_card = create_card(scrollable_frame, "Segmentation Results")

result_canvases = {}

for index, name in enumerate(["Original", "Denoised", "Binary Mask", "Segmentation Overlay"]):
    row, col = divmod(index, 2)

    canvas = tk.Canvas(
        results_card,
        width=PANEL_WIDTH,
        height=PANEL_HEIGHT,
        bg=CANVAS_BG,
        highlightthickness=1,
        highlightbackground=BORDER_COLOR,
    )

    canvas.grid(row=row, column=col, padx=8, pady=8)
    result_canvases[name] = canvas

# ------------------
# Method Comparison
# ------------------
comparison_card = create_card(scrollable_frame, "Compare Segmentation Methods")

compare_var_one = tk.StringVar(value="Otsu Thresholding")
compare_var_two = tk.StringVar(value="K-Means Clustering")

ttk.Combobox(
    comparison_card,
    textvariable=compare_var_one,
    values=list(SEGMENTATION_METHODS.keys()),
    state="readonly",
    width=24,
).pack(side=tk.LEFT, padx=8)

ttk.Combobox(
    comparison_card,
    textvariable=compare_var_two,
    values=list(SEGMENTATION_METHODS.keys()),
    state="readonly",
    width=24,
).pack(side=tk.LEFT, padx=8)

create_button(comparison_card, "Compare Methods", compare_methods).pack(side=tk.LEFT, padx=8)

comparison_canvas_card = create_card(scrollable_frame, "Comparison Preview")

compare_canvas_one = tk.Canvas(
    comparison_canvas_card,
    width=PANEL_WIDTH,
    height=PANEL_HEIGHT,
    bg=CANVAS_BG,
    highlightthickness=1,
    highlightbackground=BORDER_COLOR,
)
compare_canvas_one.pack(side=tk.LEFT, padx=8, pady=8)

compare_canvas_two = tk.Canvas(
    comparison_canvas_card,
    width=PANEL_WIDTH,
    height=PANEL_HEIGHT,
    bg=CANVAS_BG,
    highlightthickness=1,
    highlightbackground=BORDER_COLOR,
)
compare_canvas_two.pack(side=tk.LEFT, padx=8, pady=8)

# -------------------
# Metrics and Status
# -------------------
bottom_card = create_card(scrollable_frame, "Evaluation and Status")

metrics_label = tk.Label(
    bottom_card,
    text="Evaluation metrics will appear here after segmentation.",
    bg="#F1F5F9",
    fg=TEXT_COLOR,
    font=("Consolas", 10),
    justify=tk.LEFT,
    anchor="nw",
    padx=14,
    pady=14,
    width=50,
    height=8,
)
metrics_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8)

status_label = tk.Label(
    bottom_card,
    text="Ready. Load a dermoscopy image to begin.",
    bg="#F1F5F9",
    fg=MUTED_TEXT,
    font=("Segoe UI", 10),
    justify=tk.LEFT,
    anchor="nw",
    padx=14,
    pady=14,
    width=50,
    height=8,
)
status_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8)

# -------
# Footer
# -------
footer = tk.Frame(scrollable_frame, bg=BG_COLOR, pady=16)
footer.pack(fill=tk.X)

tk.Label(
    footer,
    text="DermAssist Portfolio Project • Rachel Heke • Python | Tkinter | OpenCV",
    bg=BG_COLOR,
    fg=MUTED_TEXT,
    font=("Segoe UI", 9),
).pack()

# ------------------
# Start Application
# ------------------
root.mainloop()