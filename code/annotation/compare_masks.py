"""
Benchmark comparison — Stage 7: compare the pipeline's automatic subject
mask against a manually-traced ground truth mask (exported from Roboflow
as COCO Segmentation), using IoU and Dice.

Usage:
    python -m code.annotation.compare_masks <annotation_json> <coco_json>

Where:
    <annotation_json> is dataset/annotations/<image_id>.json (produced by
        Stage 6's generate_dataset_entry())
    <coco_json> is Roboflow's exported _annotations.coco.json
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def load_ground_truth_mask(coco_json_path: str) -> np.ndarray:
    """
    Rasterize the (first image's) polygon annotations from a Roboflow
    COCO Segmentation export into a full-image-size boolean mask.
    """
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    if not coco.get("images"):
        raise ValueError("COCO json has no images")

    image_info = coco["images"][0]
    image_id = image_info["id"]
    width, height = image_info["width"], image_info["height"]

    canvas = np.zeros((height, width), dtype=np.uint8)

    matching = [a for a in coco.get("annotations", []) if a["image_id"] == image_id]
    if not matching:
        raise ValueError("No annotations found for this image in the COCO json")

    for ann in matching:
        for seg in ann.get("segmentation", []):
            pts = np.array(seg, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(canvas, [pts], 255)

    return canvas > 0, (width, height)


def load_predicted_mask_full_image(
    annotation_json_path: str, image_size: tuple
) -> np.ndarray:
    """
    Load our pipeline's final_subject mask (which only covers the cropped
    ROI) and paste it into a full-image-size canvas at the correct
    position, so it's directly comparable to the ground truth mask.
    """
    with open(annotation_json_path, "r", encoding="utf-8") as f:
        annotation = json.load(f)

    dataset_root = Path(annotation_json_path).parent.parent  # dataset/annotations/.. -> dataset/
    mask_path = dataset_root / annotation["masks"]["final_subject"]

    crop_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if crop_mask is None:
        raise ValueError(f"Could not read predicted mask: {mask_path}")
    crop_mask = crop_mask > 0

    roi = annotation["roi"]
    width, height = image_size

    canvas = np.zeros((height, width), dtype=bool)
    y0, x0 = roi["y"], roi["x"]
    y1, x1 = y0 + roi["h"], x0 + roi["w"]

    # Clip in case the ROI runs slightly past the image bounds.
    y1 = min(y1, height)
    x1 = min(x1, width)
    ch, cw = y1 - y0, x1 - x0

    canvas[y0:y1, x0:x1] = crop_mask[:ch, :cw]

    return canvas


def compute_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    return intersection / union if union else 1.0


def compute_dice(pred: np.ndarray, truth: np.ndarray) -> float:
    intersection = np.logical_and(pred, truth).sum()
    denom = pred.sum() + truth.sum()
    return (2 * intersection / denom) if denom else 1.0


def main(annotation_json_path: str, coco_json_path: str):
    ground_truth, image_size = load_ground_truth_mask(coco_json_path)
    predicted = load_predicted_mask_full_image(annotation_json_path, image_size)

    iou = compute_iou(predicted, ground_truth)
    dice = compute_dice(predicted, ground_truth)

    intersection = np.logical_and(predicted, ground_truth).sum()
    pred_only = predicted.sum() - intersection  # false positives (over-segmentation)
    truth_only = ground_truth.sum() - intersection  # false negatives (missed area)

    print(f"Image size: {image_size[0]}x{image_size[1]}")
    print(f"Ground truth pixels: {ground_truth.sum()}")
    print(f"Predicted pixels:    {predicted.sum()}")
    print(f"Overlap (intersection): {intersection}")
    print()
    print(f"IoU:  {iou:.4f}")
    print(f"Dice: {dice:.4f}")
    print()
    print(f"Over-segmented (predicted but not in ground truth): {pred_only} px")
    print(f"Under-segmented (in ground truth but missed):        {truth_only} px")

    # Save a visual diff for inspection: green = correct overlap,
    # red = missed (under-segmented), blue = extra (over-segmented)
    diff = np.zeros((*image_size[::-1], 3), dtype=np.uint8)
    diff[np.logical_and(predicted, ground_truth)] = (0, 255, 0)
    diff[np.logical_and(ground_truth, ~predicted)] = (0, 0, 255)
    diff[np.logical_and(predicted, ~ground_truth)] = (255, 0, 0)
    cv2.imwrite("benchmark_diff.jpg", diff)
    print("\nSaved benchmark_diff.jpg (green=correct, red=missed, blue=extra)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python -m code.annotation.compare_masks "
            "<annotation_json> <coco_json>"
        )
    main(sys.argv[1], sys.argv[2]) 