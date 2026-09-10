"""
Dataset generator — Stage 6: save annotation JSON + build the dataset
folder structure from the mentor doc (Section 4):

    dataset/
        images/<image_id>.jpg
        masks/
            final_subject/<image_id>.png
            vertical_masks/<image_id>.png
            horizontal_masks/<image_id>.png
            sub_masks/<image_id>/part_0.png, part_1.png, ...
        annotations/<image_id>.json
        splits/train.txt, val.txt, test.txt

This ties together Stages 1-5: for one image, it runs the full pipeline
(Gemini context -> mask spec -> localization/preprocessing -> subject
mask -> refinement -> directional masks) and writes everything to disk
in the format Stage 7 (manual benchmark / IoU comparison) and eventual
model training will expect.
"""

import json
import os
import random
import uuid
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from code.ai.gemini_service import extract_context
from code.context.mask_context import build_mask_spec
from code.annotation.mask_engine import (
    localize_subject_roi,
    adaptive_preprocess,
    generate_subject_mask,
    refine_and_generate_directional_masks,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _dataset_paths(dataset_root: str) -> dict:
    root = Path(dataset_root)
    paths = {
        "root": root,
        "images": root / "images",
        "final_subject": root / "masks" / "final_subject",
        "vertical_masks": root / "masks" / "vertical_masks",
        "horizontal_masks": root / "masks" / "horizontal_masks",
        "sub_masks": root / "masks" / "sub_masks",
        "annotations": root / "annotations",
        "splits": root / "splits",
    }
    for p in paths.values():
        if p != root:
            p.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    return paths


def _mime_type_for(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


def generate_dataset_entry(
    image_path: str, dataset_root: str = "dataset", image_id: Optional[str] = None
) -> dict:
    """
    Run the full Stage 1-5 pipeline on one image and save the result into
    the dataset folder structure.

    Args:
        image_path: path to the source image.
        dataset_root: root folder for the dataset (created if missing).
        image_id: optional explicit id. If omitted, a short unique id is
            generated so re-running on the same filename doesn't clobber
            a previous entry.

    Returns:
        The annotation dict that was also written to
        dataset/annotations/<image_id>.json.
    """
    paths = _dataset_paths(dataset_root)

    if image_id is None:
        image_id = f"{Path(image_path).stem}_{uuid.uuid4().hex[:8]}"

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime_type = _mime_type_for(image_path)

    # --- Stages 1-2 ---
    context = extract_context(image_bytes, mime_type)
    mask_spec = build_mask_spec(context)

    # --- Stage 3 ---
    x, y, w, h = localize_subject_roi(image, mask_spec)
    crop = image[y : y + h, x : x + w]

    # --- Stage 4 ---
    final_mask, sub_mask_results = generate_subject_mask(crop, mask_spec)
    accepted_sub_masks = [r for r in sub_mask_results if r["accepted"]]

    # --- Stage 5 ---
    refined_mask, vertical_mask, horizontal_mask = refine_and_generate_directional_masks(
        crop, final_mask, mask_spec
    )

    # --- Save image (copy of the source, into dataset/images/) ---
    image_out_path = paths["images"] / f"{image_id}{Path(image_path).suffix.lower()}"
    cv2.imwrite(str(image_out_path), image)

    # --- Save masks ---
    final_subject_path = paths["final_subject"] / f"{image_id}.png"
    cv2.imwrite(str(final_subject_path), refined_mask.astype(np.uint8) * 255)

    vertical_path = paths["vertical_masks"] / f"{image_id}.png"
    cv2.imwrite(str(vertical_path), vertical_mask.astype(np.uint8) * 255)

    horizontal_path = paths["horizontal_masks"] / f"{image_id}.png"
    cv2.imwrite(str(horizontal_path), horizontal_mask.astype(np.uint8) * 255)

    sub_mask_dir = paths["sub_masks"] / image_id
    sub_mask_dir.mkdir(parents=True, exist_ok=True)
    sub_mask_paths = []
    for i, r in enumerate(accepted_sub_masks):
        part_path = sub_mask_dir / f"part_{i}.png"
        cv2.imwrite(str(part_path), r["mask"].astype(np.uint8) * 255)
        sub_mask_paths.append(
            {
                "path": str(part_path.relative_to(paths["root"])).replace("\\", "/"),
                "area": r["area"],
                "bbox": r["bbox"],
            }
        )

    # --- Build and save annotation JSON (per doc Section 4 example) ---
    annotation = {
        "image_id": image_id,
        "source_image": str(image_out_path.relative_to(paths["root"])).replace(
            "\\", "/"
        ),
        "roi": {"x": x, "y": y, "w": w, "h": h},
        "subject": mask_spec["subject"],
        "orientation": mask_spec["orientation"],
        "distance": mask_spec["distance"],
        "elevation": mask_spec["expected_elevation"],
        "visibility": mask_spec["visibility"],
        "occlusion": mask_spec["occlusion"],
        "masks": {
            "final_subject": str(
                final_subject_path.relative_to(paths["root"])
            ).replace("\\", "/"),
            "vertical": str(vertical_path.relative_to(paths["root"])).replace(
                "\\", "/"
            ),
            "horizontal": str(horizontal_path.relative_to(paths["root"])).replace(
                "\\", "/"
            ),
        },
        "sub_mask_count": len(sub_mask_paths),
        "sub_masks": sub_mask_paths,
        "confidence": mask_spec["confidence"],
    }

    annotation_path = paths["annotations"] / f"{image_id}.json"
    with open(annotation_path, "w", encoding="utf-8") as f:
        json.dump(annotation, f, indent=2)

    return annotation


def build_dataset_from_folder(
    source_dir: str,
    dataset_root: str = "dataset",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> List[str]:
    """
    Run generate_dataset_entry() on every image in source_dir, then
    randomly assign the resulting image_ids into train/val/test splits
    (default 70/15/15, per doc Section 5) and write
    dataset/splits/{train,val,test}.txt.

    Returns the list of image_ids that were generated.
    """
    source = Path(source_dir)
    image_files = sorted(
        p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    image_ids = []
    for image_file in image_files:
        try:
            annotation = generate_dataset_entry(str(image_file), dataset_root)
            image_ids.append(annotation["image_id"])
            print(f"  processed: {image_file.name} -> {annotation['image_id']}")
        except Exception as exc:
            # Don't let one bad image kill the whole batch — flag it and
            # keep going, matching the doc's "flag sample for review"
            # guidance for validation failures.
            print(f"  FAILED: {image_file.name} -> {exc}")

    rng = random.Random(seed)
    shuffled = image_ids[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train : n_train + n_val]
    test_ids = shuffled[n_train + n_val :]

    paths = _dataset_paths(dataset_root)
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        split_path = paths["splits"] / f"{name}.txt"
        with open(split_path, "w", encoding="utf-8") as f:
            f.write("\n".join(ids))

    print(
        f"\nSplit: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test"
    )

    return image_ids 