"""
code/annotation/auto_annotator.py

Task 3: Automatic Annotation
-----------------------------
Orchestrates Task 1 (image already read from disk) + Task 2 (Gemini
context extraction) through your existing Stage 3/4/5 mask_engine.py
functions, and adds the two outputs that weren't first-class before:
a bounding box, and a packaged label/attributes object.

Matches your real mask_engine.py signatures:
    localize_and_preprocess(image, mask_spec)
        -> (preprocessed_gray_crop, roi)   where roi = (x, y, w, h) in
           ORIGINAL image coordinates
    generate_subject_mask(crop_bgr, mask_spec)
        -> (final_mask: bool array, sub_mask_results: list[dict])
    refine_and_generate_directional_masks(crop_bgr, raw_subject_mask, mask_spec)
        -> (refined_mask, vertical_mask, horizontal_mask)

Important: generate_subject_mask / refine_and_generate_directional_masks
both need the COLOR (BGR) crop, not the grayscale preprocessed output
from Stage 3 (GrabCut needs color/texture info). So this module crops
the original color image using the roi from localize_and_preprocess,
rather than reusing the grayscale crop for mask generation.
"""

from __future__ import annotations

import json
import mimetypes
import os
from dataclasses import dataclass, field, asdict
from typing import Optional

import cv2
import numpy as np

from code.ai.gemini_service import extract_context
from code.context.mask_context import build_mask_spec
from code.annotation.mask_engine import (
    localize_and_preprocess,
    generate_subject_mask,
    refine_and_generate_directional_masks,
)


# --- Data model --------------------------------------------------------------

@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass
class Label:
    subject: str
    attributes: dict = field(default_factory=dict)


@dataclass
class Annotation:
    image_id: str
    image_path: str
    label: Label
    bbox: Optional[BoundingBox]
    final_mask: np.ndarray
    vertical_mask: np.ndarray
    horizontal_mask: np.ndarray
    sub_masks: list            # list of {"mask","area","bbox","accepted"} from Stage 4
    confidence: float
    context: dict
    mask_spec: dict


# --- Helpers -------------------------------------------------------------

def resize_if_needed(image: np.ndarray, max_dim: int = 1200) -> tuple[np.ndarray, float]:
    """
    Downscale large images before they hit Stage 3/4 (GrabCut is slow on
    big crops — a 2MB/4000px photo can take minutes where a 1200px one
    takes seconds). Returns (possibly-resized image, scale_factor used).
    scale_factor is 1.0 if no resize was needed.
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image, 1.0

    scale = max_dim / longest
    resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def bbox_from_mask(mask: np.ndarray, roi_offset: tuple[int, int]) -> Optional[BoundingBox]:
    """Tight bbox from a boolean mask, converted to full-image coordinates."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    off_x, off_y = roi_offset

    return BoundingBox(
        x=x_min + off_x,
        y=y_min + off_y,
        width=(x_max - x_min) + 1,
        height=(y_max - y_min) + 1,
    )


def build_label(context: dict) -> Label:
    subject = context.get("subject", "unknown")
    attribute_keys = [
        "orientation", "distance", "elevation", "visibility",
        "occlusion", "background_relation", "brightness_relation",
        "distinguished_features",
    ]
    attributes = {k: context[k] for k in attribute_keys if k in context}
    return Label(subject=subject, attributes=attributes)


# --- Core Task 3 entry point ------------------------------------------------

def annotate_image(image_path: str, image_id: Optional[str] = None) -> Annotation:
    if image_id is None:
        image_id = os.path.splitext(os.path.basename(image_path))[0]

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Downscale for Stage 3/4 processing only — Gemini gets the original
    # bytes (a single API call, size isn't the bottleneck there); GrabCut
    # is the slow part and large photos make it crawl.
    working_image, scale = resize_if_needed(image)

    # Task 2: context + mask spec
    # extract_context() takes raw bytes + mime_type, not a file path.
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"

    context = extract_context(image_bytes, mime_type=mime_type)
    mask_spec = build_mask_spec(context)

    # Stage 3: ROI + preprocessed grayscale crop (roi is (x,y,w,h) in working_image coords)
    _preprocessed_gray, roi = localize_and_preprocess(working_image, mask_spec)
    x, y, w, h = roi
    color_crop = working_image[y : y + h, x : x + w]

    # Stage 4: candidate mask -> sub-masks -> validation -> merge
    raw_mask, sub_mask_results = generate_subject_mask(color_crop, mask_spec)

    # Stage 5: refine boundary + directional masks
    refined_mask, vertical_mask, horizontal_mask = refine_and_generate_directional_masks(
        color_crop, raw_mask, mask_spec
    )

    # Task 3 new pieces: bbox (working-image coords, scaled back to original) + label
    bbox_working = bbox_from_mask(refined_mask, roi_offset=(x, y))
    label = build_label(context)

    confidence = mask_spec.get("confidence", 0.0)
    if bbox_working is None:
        # No subject pixels survived Stage 4 — force low confidence so
        # this gets routed to human review at Task 4, rather than
        # silently shipping an empty annotation.
        confidence = 0.0
        bbox = None
    else:
        # Scale back up to original image pixel coordinates so the bbox
        # lines up with the full-resolution image on disk, not the
        # downscaled working copy used for speed.
        bbox = BoundingBox(
            x=int(bbox_working.x / scale),
            y=int(bbox_working.y / scale),
            width=int(bbox_working.width / scale),
            height=int(bbox_working.height / scale),
        )

    return Annotation(
        image_id=image_id,
        image_path=image_path,
        label=label,
        bbox=bbox,
        final_mask=refined_mask,
        vertical_mask=vertical_mask,
        horizontal_mask=horizontal_mask,
        sub_masks=sub_mask_results,
        confidence=confidence,
        context=context,
        mask_spec=mask_spec,
    )


def annotation_to_dict(annotation: Annotation) -> dict:
    """JSON-safe summary (drops raw mask arrays; Task 5's dataset_generator
    is what actually writes mask PNGs to disk and should replace these
    with file paths when building the final annotation JSON)."""
    d = {
        "image_id": annotation.image_id,
        "image_path": annotation.image_path,
        "label": asdict(annotation.label),
        "bbox": asdict(annotation.bbox) if annotation.bbox else None,
        "confidence": annotation.confidence,
        "sub_mask_count": len(annotation.sub_masks),
        "accepted_sub_mask_count": sum(1 for r in annotation.sub_masks if r["accepted"]),
        "context": annotation.context,
        "mask_spec": annotation.mask_spec,
    }
    return d


def draw_bbox_preview(annotation: Annotation, output_path: str) -> None:
    """Quick visual sanity check: draw the bbox on the original image and save it."""
    image = cv2.imread(annotation.image_path)
    if annotation.bbox is not None:
        b = annotation.bbox
        cv2.rectangle(image, (b.x, b.y), (b.x + b.width, b.y + b.height), (0, 255, 0), 3)
        cv2.putText(
            image, annotation.label.subject, (b.x, max(0, b.y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2,
        )
    cv2.imwrite(output_path, image)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m code.annotation.auto_annotator <image_path>")
        sys.exit(1)

    result = annotate_image(sys.argv[1])
    print(json.dumps(annotation_to_dict(result), indent=2, default=str))

    preview_path = "bbox_preview.jpg"
    draw_bbox_preview(result, preview_path)
    print(f"\nSaved bbox preview to {preview_path}") 