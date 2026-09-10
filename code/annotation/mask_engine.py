"""
Mask engine — Stage 3 (subject localization, adaptive preprocessing) and
Stage 4 (candidate masks, sub-masks, contextual validation, merge).

This is the pixel-level layer. Everything before this (gemini_service,
mask_context) only produced JSON — this module actually touches image
arrays.

Design note (per doc Section 14): Gemini stays the semantic reasoning
layer. It does NOT return pixel coordinates. Subject localization here is
a deliberately simple heuristic for the PoC — it uses the *distance* and
*elevation* fields from the Mask Context Specification to guess a
reasonable region of interest. This is a placeholder that should be
replaced with a real detector/segmentation model (e.g. SAM) once the
rest of the pipeline (Stages 5-6) is working end to end — swapping this
one function out shouldn't require touching anything downstream.
"""

from typing import List, Tuple

import cv2
import numpy as np

# (x_fraction, y_fraction, w_fraction, h_fraction) of the full image,
# centered — i.e. how much of the frame we expect the subject to occupy
# based on Gemini's reported distance. These are PoC starting points;
# tune against the benchmark in Stage 7.
_DISTANCE_ROI_FRACTIONS = {
    "close": (0.05, 0.05, 0.90, 0.90),
    "mid_range": (0.15, 0.15, 0.70, 0.70),
    "far": (0.30, 0.30, 0.40, 0.40),
    "unknown": (0.10, 0.10, 0.80, 0.80),
}


def localize_subject_roi(
    image: np.ndarray, mask_spec: dict
) -> Tuple[int, int, int, int]:
    """
    Return a rough (x, y, w, h) region of interest for the subject.

    This is intentionally simple: a centered box sized according to the
    reported distance. It does not attempt per-object detection yet —
    that's the natural place to plug in a real detector later.
    """
    h, w = image.shape[:2]
    distance = mask_spec.get("distance", "unknown")
    fx, fy, fw, fh = _DISTANCE_ROI_FRACTIONS.get(
        distance, _DISTANCE_ROI_FRACTIONS["unknown"]
    )

    x = int(w * fx)
    y = int(h * fy)
    roi_w = int(w * fw)
    roi_h = int(h * fh)

    return x, y, roi_w, roi_h


def adaptive_preprocess(image: np.ndarray, mask_spec: dict) -> np.ndarray:
    """
    Prepare the image for candidate mask generation (Stage 4), adapting
    the preprocessing to what Gemini reported about contrast/lighting.

    Returns a single-channel (grayscale) image, ready for edge detection.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    contrast_mode = str(mask_spec.get("contrast_mode", "unknown")).lower()

    # If the subject and background have weak contrast, boost local
    # contrast before edge detection or the subject's edges may be too
    # faint for Canny to pick up.
    if "low" in contrast_mode:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    # Light denoise before edge detection either way — this mirrors the
    # preprocess() step from the earlier coding guide, kept here so this
    # module owns the full preprocessing responsibility.
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    return gray


def localize_and_preprocess(
    image: np.ndarray, mask_spec: dict
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Convenience wrapper: get the ROI, crop the image to it, and run
    adaptive preprocessing on the crop.

    Returns:
        (preprocessed_grayscale_crop, roi) where roi is (x, y, w, h) in
        the ORIGINAL image's coordinate space — you'll need this later to
        map any mask found in the crop back onto the full image.
    """
    x, y, w, h = localize_subject_roi(image, mask_spec)
    crop = image[y : y + h, x : x + w]
    preprocessed = adaptive_preprocess(crop, mask_spec)
    return preprocessed, (x, y, w, h)


# ---------------------------------------------------------------------------
# Stage 4: candidate masks, sub-masks, contextual validation, merge
# ---------------------------------------------------------------------------


def generate_candidate_mask(
    crop_bgr: np.ndarray, margin_fraction: float = 0.05, iterations: int = 5
) -> np.ndarray:
    """
    Turn a color crop into a solid binary candidate mask using GrabCut,
    with a second refinement pass to recover low-contrast parts (like
    dark tires against dark shadow) that the first pass tends to miss.

    We tried a pure edge-detection approach (Canny -> close -> fill)
    first, but on real photos with busy backgrounds (gravel, foliage,
    shadows) it reliably fails: background edges chain together with the
    subject's outline during the closing step, and the whole ROI gets
    swallowed into one "blob." That's a textbook case of the
    "background leakage" failure mode the doc's benchmark section (IoU/
    Dice evaluation) is designed to catch.

    GrabCut is far more robust: it uses color/texture statistics, not
    just edges, and iteratively refines a foreground/background split
    starting from a rectangle. But it has its own known weakness: very
    low-contrast regions (e.g. dark tires sitting on/near dark shadow)
    often get classified as background in a single pass, since GrabCut's
    color model can't easily tell them apart. The refinement pass below
    targets exactly that case for ground-level subjects.

    Returns a boolean array, same H x W as the crop.
    """
    h, w = crop_bgr.shape[:2]
    margin_x = max(1, int(w * margin_fraction))
    margin_y = max(1, int(h * margin_fraction))
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        crop_bgr, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT
    )

    candidate = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)

    # --- Refinement pass: recover low-contrast parts below the main body ---
    ys, xs = np.where(candidate)
    if len(xs) > 0:
        x0, x1 = int(xs.min()), int(xs.max())
        body_bottom = int(ys.max())

        # A band just below the detected body, within its horizontal
        # span — this is where wheels/tires typically sit for a
        # ground-level subject. Height is a PoC heuristic (15% of crop
        # height); tune against the benchmark once you have one.
        band_top = body_bottom
        band_bottom = min(h, body_bottom + int(0.15 * h))

        if band_bottom > band_top:
            refined_mask = mask.copy()
            band = refined_mask[band_top:band_bottom, x0 : x1 + 1]
            # Anything GrabCut called "probably background" in this band
            # gets upgraded to "probably foreground" — we're not
            # forcing it to definite foreground, just giving the second
            # pass a more generous prior to work with in exactly the
            # region where misclassified tires are likely to be.
            band[band == cv2.GC_PR_BGD] = cv2.GC_PR_FGD
            refined_mask[band_top:band_bottom, x0 : x1 + 1] = band

            bgd_model2 = np.zeros((1, 65), np.float64)
            fgd_model2 = np.zeros((1, 65), np.float64)
            cv2.grabCut(
                crop_bgr,
                refined_mask,
                None,
                bgd_model2,
                fgd_model2,
                3,
                cv2.GC_INIT_WITH_MASK,
            )
            candidate = (refined_mask == cv2.GC_FGD) | (
                refined_mask == cv2.GC_PR_FGD
            )

    return candidate.astype(np.uint8) > 0


def split_into_sub_masks(candidate_mask: np.ndarray) -> List[np.ndarray]:
    """
    Split a candidate mask into its disconnected components.

    This matters because a subject's visible parts are often not one
    connected blob (e.g. a wheel separated from the body by a shadow, or
    a mirror separated by a gap) — see doc Step 10 / Section on
    disconnected sub-masks. Each returned mask is a separate boolean
    array, same shape as the input, containing only that one component.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=8
    )

    sub_masks = []
    # label 0 is always the background — skip it.
    for label in range(1, num_labels):
        sub_masks.append(labels == label)

    return sub_masks


def validate_sub_masks(
    sub_masks: List[np.ndarray],
    mask_spec: dict,
    min_area_fraction: float = 0.003,
) -> List[dict]:
    """
    Score each sub-mask and decide whether it's plausibly part of the
    subject, vs. background noise.

    This is a PoC-level filter (see doc Step 9 / Section on candidate
    filtering): reject anything too small relative to the ROI. Real
    validation (ROI overlap scoring, feature matching against
    distinguished_features, position checks) is a natural next
    refinement once this baseline is working and you have benchmark
    data to tune against.

    Returns a list of dicts, one per sub-mask:
        {"mask": <bool array>, "area": int, "bbox": (x, y, w, h),
         "accepted": bool}
    """
    if not sub_masks:
        return []

    total_area = sub_masks[0].size
    min_area = total_area * min_area_fraction

    results = []
    for mask in sub_masks:
        area = int(mask.sum())
        ys, xs = np.where(mask)
        if len(xs) == 0:
            bbox = (0, 0, 0, 0)
        else:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)

        accepted = area >= min_area

        results.append(
            {"mask": mask, "area": area, "bbox": bbox, "accepted": accepted}
        )

    return results


def merge_masks(validated_sub_masks: List[dict]) -> np.ndarray:
    """
    OR together every accepted sub-mask into one final subject mask.

    Rejected sub-masks (background noise) are deliberately excluded —
    this is the step that prevents unrelated background components from
    ending up in the training label.
    """
    accepted = [r["mask"] for r in validated_sub_masks if r["accepted"]]

    if not accepted:
        return np.zeros_like(validated_sub_masks[0]["mask"], dtype=bool)

    merged = np.zeros_like(accepted[0], dtype=bool)
    for mask in accepted:
        merged |= mask

    return merged


def generate_subject_mask(
    crop_bgr: np.ndarray, mask_spec: dict
) -> Tuple[np.ndarray, List[dict]]:
    """
    Full Stage 4 pipeline: color crop -> candidate mask (GrabCut) ->
    sub-masks -> validation -> merged final mask.

    Note: this takes the CROP in color (BGR), not the grayscale
    preprocessed output from Stage 3 — GrabCut needs color/texture
    information to separate foreground from background. The grayscale
    preprocessed output is still useful later, for Stage 5's directional
    edge masks.

    Returns:
        (final_mask, sub_mask_results) — final_mask is a boolean array
        the same H x W as crop_bgr; sub_mask_results is the full list
        from validate_sub_masks() (useful for Stage 6's annotation JSON,
        which records sub_mask_count and per-part info).
    """
    candidate = generate_candidate_mask(crop_bgr)
    sub_masks = split_into_sub_masks(candidate)
    validated = validate_sub_masks(sub_masks, mask_spec)
    final_mask = merge_masks(validated)
    return final_mask, validated


# ---------------------------------------------------------------------------
# Stage 5: morphological refinement + directional (vertical/horizontal) masks
# ---------------------------------------------------------------------------


def refine_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Smooth the subject mask's boundary before it becomes a training label.

    GrabCut boundaries are often a bit jagged pixel-to-pixel. We apply:
      - opening (erode then dilate): removes small noisy protrusions
        sticking out of the mask
      - closing (dilate then erode): fills small holes/gaps inside the
        mask

    This does NOT try to fix wrong regions (e.g. the missing rear wheel
    from Stage 4) — it only cleans up the boundary of whatever region
    was already accepted. Wrong-region fixes belong in Stage 4's
    candidate/validation logic, tuned against real benchmark data.
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask_u8 = mask.astype(np.uint8) * 255

    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    return closed > 0


def generate_directional_masks(
    crop_bgr: np.ndarray,
    subject_mask: np.ndarray,
    mask_spec: dict,
    threshold: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate separate vertical-edge and horizontal-edge masks, restricted
    to pixels inside the (refined) subject mask.

    Doing this INSIDE the subject mask only (rather than on the whole
    crop) matters: it prevents strong background edges — a fence line,
    a horizon, gravel texture — from leaking into what's supposed to be
    a subject-only directional label.

    Uses Sobel gradients: a strong horizontal intensity change (gx)
    corresponds mainly to a vertical edge (e.g. the side of a car body);
    a strong vertical intensity change (gy) corresponds mainly to a
    horizontal edge (e.g. the roofline, the bottom of the bumper).

    Respects mask_spec's use_vertical_edges / use_horizontal_edges flags
    — if a direction is turned off, its mask comes back all-False rather
    than being computed.

    Returns:
        (vertical_mask, horizontal_mask) — both boolean arrays, same
        H x W as crop_bgr.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    vertical = np.zeros_like(subject_mask, dtype=bool)
    horizontal = np.zeros_like(subject_mask, dtype=bool)

    if mask_spec.get("use_vertical_edges", True):
        vertical = (np.abs(gx) > threshold) & subject_mask

    if mask_spec.get("use_horizontal_edges", True):
        horizontal = (np.abs(gy) > threshold) & subject_mask

    return vertical, horizontal


def refine_and_generate_directional_masks(
    crop_bgr: np.ndarray, raw_subject_mask: np.ndarray, mask_spec: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience wrapper for the full Stage 5 pipeline: refine the
    subject mask's boundary, then generate directional masks from the
    refined result.

    Returns:
        (refined_mask, vertical_mask, horizontal_mask)
    """
    refined = refine_mask(raw_subject_mask)
    vertical, horizontal = generate_directional_masks(crop_bgr, refined, mask_spec)
    return refined, vertical, horizontal 