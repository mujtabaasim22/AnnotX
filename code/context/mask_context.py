"""
Mask Context Specification (Stage 2).

Converts the raw Gemini context (from code/ai/gemini_service.py) into an
explicit set of constraints for the pixel-level CV engine (Stage 3+:
subject localization, candidate masks, sub-masks, merging).

Gemini's job stops at "here is what I understand about the image."
This module's job is "here is exactly how the CV layer should use that
understanding" — a clean boundary between the semantic reasoning layer
and the pixel-processing layer.
"""

from typing import Any


# Fields we treat as "the model didn't really know" when scoring confidence.
_UNKNOWN_VALUES = {"unknown", "unclear", "n/a", "", None}


def _is_known(value: Any) -> bool:
    """Return True if a value contains useful information."""
    if isinstance(value, list):
        return len(value) > 0

    if isinstance(value, str):
        return value.strip().lower() not in _UNKNOWN_VALUES

    return value not in _UNKNOWN_VALUES


def _score_confidence(context: dict) -> float:
    """
    Calculate a heuristic confidence score in the range [0.0, 1.0].

    The score measures how useful the Gemini-generated context is for
    downstream masking and annotation.
    """

    known_fields = [
        context.get("subject"),
        context.get("orientation"),
        context.get("distance"),
        context.get("elevation"),
        context.get("visibility"),
        context.get("occlusion"),
        context.get("background_relation"),
        context.get("brightness_relation"),
        context.get("distinguished_features"),
    ]

    completeness = (
        sum(1 for value in known_fields if _is_known(value))
        / len(known_fields)
    )

    score = completeness

    # Penalize difficult visual conditions.

    occlusion = str(context.get("occlusion", "")).lower()

    if "heavy" in occlusion or "significant" in occlusion:
        score -= 0.30
    elif "partial" in occlusion:
        score -= 0.15

    background_relation = str(
        context.get("background_relation", "")
    ).lower()

    if (
        "low_contrast" in background_relation
        or "low contrast" in background_relation
    ):
        score -= 0.20

    brightness_relation = str(
        context.get("brightness_relation", "")
    ).lower()

    if "blend" in brightness_relation:
        score -= 0.20

    visibility = str(context.get("visibility", "")).lower()

    if "partial" in visibility:
        score -= 0.10

    return round(max(0.0, min(1.0, score)), 2)


def decide_review_status(confidence: float) -> str:
    """
    Decide whether the annotation can be automatically accepted or
    should be reviewed by a human.

    Rules:
        >= 0.80  -> auto_accept
        >= 0.50  -> review
        <  0.50  -> manual_review
    """

    if confidence >= 0.80:
        return "auto_accept"

    if confidence >= 0.50:
        return "review"

    return "manual_review"


def build_mask_spec(context: dict) -> dict:
    """
    Build a Mask Context Specification from raw Gemini context.

    Args:
        context: dict returned by code.ai.gemini_service.extract_context().

    Returns:
        dict containing masking instructions, confidence information,
        and human-review routing information.
    """

    occlusion = context.get("occlusion", "unknown")

    background_relation = context.get(
        "background_relation",
        "unknown",
    )

    elevation = context.get("elevation", "unknown")

    features = context.get("distinguished_features", []) or []

    # Calculate confidence once and reuse it.
    confidence = _score_confidence(context)

    # Decide how the result should be handled.
    review_status = decide_review_status(confidence)

    return {
        # --- Basic subject information ---
        "subject": context.get("subject", "unknown"),
        "orientation": context.get("orientation", "unknown"),
        "distance": context.get("distance", "unknown"),
        "visibility": context.get("visibility", "unknown"),

        # --- Explicit instructions for the CV layer ---
        "roi_required": True,

        # Multiple disconnected regions (for example, wheels or wings)
        # can still belong to the same subject.
        "allow_disconnected_regions": True,

        "ignore_background": True,

        "features": features,
        "expected_feature_count": len(features),

        # --- Edge detection hints ---
        "use_vertical_edges": True,
        "use_horizontal_edges": True,

        # --- Visual context ---
        "contrast_mode": background_relation,
        "occlusion": occlusion,
        "expected_elevation": elevation,

        # --- Confidence and human-in-the-loop routing ---
        "confidence": confidence,
        "review_status": review_status,
    } 