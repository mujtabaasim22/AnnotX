"""
Combines subject detection (CLIP) with domain knowledge (schema)
to decide what should be annotated for a given image.
This is the core orchestration logic of the annotation pipeline.
"""

import sys
import os

# Allow imports from the code/ folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from context.subject_detector import detect_subject
from context.domain_schema import get_features_for_subject


def annotate_image(image_path: str) -> dict:
    """
    Full pipeline: detect the subject, then look up what features
    should be annotated for that subject.
    """
    detection = detect_subject(image_path)
    subject = detection["subject"]
    subject_confidence = detection["confidence"]

    features_to_annotate = get_features_for_subject(subject)

    return {
        "image": image_path,
        "detected_subject": subject,
        "subject_confidence": subject_confidence,
        "features_to_annotate": features_to_annotate,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python annotator.py <image_path>")
    else:
        result = annotate_image(sys.argv[1])
        import json
        print(json.dumps(result, indent=2))