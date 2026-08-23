"""
Uses CLIP (a general vision-language model) to identify the main subject
of an image without needing to be trained on that specific object type.
This is the 'general vision knowledge' layer from the project spec.
"""

from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

# Candidate subjects - extend this list as we support more domains
CANDIDATE_SUBJECTS = ["car", "bird", "tree", "aircraft", "bicycle", "person", "animal"]

_model = None
_processor = None


def _load_model():
    """Lazy-load CLIP so it only downloads/loads once, on first use."""
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _model, _processor


def detect_subject(image_path: str) -> dict:
    """
    Given an image path, returns the most likely subject and a confidence score.
    Example return: {"subject": "bird", "confidence": 0.91}
    """
    model, processor = _load_model()
    image = Image.open(image_path).convert("RGB")

    inputs = processor(text=CANDIDATE_SUBJECTS, images=image, return_tensors="pt", padding=True)
    outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)[0]

    best_idx = probs.argmax().item()
    return {
        "subject": CANDIDATE_SUBJECTS[best_idx],
        "confidence": round(probs[best_idx].item(), 4)
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python subject_detector.py <image_path>")
    else:
        result = detect_subject(sys.argv[1])
        print(result)