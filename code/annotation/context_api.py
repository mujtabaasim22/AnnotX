"""
FastAPI endpoint for Stages 1-2: upload an image, get back Gemini's
structured masking context AND the derived Mask Context Specification.

This is deliberately small and separate from your existing annotator.py
pipeline so you can test context extraction on its own before wiring it
into the full annotation flow. Once confirmed working end to end,
code/annotation/annotator.py can import these functions directly.

Run locally with:
    uvicorn code.annotation.context_api:app --reload

Test with:
    curl.exe -X POST http://127.0.0.1:8000/api/analyze-image \
         -F "file=@/path/to/some_image.jpg"
"""

from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image

from code.ai.gemini_service import extract_context, GeminiContextError
from code.context.mask_context import build_mask_spec

app = FastAPI(title="AnnotX - Context Extraction (Stages 1-2)")

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


def validate_image(data: bytes, mime_type: str) -> None:
    """Basic guard rails before spending a Gemini call on a bad upload."""
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(400, f"Unsupported image type: {mime_type}")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(400, "Image too large (max 10MB)")
    try:
        img = Image.open(BytesIO(data))
        img.verify()
    except Exception as exc:
        raise HTTPException(400, f"Invalid or corrupt image: {exc}")


@app.post("/api/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(400, "Empty image upload")

    mime_type = file.content_type or "image/jpeg"
    validate_image(image_bytes, mime_type)

    try:
        context = extract_context(image_bytes, mime_type)
    except GeminiContextError as exc:
        raise HTTPException(502, f"Gemini context extraction failed: {exc}")

    mask_spec = build_mask_spec(context)

    return {
        "filename": file.filename,
        "context": context,
        "mask_spec": mask_spec,
    } 