"""
Gemini context extraction service.

This module is the semantic reasoning layer of the annotation system.

It sends an image to Gemini and returns structured JSON describing:

1. Masking-relevant context
   - orientation
   - distance
   - visibility
   - occlusion
   - contrast

2. Semantic information
   - color
   - material

3. Contextual information
   - pose
   - damage
   - activity
   - interaction
   - environment

This module does NOT perform pixel-level mask generation.
That happens later in the CV/annotation pipeline.

Env:
    GEMINI_API_KEY must be set.
"""

import os
import json
import logging

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

logger = logging.getLogger(__name__)


MODEL = "gemini-3.6-flash"


_API_KEY = os.environ.get("GEMINI_API_KEY")

if not _API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Add it to your .env file "
        "(never commit .env to git)."
    )


client = genai.Client(api_key=_API_KEY)


CONTEXT_PROMPT = """\
Analyze the main subject of this image for a context-aware automatic image
annotation system.

Your job is to understand the image and provide three kinds of information:

1. MASKING CONTEXT
Information useful for locating and segmenting the subject.

2. SEMANTIC CONTEXT
Information describing what the subject is and its visible properties.

3. CONTEXTUAL INFORMATION
Information describing the subject's condition, behavior, surroundings,
and relationship with other objects.

Ignore unnecessary background details unless they affect segmentation or
provide useful environmental context.

Return ONLY a single valid JSON object.

Use exactly this structure:

{
  "subject": string,
  "orientation": string,
  "distance": string,
  "elevation": string,
  "visibility": string,
  "occlusion": string,
  "background_relation": string,
  "brightness_relation": string,
  "distinguished_features": [string],

  "color": string,
  "material": string,

  "pose": string,
  "damage": string,
  "activity": string,
  "interaction": string,
  "environment": string
}

Field guidance:

MASKING CONTEXT:

"subject":
Main object or entity in the image.
Example: "car", "bird", "motorcycle".

"orientation":
Direction or viewing angle of the subject.
Example: "front", "side", "rear", "front_three_quarter_left".

"distance":
Approximate distance from the camera.
Use: "close", "mid_range", "far", or "unknown".

"elevation":
Position relative to the ground.
Use: "ground", "air", "elevated", or "unknown".

"visibility":
How much of the subject is visible.
Example: "fully_visible", "partially_visible".

"occlusion":
Whether another object blocks part of the subject.
Example: "none", "partial_by_object", "heavy_occlusion", "unknown".

"background_relation":
How easily the subject separates visually from the background.
Use: "high_contrast", "moderate_contrast", "low_contrast", or "unknown".

"brightness_relation":
Whether brightness helps or makes segmentation difficult.
Example: "subject_separable", "subject_blends_in", "unknown".

"distinguished_features":
A list of visually distinguishable parts of the subject.
Example for a car:
["wheels", "windshield", "headlights", "doors"].

SEMANTIC CONTEXT:

"color":
The main visible color or colors of the subject.
Example: "red", "black", "white and blue", or "unknown".

"material":
The primary visible material.
Example: "metal", "plastic", "wood", "fabric", "fur", "feathers",
"mixed", or "unknown".

CONTEXTUAL INFORMATION:

"pose":
The physical pose or configuration of the subject.
Example: "standing", "sitting", "flying", "parked", "moving",
"unknown".

"damage":
Visible condition or damage.
Example: "none_visible", "scratched", "damaged", "broken", "unknown".

"activity":
What the subject appears to be doing.
Example: "driving", "flying", "walking", "resting", "stationary",
"unknown".

"interaction":
Any meaningful interaction with another object, person, or subject.
Example: "none", "person_riding_vehicle", "bird_on_branch",
"holding_object", "unknown".

"environment":
The general environment or scene where the subject appears.
Example: "road", "forest", "indoor", "urban", "sky", "water",
"unknown".

Rules:

- Describe only what is visually supported by the image.
- Do not invent details.
- If something cannot be determined, use "unknown".
- distinguished_features must always be a JSON array.
- Return ONLY valid JSON.
- Do not use Markdown.
- Do not include explanations before or after the JSON.
"""


class GeminiContextError(Exception):
    """Raised when Gemini returns invalid context."""


def extract_context(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
) -> dict:
    """
    Send an image to Gemini Vision and return structured image context.

    Args:
        image_bytes:
            Raw image bytes.

        mime_type:
            Image MIME type such as:
            "image/jpeg", "image/png", or "image/webp".

    Returns:
        Dictionary containing masking, semantic, and contextual
        information about the image.

    Raises:
        GeminiContextError:
            If Gemini returns invalid JSON.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            ),
            CONTEXT_PROMPT,
        ],
    )

    raw_text = (response.text or "").strip()

    # Defensive cleanup in case Gemini returns Markdown fences.
    if raw_text.startswith("```"):

        raw_text = raw_text.strip()

        # Remove the opening fence.
        first_newline = raw_text.find("\n")

        if first_newline != -1:
            raw_text = raw_text[first_newline + 1:]

        # Remove the closing fence.
        if raw_text.rstrip().endswith("```"):
            raw_text = raw_text.rstrip()[:-3]

        raw_text = raw_text.strip()

    try:
        context = json.loads(raw_text)

    except json.JSONDecodeError as exc:

        logger.error(
            "Gemini returned non-JSON context: %r",
            raw_text[:500],
        )

        raise GeminiContextError(
            f"Could not parse Gemini response as JSON: {exc}"
        ) from exc

    # All fields expected by the downstream pipeline.
    required_fields = {
        # Masking context
        "subject",
        "orientation",
        "distance",
        "elevation",
        "visibility",
        "occlusion",
        "background_relation",
        "brightness_relation",
        "distinguished_features",

        # Semantic context
        "color",
        "material",

        # Contextual information
        "pose",
        "damage",
        "activity",
        "interaction",
        "environment",
    }

    missing = required_fields - context.keys()

    if missing:

        logger.warning(
            "Gemini context missing fields: %s",
            missing,
        )

        # Keep the output shape consistent for downstream modules.
        for field in missing:

            if field == "distinguished_features":
                context[field] = []

            else:
                context[field] = "unknown"

    # Ensure distinguished_features is always a list.
    if not isinstance(context.get("distinguished_features"), list):

        logger.warning(
            "distinguished_features was not a list: %r",
            context.get("distinguished_features"),
        )

        context["distinguished_features"] = []

    return context 