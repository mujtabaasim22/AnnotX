"""
Maps subject types to the features that should be annotated for them.
This is the 'domain knowledge' layer - it decides WHAT to annotate
once we know WHAT the subject is.
"""

DOMAIN_SCHEMA = {
    "car": ["bounding_box", "wheels", "windshield", "headlights", "mirrors", "doors", "color"],
    "bird": ["bounding_box", "head", "eye", "beak", "wings", "tail", "feet", "pose"],
    "tree": ["bounding_box", "trunk", "branches", "leaves"],
    "aircraft": ["bounding_box", "wings", "fuselage", "tail", "engines"],
    "bicycle": ["bounding_box", "wheels", "frame", "handlebars", "pedals"],
}

DEFAULT_FEATURES = ["bounding_box", "object_type", "color"]


def get_features_for_subject(subject: str) -> list:
    """Return the list of features to annotate for a given subject."""
    return DOMAIN_SCHEMA.get(subject.lower(), DEFAULT_FEATURES)