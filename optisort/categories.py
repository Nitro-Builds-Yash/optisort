"""Material category mapping and color definitions for OptiSort."""

from typing import Dict, Tuple

# BGR colors for OpenCV drawing
CATEGORY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Plastic": (255, 165, 0),   # Blue-ish orange in BGR -> (0, 165, 255) is orange; let's use crisp blue (235, 140, 40)
    "Glass": (180, 200, 50),    # Teal
    "Metal": (180, 180, 180),   # Silver/Gray
    "Paper": (60, 190, 245),    # Warm yellow/amber
    "Organic": (70, 180, 75),   # Green
    "Other": (120, 100, 220),   # Coral/Red
}

# Mapping from common COCO / dataset labels to recycling categories
LABEL_TO_CATEGORY: Dict[str, str] = {
    # Plastic
    "bottle": "Plastic",
    "plastic": "Plastic",
    "cup": "Plastic",
    "toothbrush": "Plastic",
    "frisbee": "Plastic",
    # Glass
    "wine glass": "Glass",
    "glass": "Glass",
    "vase": "Glass",
    # Metal
    "can": "Metal",
    "metal": "Metal",
    "fork": "Metal",
    "knife": "Metal",
    "spoon": "Metal",
    "scissors": "Metal",
    # Paper / Cardboard
    "book": "Paper",
    "paper": "Paper",
    "cardboard": "Paper",
    # Organic
    "banana": "Organic",
    "apple": "Organic",
    "orange": "Organic",
    "broccoli": "Organic",
    "carrot": "Organic",
    "sandwich": "Organic",
    "organic": "Organic",
}


def classify_label(label: str, use_category_mapping: bool = True) -> str:
    """Map a raw detection label to a material sorting category.

    Args:
        label: Raw class name returned by the YOLO model.
        use_category_mapping: When True, maps COCO-style object names to
            recycling categories. When False (e.g., custom-trained model),
            returns the title-cased label directly.
    """
    normalized = label.strip().lower()
    if not use_category_mapping:
        return label.strip().title()
    return LABEL_TO_CATEGORY.get(normalized, "Other")


def get_category_color_bgr(category: str) -> Tuple[int, int, int]:
    """Return the BGR color tuple for a material category."""
    return CATEGORY_COLORS_BGR.get(category, CATEGORY_COLORS_BGR["Other"])
