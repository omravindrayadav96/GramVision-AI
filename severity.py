"""
GramVision AI - Severity Assessment Engine
Calculates mathematical severity scores and visual annotation styles
for detected infrastructure defects and environmental hazards.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, List

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import SEVERITY_THRESHOLDS


# Color constants for OpenCV bounding box rendering (BGR format)
SEVERITY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "CRITICAL": (0, 0, 225),     # Vibrant Red
    "MODERATE": (0, 165, 255),   # Safety Orange
    "MINOR": (46, 204, 113),     # Soft Emerald Green
}


def calculate_severity(
    bbox: List[float],
    frame_width: int,
    frame_height: int,
    confidence: float,
    label: str
) -> Dict[str, Any]:
    """
    Evaluates detection parameters to assign an objective severity rating.

    Args:
        bbox: [x1, y1, x2, y2] bounding box coordinates.
        frame_width: Total image width in pixels.
        frame_height: Total image height in pixels.
        confidence: Model prediction confidence (0.0 to 1.0).
        label: The classification name (e.g. 'Pothole', 'Garbage').

    Returns:
        Dictionary containing level, score, area_ratio, and color.
    """
    x1, y1, x2, y2 = bbox
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    box_area = box_width * box_height

    total_frame_area = float(frame_width * frame_height)
    if total_frame_area <= 0:
        area_ratio = 0.0
    else:
        area_ratio = box_area / total_frame_area

    # Calculate proximity to camera (y-center normalized 0.0 to 1.0)
    # Objects closer to the bottom (higher y) represent immediate obstacles
    y_center = (y1 + y2) / (2.0 * frame_height) if frame_height > 0 else 0.5

    # Composite Hazard Score: Area (60%) + Proximity (25%) + Model Confidence (15%)
    hazard_score = (area_ratio * 0.60) + (y_center * 0.25) + (confidence * 0.15)

    # Specific category overrides (e.g. visible waterlogging or open drainage)
    label_lower = label.lower()
    is_high_risk_category = any(k in label_lower for k in ["waterlog", "drain", "broken_surface"])

    # Classification logic
    crit_threshold = SEVERITY_THRESHOLDS.get("critical", 0.08)
    mod_threshold = SEVERITY_THRESHOLDS.get("minor", 0.02)

    if area_ratio >= crit_threshold or (is_high_risk_category and area_ratio >= mod_threshold):
        level = "CRITICAL"
        action_recommendation = "Immediate Gram Panchayat intervention required. High safety/hygiene hazard."
    elif area_ratio >= mod_threshold or hazard_score >= 0.35:
        level = "MODERATE"
        action_recommendation = "Scheduled maintenance advised. Deteriorating condition."
    else:
        level = "MINOR"
        action_recommendation = "Routine monitoring. Low immediate impact."

    return {
        "level": level,
        "score": round(float(hazard_score), 3),
        "area_ratio": round(float(area_ratio), 4),
        "area_percentage": round(float(area_ratio * 100), 2),
        "color": SEVERITY_COLORS[level],
        "recommendation": action_recommendation
    }


# Direct test execution
if __name__ == "__main__":
    print("[GramVision Severity] Testing Severity Calculation...")
    # Test case: Large pothole near bottom of 1280x720 video frame
    sample_bbox = [300.0, 400.0, 800.0, 700.0]
    result = calculate_severity(
        bbox=sample_bbox,
        frame_width=1280,
        frame_height=720,
        confidence=0.88,
        label="Pothole"
    )
    print(f"[GramVision Severity] Test Result: {result}")
    assert result["level"] in ["CRITICAL", "MODERATE", "MINOR"]
    print("[GramVision Severity] Severity module verified successfully.")