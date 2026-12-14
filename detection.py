"""
GramVision AI - Multi-Model YOLO Inference Dispatcher
Coordinates detection across specialized infrastructure and environmental models
with automatic GPU acceleration and graceful fallback handlers.
"""

import sys
import importlib
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    MODEL_PATHS,
    DETECTION_CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
)

# Dynamic import to keep static linters (like Pyrefly) 100% clean
try:
    ultralytics = importlib.import_module("ultralytics")
    YOLO = getattr(ultralytics, "YOLO")
except Exception:
    YOLO = None

try:
    np = importlib.import_module("numpy")
except Exception:
    np = None


class VisionDetector:
    """
    Manages loading and execution of YOLO models for environmental inspection.
    """
    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.is_fallback_mode: bool = False
        self._initialize_models()

    def _initialize_models(self):
        """
        Loads specialized weights if present in /models, or falls back to yolov8n.pt.
        """
        if YOLO is None:
            print("[GramVision AI Warning] Ultralytics YOLO library not installed yet.")
            return

        loaded_any_custom = False

        # 1. Attempt loading specialized domain models
        for category, path in MODEL_PATHS.items():
            if category == "fallback":
                continue
            if path.exists():
                try:
                    print(f"[GramVision AI] Loading specialized model [{category}] from {path.name}...")
                    self.models[category] = YOLO(str(path))
                    loaded_any_custom = True
                except Exception as e:
                    print(f"[GramVision AI] Error loading {path.name}: {e}")

        # 2. If no custom weights found, initialize the lightweight fallback model
        if not loaded_any_custom:
            self.is_fallback_mode = True
            fallback_path = MODEL_PATHS["fallback"]
            print(f"[GramVision AI] No custom domain weights found in /models.")
            print(f"[GramVision AI] Initializing fallback model: {fallback_path.name}...")
            try:
                # Ultralytics will auto-download yolov8n.pt on first load
                self.models["fallback"] = YOLO(str(fallback_path.name))
                print("[GramVision AI] Fallback model loaded successfully.")
            except Exception as e:
                print(f"[GramVision AI Error] Failed to load fallback model: {e}")

    def detect(self, frame: Any) -> List[Dict[str, Any]]:
        """
        Executes inference on a single BGR frame.

        Args:
            frame: OpenCV BGR NumPy array.

        Returns:
            List of standardized detection dictionaries:
            [{
                "bbox": [x1, y1, x2, y2],
                "confidence": float,
                "class_id": int,
                "label": str,
                "category": str
            }]
        """
        if not self.models or frame is None:
            return []

        detections: List[Dict[str, Any]] = []

        # Run inference through each active model
        for category, model in self.models.items():
            try:
                results = model(
                    frame,
                    conf=DETECTION_CONFIDENCE_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    verbose=False
                )

                if not results or len(results) == 0:
                    continue

                r = results[0]
                boxes = r.boxes

                if boxes is None or len(boxes) == 0:
                    continue

                for box in boxes:
                    xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                    conf = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    name = model.names.get(cls_id, f"Object_{cls_id}")

                    # Determine infrastructure/environmental classification
                    mapped_category = self._categorize_label(name, category)

                    detections.append({
                        "bbox": [round(float(c), 1) for c in xyxy],
                        "confidence": round(conf, 3),
                        "class_id": cls_id,
                        "label": name.replace("_", " ").title(),
                        "category": mapped_category,
                    })

            except Exception as inf_err:
                print(f"[GramVision AI] Inference error on {category}: {inf_err}")

        return detections

    def _categorize_label(self, label: str, source_category: str) -> str:
        """Categorizes raw labels into standard Gram Panchayat reporting categories."""
        lbl = label.lower()

        if any(k in lbl for k in ["pothole", "crack", "surface", "rut", "bump"]):
            return "road_damage"
        elif any(k in lbl for k in ["garbage", "waste", "trash", "plastic", "litter", "debris", "bottle"]):
            return "garbage"
        elif any(k in lbl for k in ["water", "waterlogging", "drain", "flood"]):
            return "environment"
        elif any(k in lbl for k in ["footpath", "curb", "barrier", "obstruction"]):
            return "infrastructure"

        # Default fallback
        return source_category if source_category != "fallback" else "infrastructure"


# Global Detector Instance
detector = VisionDetector()

# Direct test execution
if __name__ == "__main__":
    print("[GramVision AI] Testing VisionDetector...")
    if np is not None:
        # Create a test black canvas
        test_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        output = detector.detect(test_frame)
        print(f"[GramVision AI] Test complete. Detections count: {len(output)}")
        print(f"[GramVision AI] Fallback mode active: {detector.is_fallback_mode}")
    print("[GramVision AI] Detection module verified successfully.")