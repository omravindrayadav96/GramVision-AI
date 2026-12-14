"""
GramVision AI - Multi-Object Tracking & Incident Deduplication Engine
Maintains persistent track IDs across consecutive frames using spatial IoU tracking
to eliminate duplicate incident logging during live mobile inspections.
"""

import sys
import importlib
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    np = importlib.import_module("numpy")
except Exception:
    np = None


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """
    Computes Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2].
    """
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    inter_width = max(0.0, xB - xA)
    inter_height = max(0.0, yB - yA)
    inter_area = inter_width * inter_height

    box1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    box2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union_area = box1_area + box2_area - inter_area
    if union_area <= 0:
        return 0.0

    return inter_area / union_area


class TrackedObject:
    """Represents a single persistent defect tracked across video frames."""
    def __init__(self, track_id: int, detection: Dict[str, Any]):
        self.track_id: int = track_id
        self.bbox: List[float] = detection["bbox"]
        self.label: str = detection["label"]
        self.category: str = detection["category"]
        self.confidence: float = detection["confidence"]
        self.hits: int = 1
        self.frames_since_seen: int = 0
        self.is_logged: bool = False  # True once snapshot and DB entry are saved

    def update(self, detection: Dict[str, Any]):
        """Smoothly updates position with newest detection."""
        self.bbox = detection["bbox"]
        self.confidence = detection["confidence"]
        self.hits += 1
        self.frames_since_seen = 0


class GramObjectTracker:
    """
    Maintains track identity across frames and eliminates duplicate logging.
    """
    def __init__(self, max_lost_frames: int = 15, iou_match_threshold: float = 0.30):
        self.next_track_id: int = 1
        self.tracks: Dict[int, TrackedObject] = {}
        self.max_lost_frames: int = max_lost_frames
        self.iou_match_threshold: float = iou_match_threshold

    def update(self, detections: List[Dict[str, Any]]) -> List[TrackedObject]:
        """
        Matches incoming frame detections with existing tracks.

        Returns:
            List of active TrackedObject instances in the current frame.
        """
        # Increment frame counters for all active tracks
        for track in self.tracks.values():
            track.frames_since_seen += 1

        unmatched_detections = list(range(len(detections)))
        matched_track_ids = set()

        if self.tracks and detections:
            # Match existing tracks to detections with highest IoU
            for track_id, track in self.tracks.items():
                best_iou = 0.0
                best_det_idx = -1

                for idx in unmatched_detections:
                    det = detections[idx]
                    # Only match if they belong to the same category
                    if det["category"] != track.category:
                        continue

                    iou = compute_iou(track.bbox, det["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_det_idx = idx

                if best_iou >= self.iou_match_threshold and best_det_idx != -1:
                    track.update(detections[best_det_idx])
                    matched_track_ids.add(track_id)
                    unmatched_detections.remove(best_det_idx)

        # Create new tracks for unmatched detections
        for idx in unmatched_detections:
            new_track = TrackedObject(self.next_track_id, detections[idx])
            self.tracks[self.next_track_id] = new_track
            matched_track_ids.add(self.next_track_id)
            self.next_track_id += 1

        # Remove dead tracks that left the camera view
        dead_ids = [
            t_id for t_id, track in self.tracks.items()
            if track.frames_since_seen > self.max_lost_frames
        ]
        for t_id in dead_ids:
            del self.tracks[t_id]

        # Return only the tracks visible in this specific frame
        return [self.tracks[t_id] for t_id in matched_track_ids if t_id in self.tracks]

    def reset(self):
        """Resets tracker state between inspection sessions."""
        self.tracks.clear()
        self.next_track_id = 1


# Global tracker instance
tracker = GramObjectTracker()

# Direct test execution
if __name__ == "__main__":
    print("[GramVision Tracker] Testing Object Tracker...")
    test_tracker = GramObjectTracker()
    
    # Simulate Frame 1: Pothole detected
    f1_detections = [{
        "bbox": [100.0, 100.0, 250.0, 250.0],
        "confidence": 0.85,
        "class_id": 0,
        "label": "Pothole",
        "category": "road_damage"
    }]
    active_tracks_f1 = test_tracker.update(f1_detections)
    first_id = active_tracks_f1[0].track_id
    print(f"[GramVision Tracker] Frame 1 Track ID: {first_id}")

    # Simulate Frame 2: Same pothole slightly shifted
    f2_detections = [{
        "bbox": [105.0, 108.0, 255.0, 258.0],
        "confidence": 0.87,
        "class_id": 0,
        "label": "Pothole",
        "category": "road_damage"
    }]
    active_tracks_f2 = test_tracker.update(f2_detections)
    second_id = active_tracks_f2[0].track_id
    print(f"[GramVision Tracker] Frame 2 Track ID: {second_id}")

    # Verify ID persistence
    assert first_id == second_id, "Track IDs should match across consecutive frames!"
    print("[GramVision Tracker] Track persistence verified successfully.")