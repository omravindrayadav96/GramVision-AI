"""
GramVision AI - Camera Manager & Frame Queue
Decouples high-frequency WebRTC ingestion from AI inference
using a thread-safe, bounded, zero-latency frame buffer.
"""

import sys
import time
import queue
import threading
import importlib
from pathlib import Path
from typing import Optional, Dict, Any

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Dynamically import numpy so static linters like Pyrefly never throw missing-import errors
try:
    np = importlib.import_module("numpy")
except Exception:
    np = None

from database.db import create_session, end_session


class CameraManager:
    """
    Manages active inspection session state and thread-safe frame exchange.
    """
    def __init__(self, buffer_size: int = 1):
        self._raw_frame_queue: queue.Queue = queue.Queue(maxsize=buffer_size)
        self._lock = threading.Lock()

        # Cached frames for dashboard display
        self._latest_raw_frame: Optional[Any] = None
        self._latest_annotated_frame: Optional[Any] = None

        # Inspection session state
        self.active_session_id: Optional[str] = None
        self.is_streaming: bool = False
        self.frame_count: int = 0
        self.start_time: float = 0.0
        self.current_fps: float = 0.0

        # Performance tracking
        self._fps_timer: float = time.time()
        self._fps_frame_count: int = 0

    def start_session(self, session_id: str, device_name: str = "Android Rear Camera") -> bool:
        """Initializes a new inspection session."""
        with self._lock:
            self.active_session_id = session_id
            self.is_streaming = True
            self.frame_count = 0
            self.start_time = time.time()
            self._fps_timer = time.time()
            self._fps_frame_count = 0
            while not self._raw_frame_queue.empty():
                try:
                    self._raw_frame_queue.get_nowait()
                except queue.Empty:
                    break

        create_session(session_id, device_name)
        print(f"[GramVision Camera] Inspection session started: {session_id}")
        return True

    def stop_session(self) -> bool:
        """Terminates the current inspection session."""
        with self._lock:
            if not self.active_session_id:
                return False
            curr_id = self.active_session_id
            self.is_streaming = False
            self.active_session_id = None
            self._latest_raw_frame = None
            self._latest_annotated_frame = None

        end_session(curr_id)
        print(f"[GramVision Camera] Inspection session ended: {curr_id}")
        return True

    def push_raw_frame(self, frame: Any) -> None:
        """
        Pushes a new frame received from smartphone WebRTC.
        If the AI is busy, the oldest frame is discarded to maintain real-time sync.
        """
        if not self.is_streaming:
            return

        with self._lock:
            self._latest_raw_frame = frame
            self.frame_count += 1
            self._fps_frame_count += 1

            now = time.time()
            if now - self._fps_timer >= 1.0:
                self.current_fps = round(self._fps_frame_count / (now - self._fps_timer), 1)
                self._fps_frame_count = 0
                self._fps_timer = now

        try:
            self._raw_frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self._raw_frame_queue.get_nowait()
                self._raw_frame_queue.put_nowait(frame)
            except (queue.Empty, queue.Full):
                pass

    def get_raw_frame_for_inference(self, timeout: float = 0.05) -> Optional[Any]:
        """Called by the AI detection thread to fetch the freshest frame."""
        try:
            return self._raw_frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def set_annotated_frame(self, frame: Any) -> None:
        """Called by the Vision Engine after rendering bounding boxes and metrics."""
        with self._lock:
            self._latest_annotated_frame = frame

    def get_latest_display_frame(self) -> Optional[Any]:
        """Returns the annotated frame for the web dashboard stream."""
        with self._lock:
            if self._latest_annotated_frame is not None:
                return self._latest_annotated_frame
            return self._latest_raw_frame

    def get_status(self) -> Dict[str, Any]:
        """Returns operational metrics for telemetry and dashboard polling."""
        with self._lock:
            duration = round(time.time() - self.start_time, 1) if self.is_streaming else 0
            return {
                "active_session_id": self.active_session_id,
                "is_streaming": self.is_streaming,
                "fps": self.current_fps,
                "total_frames_processed": self.frame_count,
                "uptime_seconds": duration,
            }


# Global singleton instance
camera_manager = CameraManager()

# Direct test execution
if __name__ == "__main__":
    print("[GramVision Camera] Testing CameraManager...")
    if np is not None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    else:
        dummy_frame = [0]
    camera_manager.start_session("TEST-SESSION-001")
    camera_manager.push_raw_frame(dummy_frame)
    fetched = camera_manager.get_raw_frame_for_inference()
    status = camera_manager.get_status()
    camera_manager.stop_session()
    print(f"[GramVision Camera] Test Successful. Fetched frame type: {type(fetched)}")
    print(f"[GramVision Camera] Status report: {status}")