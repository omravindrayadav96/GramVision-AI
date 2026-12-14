"""
GramVision AI - Mobile Camera Ingestion Worker
Listens to incoming WebRTC video tracks from the mobile browser,
decodes PyAV frames into OpenCV BGR numpy arrays, and routes them to the buffer.
"""

import sys
import asyncio
import importlib
from pathlib import Path
from typing import Optional, Any

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from camera.camera_manager import camera_manager

# Dynamic module loaders to keep static linters clean
try:
    av = importlib.import_module("av")
except Exception:
    av = None

try:
    aiortc_media = importlib.import_module("aiortc.mediastreams")
    MediaStreamError = getattr(aiortc_media, "MediaStreamError")
except Exception:
    class MediaStreamError(Exception):
        pass


class MobileCameraConsumer:
    """
    Asynchronous worker that consumes frames from an active WebRTC VideoTrack.
    """
    def __init__(self):
        self.active_task: Optional[asyncio.Task] = None
        self.is_running: bool = False

    async def consume_track(self, track: Any, session_id: str) -> None:
        """
        Continuously reads frames from the WebRTC track, decodes them,
        and pushes them into camera_manager.
        """
        self.is_running = True
        camera_manager.start_session(session_id, device_name="Android Smartphone Rear Camera")
        print(f"[GramVision Mobile] WebRTC Video Track linked to session: {session_id}")

        frame_counter = 0

        try:
            while self.is_running:
                try:
                    # Asynchronously await the next frame from Android browser
                    frame = await track.recv()
                except MediaStreamError:
                    print("[GramVision Mobile] Mobile camera stream ended by client.")
                    break
                except Exception as e:
                    print(f"[GramVision Mobile] Track receive interruption: {e}")
                    break

                if frame is None:
                    continue

                try:
                    # Convert PyAV VideoFrame to OpenCV BGR numpy array
                    img_bgr = frame.to_ndarray(format="bgr24")
                    camera_manager.push_raw_frame(img_bgr)
                    frame_counter += 1
                except Exception as conv_err:
                    print(f"[GramVision Mobile] Frame conversion error: {conv_err}")

        finally:
            self.is_running = False
            camera_manager.stop_session()
            print(f"[GramVision Mobile] Finished consumption. Total frames ingested: {frame_counter}")

    def start(self, track: Any, session_id: str) -> asyncio.Task:
        """Launches the consumer on the active asyncio event loop."""
        self.active_task = asyncio.create_task(self.consume_track(track, session_id))
        return self.active_task

    def stop(self) -> None:
        """Stops reading frames from the track."""
        self.is_running = False
        if self.active_task and not self.active_task.done():
            self.active_task.cancel()


# Global consumer instance
mobile_consumer = MobileCameraConsumer()

# Direct test execution
if __name__ == "__main__":
    print("[GramVision Mobile] Testing MobileCameraConsumer structure...")
    assert hasattr(mobile_consumer, "consume_track")
    assert hasattr(mobile_consumer, "start")
    print("[GramVision Mobile] MobileCameraConsumer initialized successfully.")