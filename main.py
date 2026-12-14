"""
GramVision AI - Master Application Entrypoint
Orchestrates FastAPI, the background AI computer vision worker,
WebRTC peer connections, and the HTTPS Uvicorn server.
"""

import sys
import time
import threading
import importlib
from pathlib import Path
from contextlib import asynccontextmanager

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Dynamic imports
try:
    fastapi_mod = importlib.import_module("fastapi")
    FastAPI = getattr(fastapi_mod, "FastAPI")
    uvicorn = importlib.import_module("uvicorn")
except Exception as e:
    raise RuntimeError(f"Core web dependencies not loaded: {e}")

from config import (
    SERVER_HOST,
    SERVER_PORT,
    LOCAL_IP,
    SSL_CERT_PATH,
    SSL_KEY_PATH,
    MOBILE_CAMERA_URL,
    BASE_URL
)
from camera.camera_manager import camera_manager
from camera.webrtc_server import webrtc_server
from vision.incident_analysis import analyzer
from dashboard.routes import router as dashboard_router

# ==========================================
# 1. BACKGROUND COMPUTER VISION WORKER (GUARDED)
# ==========================================
_stop_ai_worker = threading.Event()


def _vision_inference_worker():
    """
    Dedicated worker thread that ONLY runs inference when a smartphone
    is actively streaming. Drops to sleep when camera is disconnected.
    """
    print("[GramVision AI Worker] Background Computer Vision Engine ready.")
    while not _stop_ai_worker.is_set():
        # STRICT GUARD: If no camera streaming, sleep and do not process
        if not camera_manager.is_streaming or not camera_manager.active_session_id:
            time.sleep(0.1)
            continue

        frame = camera_manager.get_raw_frame_for_inference(timeout=0.05)
        if frame is not None:
            session_id = camera_manager.active_session_id
            annotated_frame, _ = analyzer.analyze_frame(frame, session_id=session_id)
            camera_manager.set_annotated_frame(annotated_frame)
        else:
            time.sleep(0.01)

    print("[GramVision AI Worker] Background Computer Vision Engine stopped.")


# ==========================================
# 2. LIFESPAN HANDLER
# ==========================================
@asynccontextmanager
async def lifespan(app):
    """Manages startup and shutdown lifecycles cleanly."""
    _stop_ai_worker.clear()
    ai_thread = threading.Thread(target=_vision_inference_worker, daemon=True)
    ai_thread.start()
    yield
    _stop_ai_worker.set()
    await webrtc_server.close_all()


app = FastAPI(
    title="GramVision AI",
    description="AI-Powered Gram Panchayat Infrastructure Inspection System",
    version="1.0.0",
    lifespan=lifespan
)

# Attach routes
app.include_router(dashboard_router)


# ==========================================
# 3. TERMINAL BANNER & SERVER RUNNER
# ==========================================
def print_launch_banner():
    """Prints terminal pairing instructions for the official."""
    print("\n" + "=" * 70)
    print("      GRAMVISION AI - GRAM PANCHAYAT CV INSPECTION SYSTEM      ")
    print("=" * 70)
    print(f"  Laptop Dashboard URL :  {BASE_URL}")
    print(f"  Mobile Camera URL    :  {MOBILE_CAMERA_URL}")
    print(f"  Local Network IP     :  {LOCAL_IP}")
    print("=" * 70)
    print("  STEP 1: Open the Dashboard URL on this laptop's browser.")
    print("  STEP 2: Scan the QR code using your Android smartphone.")
    print("  STEP 3: On your phone, tap 'Advanced' -> 'Proceed' to accept")
    print("          the self-signed HTTPS certificate.")
    print("  STEP 4: Tap 'Start Inspection Stream' on your phone.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    print_launch_banner()

    uvicorn.run(
        "main:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        ssl_certfile=str(SSL_CERT_PATH),
        ssl_keyfile=str(SSL_KEY_PATH),
        log_level="info",
        reload=False
    )