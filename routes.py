"""
GramVision AI - FastAPI HTTP & WebRTC Signaling Router
Manages dashboard routes, mobile endpoints, SDP negotiation,
and real-time MJPEG live streaming with strict session isolation.
"""

import sys
import time
import importlib
import typing
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Static typing definition for Pyrefly / Linters
if typing.TYPE_CHECKING:
    class Request:
        pass
else:
    try:
        fastapi = importlib.import_module("fastapi")
        Request = getattr(fastapi, "Request")
    except Exception:
        class Request:
            pass

# Dynamic imports for FastAPI components
try:
    fastapi = importlib.import_module("fastapi")
    APIRouter = getattr(fastapi, "APIRouter")

    fastapi_responses = importlib.import_module("fastapi.responses")
    HTMLResponse = getattr(fastapi_responses, "HTMLResponse")
    StreamingResponse = getattr(fastapi_responses, "StreamingResponse")
    JSONResponse = getattr(fastapi_responses, "JSONResponse")
    FileResponse = getattr(fastapi_responses, "FileResponse")

    fastapi_templating = importlib.import_module("fastapi.templating")
    Jinja2Templates = getattr(fastapi_templating, "Jinja2Templates")
except Exception as e:
    raise RuntimeError(f"FastAPI dependencies not available: {e}")

from config import (
    CAPTURES_DIR,
    LOCAL_IP,
    MOBILE_CAMERA_URL,
    generate_mobile_qr_base64
)
from camera.camera_manager import camera_manager
from camera.webrtc_server import webrtc_server
from database.db import get_dashboard_summary, get_recent_incidents

# Safe image processing loaders
try:
    cv2 = importlib.import_module("cv2")
except Exception:
    cv2 = None

try:
    np = importlib.import_module("numpy")
except Exception:
    np = None

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


# ==========================================
# 1. HTML PAGES (DESKTOP & SMARTPHONE)
# ==========================================
@router.get("/", response_class=HTMLResponse)
async def index_page(request: Request):
    """Renders the Gram Panchayat Desktop Dashboard."""
    qr_code_b64 = generate_mobile_qr_base64()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "qr_code": qr_code_b64,
            "mobile_url": MOBILE_CAMERA_URL,
            "server_ip": LOCAL_IP
        }
    )


@router.get("/camera", response_class=HTMLResponse)
async def camera_page(request: Request):
    """Renders the Mobile Smartphone Camera Streamer page."""
    return templates.TemplateResponse(
        request=request,
        name="mobile_camera.html",
        context={}
    )


# ==========================================
# 2. WEBRTC SIGNALING HANDSHAKE
# ==========================================
@router.post("/offer")
async def receive_webrtc_offer(payload: dict):
    """
    Receives SDP Offer from Android browser and returns the SDP Answer.
    """
    try:
        session_id = payload.get("session_id", "GP-DEFAULT")
        answer = await webrtc_server.handle_offer(payload, session_id=session_id)
        return JSONResponse(content=answer)
    except Exception as e:
        print(f"[GramVision Signaling Error] Handshake failed: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


# ==========================================
# 3. LIVE MJPEG STREAM GENERATOR
# ==========================================
def _create_standby_frame():
    """Creates a placeholder canvas when no camera is streaming."""
    if np is None or cv2 is None:
        return None

    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas[:] = (10, 15, 26)  # Dark obsidian background

    cv2.rectangle(canvas, (40, 40), (1240, 680), (30, 41, 59), 2)
    cv2.putText(canvas, "GRAMVISION AI - COMPUTER VISION ENGINE", (280, 280),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 229, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Status: Standby | Waiting for Smartphone Stream...", (310, 360),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (148, 163, 184), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Scan the QR Code on the dashboard to connect Android Rear Camera", (240, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (16, 185, 129), 2, cv2.LINE_AA)

    return canvas


def _mjpeg_generator():
    """Continuously yields JPEG frames for browser display."""
    standby_frame = _create_standby_frame()

    while True:
        frame = camera_manager.get_latest_display_frame()
        display_img = frame if (frame is not None and camera_manager.is_streaming) else standby_frame

        if display_img is not None and cv2 is not None:
            ret, jpeg = cv2.imencode(".jpg", display_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")

        time.sleep(0.04)  # ~25 FPS delivery cap


@router.get("/video_feed")
async def video_feed():
    """Provides a continuous MJPEG multipart stream for the dashboard <img> tag."""
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================
# 4. TELEMETRY & INCIDENT REST APIS (STRICT LIVE GUARD)
# ==========================================
@router.get("/api/stats")
async def get_stats():
    """
    Returns real-time analytics.
    STRICT RULE: If smartphone is NOT streaming, returns 0 for live metrics!
    """
    is_streaming = camera_manager.is_streaming
    active_session_id = camera_manager.active_session_id

    if not is_streaming or not active_session_id:
        # Camera is disconnected: strictly return zero counts
        return JSONResponse(content={
            "is_streaming": False,
            "active_session_id": None,
            "total_incidents": 0,
            "critical_count": 0,
            "moderate_count": 0,
            "minor_count": 0,
            "categories": {},
            "active_sessions": 0
        })

    # Camera is live: fetch summary filtered to the active session
    summary = get_dashboard_summary()
    summary["is_streaming"] = True
    summary["active_session_id"] = active_session_id
    return JSONResponse(content=summary)


@router.get("/api/incidents")
async def get_incidents(limit: int = 20):
    """
    Returns recent incidents.
    STRICT RULE: Returns empty array if camera is not streaming!
    """
    if not camera_manager.is_streaming:
        return JSONResponse(content=[])

    return JSONResponse(content=get_recent_incidents(limit=limit))


@router.get("/captures/{filename}")
async def get_evidence_image(filename: str):
    """Serves high-resolution snapshot captures."""
    file_path = CAPTURES_DIR / filename
    if file_path.exists():
        return FileResponse(file_path, media_type="image/jpeg")
    return JSONResponse(status_code=404, content={"error": "Evidence image not found"})