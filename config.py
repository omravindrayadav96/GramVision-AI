"""
GramVision AI - Central Configuration Module
Handles environment setup, LAN IP discovery, SSL auto-generation,
AI model configurations, and severity scoring parameters.
"""

import os
import socket
import datetime
import io
import base64
import ipaddress
import importlib
from pathlib import Path

# ==========================================
# 1. BASE DIRECTORIES & PATH SETUP
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

CAPTURES_DIR = BASE_DIR / "captures"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
CERTS_DIR = BASE_DIR / "certs"

# Auto-create essential operational directories if they don't exist
for folder in [CAPTURES_DIR, LOGS_DIR, MODELS_DIR, DATABASE_DIR, CERTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "gramvision.db"
LOG_FILE_PATH = LOGS_DIR / "gramvision.log"

# SSL Certificate Paths
SSL_CERT_PATH = CERTS_DIR / "cert.pem"
SSL_KEY_PATH = CERTS_DIR / "key.pem"

# ==========================================
# 2. NETWORK & SERVER CONFIGURATION
# ==========================================
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000

def get_local_ip() -> str:
    """
    Discovers the machine's actual LAN IP address (e.g. 192.168.1.15)
    by creating a temporary UDP socket connection to an external DNS.
    Fallback to 127.0.0.1 if offline.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

LOCAL_IP = get_local_ip()
BASE_URL = f"https://{LOCAL_IP}:{SERVER_PORT}"
MOBILE_CAMERA_URL = f"{BASE_URL}/camera"

# ==========================================
# 3. SSL AUTO-GENERATOR (FOR ANDROID HTTPS)
# ==========================================
def ensure_ssl_certificates():
    """
    Generates self-signed SSL certificates for localhost and the active LAN IP.
    Modern Android browsers require HTTPS to grant camera permissions.
    Uses dynamic imports to remain compliant with static linters.
    """
    if SSL_CERT_PATH.exists() and SSL_KEY_PATH.exists():
        return

    try:
        x509 = importlib.import_module("cryptography.x509")
        NameOID = importlib.import_module("cryptography.x509.oid").NameOID
        hashes = importlib.import_module("cryptography.hazmat.primitives.hashes")
        rsa = importlib.import_module("cryptography.hazmat.primitives.asymmetric.rsa")
        serialization = importlib.import_module("cryptography.hazmat.primitives.serialization")
    except Exception:
        print("[GramVision Security Warning] 'cryptography' library not ready. Skipping SSL generation.")
        return

    print(f"[GramVision Security] Generating self-signed SSL certificates for {LOCAL_IP}...")

    # Generate private key
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    # Subject and Issuer details
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
        x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "State"),
        x509.NameAttribute(NameOID.LOCALITY_NAME, "GramPanchayat"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "GramVision AI"),
        x509.NameAttribute(NameOID.COMMON_NAME, LOCAL_IP),
    ])

    # Add Subject Alternative Names (SAN) for localhost and LAN IP
    alt_names = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        alt_names.append(x509.IPAddress(ipaddress.ip_address(LOCAL_IP)))
    except Exception:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    # Write private key
    with open(SSL_KEY_PATH, "wb") as f:
        f.write(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    # Write certificate
    with open(SSL_CERT_PATH, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    print(f"[GramVision Security] SSL certificates created at {CERTS_DIR}")

# Attempt certificate generation on startup
ensure_ssl_certificates()

# ==========================================
# 4. QR CODE GENERATOR UTILITY
# ==========================================
def generate_mobile_qr_base64() -> str:
    """
    Generates a base64 encoded PNG data-URI of the mobile inspection URL.
    Safely resolves image saving across different backend implementations.
    """
    try:
        qrcode = importlib.import_module("qrcode")
        qr = qrcode.QRCode(
            version=1,
            box_size=8,
            border=3,
        )
        qr.add_data(MOBILE_CAMERA_URL)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")

        buffer = io.BytesIO()
        save_kwargs = {"format": "PNG"}
        try:
            img.save(buffer, **save_kwargs)
        except Exception:
            img.save(buffer)

        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{img_b64}"
    except Exception as e:
        print(f"[GramVision QR Warning] QR Generation error: {e}")
        return ""

# ==========================================
# 5. COMPUTER VISION & INFERENCE SETTINGS
# ==========================================
STREAM_FRAME_WIDTH = 1280
STREAM_FRAME_HEIGHT = 720
TARGET_INFERENCE_FPS = 15

DETECTION_CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45

MODEL_PATHS = {
    "road_damage": MODELS_DIR / "road_damage.pt",
    "pothole": MODELS_DIR / "pothole.pt",
    "garbage": MODELS_DIR / "garbage.pt",
    "fallback": MODELS_DIR / "yolov8n.pt",
}

TARGET_CLASSES = {
    "pothole": "Pothole",
    "crack": "Road Crack",
    "broken_surface": "Broken Road Surface",
    "garbage": "Garbage Accumulation",
    "plastic": "Plastic Waste",
    "debris": "Construction Debris",
    "waterlogging": "Visible Waterlogging",
    "drainage_damage": "Drainage Damage",
}

# ==========================================
# 6. SEVERITY HEURISTICS
# ==========================================
SEVERITY_THRESHOLDS = {
    "minor": 0.02,       # Less than 2% of visible screen
    "moderate": 0.08,    # Between 2% and 8%
    "critical": 0.08     # Greater than 8%
}

INCIDENT_DEDUPLICATION_COOLDOWN = 4.0
