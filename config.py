import os
from pathlib import Path

BASE_DIR      = Path(__file__).resolve().parent
STORAGE_DIR   = BASE_DIR / "storage"
TARGETS_DIR   = STORAGE_DIR / "targets"
SNAPSHOTS_DIR = STORAGE_DIR / "snapshots"
MODELS_DIR    = STORAGE_DIR / "models"
SOUNDS_DIR    = BASE_DIR / "static" / "sounds"
DB_PATH       = STORAGE_DIR / "nvr_guard.db"

for d in [STORAGE_DIR, TARGETS_DIR, SNAPSHOTS_DIR, MODELS_DIR, SOUNDS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HOST  = os.environ.get("NVR_HOST", "0.0.0.0")
PORT  = int(os.environ.get("NVR_PORT", "8888"))
DEBUG = False

# AI / Inference tuning
DEFAULT_YOLO_MODEL            = "yolov8n.pt"
DEFAULT_CONFIDENCE_THRESHOLD  = 0.45
DEFAULT_FACE_MATCH_THRESHOLD  = 0.58

# Keep these here so other modules can import if needed
INFERENCE_FPS_LIMIT           = 10    # max AI inference fps per camera
DEFAULT_ALERT_COOLDOWN_SEC    = 15
