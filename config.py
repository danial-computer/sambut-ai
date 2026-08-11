"""
SAMBUT AI/ML Pipeline — Centralized Configuration
===================================================
Semua konstanta, path, dan hyperparameter dikumpulkan di sini
agar mudah di-tweak tanpa harus buka banyak file.
"""

from pathlib import Path
import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for _dir in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Intent Definitions
# ──────────────────────────────────────────────
INTENT_CLASSES = [
    "YA",
    "TIDAK",
    "TERIMA_KASIH",
    "SAKIT",
    "TOLONG",
]

NUM_CLASSES = len(INTENT_CLASSES)
UNKNOWN_LABEL = "UNKNOWN"

# Intent index mapping
INTENT_TO_IDX = {intent: idx for idx, intent in enumerate(INTENT_CLASSES)}
IDX_TO_INTENT = {idx: intent for idx, intent in enumerate(INTENT_CLASSES)}

# ──────────────────────────────────────────────
# MediaPipe Landmark Configuration
# ──────────────────────────────────────────────
# Hand landmarks: 21 points × 3 coords (x, y, z) × 2 hands = 126
NUM_HAND_LANDMARKS = 21
NUM_HANDS = 2
HAND_FEATURE_DIM = NUM_HAND_LANDMARKS * 3 * NUM_HANDS  # 126

# Pose landmarks: 33 points × 3 coords = 99
# We only use upper body (landmarks 0-24) = 25 × 3 = 75
NUM_POSE_LANDMARKS_USED = 25
POSE_FEATURE_DIM = NUM_POSE_LANDMARKS_USED * 3  # 75

# Face landmarks: We only use key facial points for expression
# Mouth, eyebrows, eyes = ~20 key points × 3 = 60
NUM_FACE_KEY_POINTS = 20
FACE_FEATURE_DIM = NUM_FACE_KEY_POINTS * 3  # 60

# Total feature dimension per frame
TOTAL_FEATURE_DIM = HAND_FEATURE_DIM + POSE_FEATURE_DIM + FACE_FEATURE_DIM  # 261

# ──────────────────────────────────────────────
# Sequence & Model Hyperparameters
# ──────────────────────────────────────────────
SEQUENCE_LENGTH = 30          # Number of frames per gesture sequence (~1 second at 30fps)
CONFIDENCE_THRESHOLD = 0.70   # Below this → return UNKNOWN

# LSTM Model
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3
DENSE_HIDDEN_SIZE = 64

# Training
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# ──────────────────────────────────────────────
# Data Collection
# ──────────────────────────────────────────────
SAMPLES_PER_INTENT = 50       # Minimum target samples per intent
COLLECTION_FPS = 30           # Camera FPS for data collection
COLLECTION_COUNTDOWN_SEC = 3  # Countdown before recording starts
COLLECTION_RECORD_SEC = 2     # Duration of each recording in seconds

# ──────────────────────────────────────────────
# API Configuration
# ──────────────────────────────────────────────
API_HOST = os.getenv("SAMBUT_API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("PORT", os.getenv("SAMBUT_API_PORT", "7860")))
API_PREFIX = "/api/v1"

_cors_env = os.getenv("CORS_ORIGINS", "")
if _cors_env:
    CORS_ORIGINS = [origin.strip() for origin in _cors_env.split(",") if origin.strip()]
else:
    CORS_ORIGINS = [
        "http://localhost:3000",    # Next.js dev
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "https://*.vercel.app",     # Production Vercel
        "https://*.hf.space",       # Hugging Face Spaces
    ]

# ──────────────────────────────────────────────
# Speech-to-Intent (STT) Keyword Maps
# ──────────────────────────────────────────────
# Maps keywords in petugas' speech to system intents
SPEECH_INTENT_KEYWORDS = {
    "TANYA_STATUS_PASIEN": [
        "pasien baru", "pasien lama", "sudah pernah", "pertama kali",
        "pernah berobat", "pernah datang",
    ],
    "TANYA_KELUHAN": [
        "keluhan", "sakit apa", "apa yang dirasakan", "ada keluhan",
        "bagian mana", "yang sakit", "sakitnya dimana",
    ],
    "TANYA_BPJS": [
        "bpjs", "kartu", "asuransi", "jaminan", "umum",
    ],
    "KONFIRMASI": [
        "benar", "betul", "yakin", "iya", "ya kan", "setuju",
    ],
    "INSTRUKSI_TUNGGU": [
        "tunggu", "sabar", "sebentar", "antri", "giliran",
    ],
    "INSTRUKSI_MASUK": [
        "masuk", "silakan", "ruangan", "dokter",
    ],
}

# ──────────────────────────────────────────────
# Face Mesh Key Indices (for expression detection)
# ──────────────────────────────────────────────
# Selected subset of MediaPipe Face Mesh 468 landmarks
# Focusing on eyebrows, eyes, mouth for expression recognition
FACE_KEY_INDICES = [
    # Left eyebrow (3 points)
    70, 105, 55,
    # Right eyebrow (3 points)
    300, 334, 285,
    # Left eye (3 points)
    33, 158, 144,
    # Right eye (3 points)
    362, 387, 380,
    # Mouth (8 points)
    61, 146, 91, 181, 84, 17, 314, 405,
]
