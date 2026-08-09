---
title: SAMBUT AI API Backend
emoji: 🤟
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.28.3
app_file: app.py
pinned: false
---

# SAMBUT AI/ML Backend

> **Sistem Pengenalan Bahasa Isyarat BISINDO untuk Pelayanan Puskesmas**
> 
> GEMASTIK XIX 2026 — Sprint 50% MVP

## 🏗️ Arsitektur

```
┌─────────────────────────────────────────────────────────┐
│                    SAMBUT AI Pipeline                    │
├────────────────────┬────────────────────────────────────┤
│   Computer Vision  │        Speech-to-Intent            │
│                    │                                    │
│  Webcam/Tablet     │   Web Speech API (Browser)         │
│       ↓            │          ↓                         │
│  MediaPipe         │   Raw Transcription                │
│  Holistic          │          ↓                         │
│       ↓            │   Keyword Matching                 │
│  Landmark          │   + Fuzzy Match                    │
│  Extraction        │          ↓                         │
│       ↓            │   Intent Petugas                   │
│  BiLSTM            │                                    │
│  Classifier        │                                    │
│       ↓            │                                    │
│  Intent Pasien     │                                    │
│  + Confidence      │                                    │
├────────────────────┴────────────────────────────────────┤
│                   FastAPI Backend                        │
│  POST /api/v1/sign/predict   POST /api/v1/speech/parse  │
│  GET  /health                                           │
├─────────────────────────────────────────────────────────┤
│                  Next.js Frontend (PWA)                  │
│              (dikerjakan tim Full-Stack)                 │
└─────────────────────────────────────────────────────────┘
```

## 📦 Struktur Project

```
sambut-ai/
├── config.py                 # Centralized configuration
├── requirements.txt          # Python dependencies
├── README.md                 # Dokumentasi ini
│
├── data_collector/           # Tool untuk merekam dataset BISINDO
│   ├── collector.py          # Webcam recorder + landmark extraction
│   └── augment.py            # Data augmentation
│
├── pipeline/                 # Feature extraction pipeline
│   ├── landmark_extractor.py # MediaPipe Holistic wrapper
│   └── preprocessor.py       # Data loading, splitting, normalization
│
├── models/                   # Model architecture
│   └── lstm_classifier.py    # BiLSTM gesture classifier
│
├── training/                 # Training & evaluation
│   ├── train.py              # Training loop
│   └── evaluate.py           # Metrics & confusion matrix
│
├── api/                      # FastAPI backend
│   ├── main.py               # App entrypoint
│   ├── schemas.py            # Pydantic request/response models
│   ├── inference.py          # Model inference engine
│   ├── api_contract.md       # API docs for Full-Stack team
│   └── routers/
│       ├── sign_router.py    # /api/v1/sign/predict
│       └── speech_router.py  # /api/v1/speech/parse
│
├── tests/                    # Unit & integration tests
│   ├── test_api.py
│   └── test_pipeline.py
│
├── data/                     # Dataset (gitignored)
│   ├── raw/                  # Raw recorded landmarks
│   └── processed/            # Preprocessed training data
│
├── checkpoints/              # Trained model files (gitignored)
└── logs/                     # Training logs & evaluation reports
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
cd sambut-ai
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Collect Data

```bash
# Record samples untuk intent "YA" (signer ID 1)
python -m data_collector.collector --intent YA --signer_id 1

# Record semua intent secara berurutan
python -m data_collector.collector --all --signer_id 1
```

### 3. Augment Data

```bash
python -m data_collector.augment --data_dir data/raw --output_dir data/augmented --factor 3
```

### 4. Train Model

```bash
python -m training.train --data_dir data/raw --epochs 100
```

### 5. Evaluate Model

```bash
python -m training.evaluate --model_path checkpoints/best_model.keras --data_dir data/processed
```

### 6. Run API Server

```bash
# Development mode (mock inference, tanpa model terlatih)
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Production mode (dengan model terlatih)
SAMBUT_MODEL_PATH=checkpoints/best_model.keras uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 7. Test Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Sign prediction (mock)
curl -X POST http://localhost:8000/api/v1/sign/predict \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "landmarks": [[0.1, 0.2, ...]]}'

# Speech parsing
curl -X POST http://localhost:8000/api/v1/speech/parse \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "text": "ada keluhan apa?"}'
```

## 🎯 Intent MVP

| Intent | Gestur BISINDO | Use Case |
|--------|---------------|----------|
| `YA` | Anggukan + tangan mengepal naik-turun | Konfirmasi jawaban |
| `TIDAK` | Gelengan + tangan terbuka ayun horizontal | Menolak/bantah |
| `TERIMA_KASIH` | Tangan di dagu → gerak menjauh ke depan | Penutup interaksi |
| `SAKIT` | Tangan memegang bagian tubuh + ekspresi | Melaporkan keluhan |
| `TOLONG` | Satu tangan menumpu di atas tangan lain | Meminta bantuan |

## ⚙️ Konfigurasi

Semua hyperparameter & konstanta ada di `config.py`. Yang paling sering di-tweak:

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `CONFIDENCE_THRESHOLD` | 0.70 | Di bawah ini → return UNKNOWN |
| `SEQUENCE_LENGTH` | 30 | Jumlah frame per gestur (~1 detik) |
| `LSTM_HIDDEN_SIZE` | 128 | Ukuran hidden state LSTM |
| `LEARNING_RATE` | 1e-3 | Learning rate optimizer |
| `EARLY_STOPPING_PATIENCE` | 10 | Epochs tanpa improvement sebelum stop |

## 📊 Target Metrics (Sprint 50%)

- **Akurasi:** > 80% pada 5 intent (3 signer)
- **Inference Latency:** < 200ms per prediction
- **Confidence Threshold:** 70% (di bawah ini → UNKNOWN)
- **Demo Stability:** 5 intent stabil > 20 intent setengah jadi

## 🔗 Untuk Tim AI/ML & Full-Stack

- Lihat **[`MODEL_RECOMMENDATIONS_AND_COMPARISON.md`](file:///d:/ppl%202026%20gemastik/sambut-ai/MODEL_RECOMMENDATIONS_AND_COMPARISON.md)** untuk perbandingan detail antar model (EfficientNet, YOLO, BiLSTM, CNN-3D), link dataset publik (WL-BISINDO, Kaggle), dan panduan trial-error.
- Lihat **[`api/api_contract.md`](file:///d:/ppl%202026%20gemastik/sambut-ai/api/api_contract.md)** untuk dokumentasi lengkap API endpoints, format request/response, dan contoh integrasi Next.js.

## 📄 Lisensi

Internal — GEMASTIK XIX 2026
