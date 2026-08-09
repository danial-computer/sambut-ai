# SAMBUT AI — API Contract

> Dokumen ini untuk **tim Full-Stack (Next.js)**. Berisi semua endpoint, format request/response, dan contoh integrasi.

## Base URL

```
Development: http://localhost:8000
Production:  TBD
```

## Authentication

Saat ini belum ada auth. Akan ditambahkan jika diperlukan.

---

## Endpoints

### 1. Health Check

```
GET /health
```

**Response** `200 OK`
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "0.1.0",
  "supported_intents": ["YA", "TIDAK", "TERIMA_KASIH", "SAKIT", "TOLONG"]
}
```

> **Catatan:** `model_loaded: false` artinya server berjalan dalam mock mode (untuk development). Prediksi sign language akan mengembalikan intent acak.

---

### 2. Sign Language Prediction

```
POST /api/v1/sign/predict
```

Menerima sequence landmark dari MediaPipe Holistic dan mengembalikan intent pasien.

**Request Body**
```json
{
  "session_id": "sess_12345",
  "landmarks": [
    [0.12, -0.05, 0.01, 0.15, ...],
    [0.13, -0.04, 0.02, 0.14, ...],
    ...
  ]
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `session_id` | `string` | ✅ | ID sesi komunikasi |
| `landmarks` | `float[][]` | ✅ | Array of 30 frames, masing-masing 261 float (landmark coordinates) |

**Response** `200 OK`
```json
{
  "status": "success",
  "intent": "TERIMA_KASIH",
  "confidence": 0.92,
  "is_reliable": true,
  "session_id": "sess_12345"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | `string` | `"success"` atau `"error"` |
| `intent` | `string` | Intent terdeteksi: `YA`, `TIDAK`, `TERIMA_KASIH`, `SAKIT`, `TOLONG`, atau `UNKNOWN` |
| `confidence` | `float` | Skor kepercayaan (0.0 – 1.0) |
| `is_reliable` | `bool` | `true` jika confidence ≥ 0.70, `false` jika di bawah threshold |
| `session_id` | `string` | Echo dari session_id request |

**Contoh penggunaan di Next.js:**
```typescript
const predictSign = async (landmarks: number[][]) => {
  const response = await fetch('http://localhost:8000/api/v1/sign/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      landmarks: landmarks,  // 30 frames × 261 features
    }),
  });
  const data = await response.json();
  
  if (data.is_reliable) {
    // Tampilkan intent ke UI
    displayIntent(data.intent, data.confidence);
  } else {
    // Tampilkan "Tidak terdeteksi, coba lagi"
    showRetryMessage();
  }
};
```

---

### 3. Speech Intent Parsing

```
POST /api/v1/speech/parse
```

Menerima teks transkripsi dari Web Speech API dan mengembalikan intent petugas.

**Request Body**
```json
{
  "session_id": "sess_12345",
  "text": "ada keluhan apa yang dirasakan?",
  "context": "consultation"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `session_id` | `string` | ✅ | ID sesi komunikasi |
| `text` | `string` | ✅ | Teks transkripsi dari Web Speech API |
| `context` | `string` | ❌ | Konteks saat ini (opsional) |

**Response** `200 OK`
```json
{
  "status": "success",
  "intent": "TANYA_KELUHAN",
  "confidence": 0.43,
  "matched_keywords": ["keluhan", "apa yang dirasakan"],
  "session_id": "sess_12345"
}
```

**Daftar Intent Petugas:**

| Intent | Trigger Keywords |
|--------|-----------------|
| `TANYA_STATUS_PASIEN` | "pasien baru", "pasien lama", "sudah pernah", "pertama kali" |
| `TANYA_KELUHAN` | "keluhan", "sakit apa", "apa yang dirasakan", "bagian mana" |
| `TANYA_BPJS` | "bpjs", "kartu", "asuransi", "umum" |
| `KONFIRMASI` | "benar", "betul", "yakin", "setuju" |
| `INSTRUKSI_TUNGGU` | "tunggu", "sabar", "sebentar", "antri" |
| `INSTRUKSI_MASUK` | "masuk", "silakan", "ruangan", "dokter" |

**Contoh penggunaan di Next.js:**
```typescript
// Menggunakan Web Speech API
const recognition = new webkitSpeechRecognition();
recognition.lang = 'id-ID';
recognition.continuous = false;

recognition.onresult = async (event) => {
  const transcript = event.results[0][0].transcript;
  
  const response = await fetch('http://localhost:8000/api/v1/speech/parse', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      text: transcript,
    }),
  });
  const data = await response.json();
  // Gunakan data.intent untuk menentukan langkah selanjutnya di UI
};

recognition.start();
```

---

## Error Codes

| Status | Deskripsi |
|--------|-----------|
| `400` | Bad Request — payload salah (jumlah frame/dimensi salah) |
| `422` | Unprocessable Entity — validasi Pydantic gagal |
| `500` | Internal Server Error — error saat inference |
| `503` | Service Unavailable — model belum di-load |

**Error Response Format:**
```json
{
  "detail": "Expected 30 frames, got 15"
}
```

---

## Landmark Format (261 Features)

Setiap frame terdiri dari 261 float yang merupakan gabungan:

| Komponen | Jumlah Landmark | Koordinat | Total |
|----------|----------------|-----------|-------|
| Left Hand | 21 | x, y, z | 63 |
| Right Hand | 21 | x, y, z | 63 |
| Upper Body Pose | 25 | x, y, z | 75 |
| Face Key Points | 20 | x, y, z | 60 |
| **Total** | | | **261** |

Semua koordinat sudah di-normalize relatif terhadap shoulder center (titik tengah antara bahu kiri & kanan).

---

## MediaPipe Integration (Frontend)

Untuk mengekstrak landmark di frontend, gunakan MediaPipe Holistic:

```typescript
import { Holistic } from '@mediapipe/holistic';

const holistic = new Holistic({
  locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${file}`,
});

holistic.setOptions({
  modelComplexity: 1,
  smoothLandmarks: true,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5,
});

// Setiap frame, kirim landmarks ke buffer
// Setelah 30 frames terkumpul, kirim ke /api/v1/sign/predict
```

---

## Future Plans

- **WebSocket**: Real-time streaming untuk inference tanpa perlu buffer 30 frame
- **On-device inference**: TensorFlow.js untuk mengurangi latency
- **Session management**: Track conversation state di server
