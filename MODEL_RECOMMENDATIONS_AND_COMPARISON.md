# Panduan Rekomendasi, Sumber Dataset, & Perbandingan Model BISINDO (SAMBUT GEMASTIK 2026)

Dokumen ini disusun sebagai panduan **trial-and-error** bagi AI/ML Engineer dalam mengeksplorasi, membandingkan, serta mengintegrasikan berbagai pendekatan model dan dataset Bahasa Isyarat Indonesia (BISINDO) ke dalam repositori [`sambut-ai`](file:///d:/ppl%202026%20gemastik/sambut-ai).

---

## 📊 1. Matriks Perbandingan Model & Pendekatan ML

| Karakteristik | 1. BiLSTM + MediaPipe (Model Utama SAMBUT) | 2. EfficientNet-B3 (HuggingFace) | 3. SSD MobileNet V2 / YOLOv8 | 4. WL-BISINDO Baseline (.h5) | 5. CNN-3D / ResNet3D (Raw Video) |
|---|---|---|---|---|---|
| **Jenis Input** | Koordinat 261 Landmark (JSON/Numpy) | Gambar Frame RGB (Pixel) | Video/Frame Bounding Box | Koordinat / Feature Vector | Video Sequence Mentah (T, H, W, C) |
| **Fokus Deteksi** | Gestur Kata / Sequence Temporal (`YA`, `SAKIT`, dll) | Alfabet Statis (Huruf A–Z) | Deteksi Tangan / Objek Isyarat | Gestur Kata Terisolasi (32 kata) | Gestur Dinamis Kompleks |
| **Inference Latency** | **Sangat Cepat (< 15 ms)** | Sedang (~50-100 ms) | Cepat (~20-40 ms) | Cepat (~15-30 ms) | Lambat (~150-400 ms) |
| **Kebutuhan Resource** | Ringan (Bisa di CPU Tablet / Web Browser) | Butuh GPU / NPU | Ringan-Sedang | Ringan | Butuh GPU Tinggi |
| **Robustness (Cahaya/BG)** | **Tinggi** (MediaPipe mengatasi variasi background) | Rendah-Sedang (Sensitif cahaya) | Sedang | Tinggi | Rendah (Sensitif latar belakang) |
| **Ukuran File Model** | **Sangat Kecil (< 5 MB)** | ~50 MB | ~15-30 MB | ~10 MB | > 100 MB |
| **Kemudahan Integrasi PWA**| **Sangat Mudah** (MediaPipe JS + FastAPI) | Sedang | Sedang | **Sangat Mudah** | Sulit |
| **Rekomendasi Gemastik** | ⭐⭐⭐⭐⭐ (Terbaik untuk Demo Real-Time) | ⭐⭐⭐ (Hanya untuk Ejaan Nama) | ⭐⭐⭐⭐ (Deteksi Bounding Box) | ⭐⭐⭐⭐ (Cocok Pre-train) | ⭐⭐ (Overkill & Laggy di Tablet) |

---

## 🌐 2. Katalog Model & Dataset Open-Source Siap Pakai

### A. Hugging Face Models
1. **`Syizuril/bisindo-sign-language`**
   - **Tipe:** Image Classification (PyTorch `.pth`)
   - **Deskripsi:** Model EfficientNet-B3 untuk 26 kelas alfabet BISINDO (A-Z).
   - **Link:** [https://huggingface.co/Syizuril/bisindo-sign-language](https://huggingface.co/Syizuril/bisindo-sign-language)
   - **Kapan Digunakan:** Jika sistem SAMBUT ingin menambahkan fitur *ejaan nama pasien* huruf demi huruf.

### B. GitHub Repositories (Weights & Code)
1. **`Patuli-Pahlawan-Tuli/Patuli-ML`**
   - **Tipe:** Object Detection (SSD MobileNet V2 / TFLite)
   - **Deskripsi:** Model deteksi gestur real-time untuk aplikasi aksesibilitas Tuli.
   - **Link:** [https://github.com/Patuli-Pahlawan-Tuli/Patuli-ML](https://github.com/Patuli-Pahlawan-Tuli/Patuli-ML)
2. **`AceKinnn/WL-BISINDO`**
   - **Tipe:** Word-Level BISINDO Baseline Model (TensorFlow / Keras `.h5`)
   - **Deskripsi:** 1.600 video dari 32 isyarat terisolasi varian Banten + script baseline.
   - **Link:** [https://github.com/AceKinnn/WL-BISINDO](https://github.com/AceKinnn/WL-BISINDO)
3. **`khairul3/BISINDO-Sign-Language-Recognition`**
   - **Tipe:** MediaPipe Landmarks + Random Forest / LSTM
   - **Link:** [https://github.com/khairul3/BISINDO-Sign-Language-Recognition](https://github.com/khairul3/BISINDO-Sign-Language-Recognition)
4. **`daf2a/Sign_Language_Translator_Web_App`**
   - **Tipe:** YOLOv8 + CNN Classifier
   - **Link:** [https://github.com/daf2a/Sign_Language_Translator_Web_App](https://github.com/daf2a/Sign_Language_Translator_Web_App)

### C. Kaggle & Dataset Repositories
1. **WL-BISINDO / BISINDO-12 (Kaggle):**
   - Subset 12 kata dasar lengkap dengan file fitur `.npy` MediaPipe yang sudah diekstraksi (*Terima Kasih, Maaf, Belajar, Cari, Hari, Ingat, Lagi, Makan, Motor, Saya, Tuli, Air*).
   - **Link:** [https://www.kaggle.com/search?q=WL-BISINDO](https://www.kaggle.com/search?q=WL-BISINDO)
2. **Mendeley Data & Roboflow Universe:**
   - [Mendeley Data BISINDO](https://data.mendeley.com/)
   - [Roboflow Universe BISINDO](https://universe.roboflow.com/search?q=bisindo)

---

## 🛠️ 3. Panduan Trial & Error di Repositori `sambut-ai`

### Skenario A: Menggunakan File Model Jadi (`.h5` / `.keras`)
Jika Anda mengunduh atau mengekspor bobot model Keras dari internet:
1. Simpan file model ke `checkpoints/best_model.h5` atau `checkpoints/best_model.keras`.
2. Jalankan server FastAPI:
   ```bash
   cd sambut-ai
   .\venv\Scripts\activate
   uvicorn api.main:app --reload --port 8000
   ```
3. Engine `SignLanguageInference` di `api/inference.py` secara otomatis me-load model tersebut dan menonaktifkan Mock Mode.

### Skenario B: Pre-train dengan Dataset WL-BISINDO + Fine-Tune Lokal
1. Download dataset **BISINDO-12** dari Kaggle.
2. Letakkan file `.npy` ke dalam folder `data/raw/{NAMA_INTENT}/`.
3. Tambahkan 10-15 sampel lokal Anda menggunakan webcam collector:
   ```bash
   python -m data_collector.collector --intent YA --signer_id 1
   ```
4. Jalankan augmentasi & training:
   ```bash
   python -m data_collector.augment --data_dir data/raw --output_dir data/processed --factor 3
   python -m training.train --data_dir data/processed --epochs 100
   python -m training.evaluate --model_path checkpoints/best_model.keras --data_dir data/processed
   ```

### Skenario C: Konversi Model ke Format ONNX / TFLite (Untuk Inference Super Cepat)
Jika ingin mengonversi model terlatih ke ONNX:
```python
import tf2onnx
import tensorflow as tf

model = tf.keras.models.load_model('checkpoints/best_model.keras')
spec = (tf.TensorSpec((None, 30, 261), tf.float32, name="landmarks"),)
output_path = "checkpoints/best_model.onnx"

model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, output_path=output_path)
print(f"Model ONNX tersimpan di {output_path}")
```

---

## 🎯 4. Kesimpulan Rekomendasi untuk Kompetisi GEMASTIK

1. **Gunakan Pendekatan MediaPipe + BiLSTM (Arsitektur `sambut-ai` Saat Ini):**  
   Pendekatan ini memberikan **rasio performa vs resource terbaik**. Dengan mengekstrak koordinat titik Landmark di browser/server dan memprosesnya dengan BiLSTM ringan, aplikasi tidak akan *lag* saat didemokan di tablet Puskesmas.
2. **Utamakan 5 Intent MVP yang Stabil:**  
   Sesuai prinsip sprint PRD: *"5 intent yang stabil jauh lebih berharga daripada 20 intent yang setengah jadi"*. Fokus pada keberhasilan alur demo `YA`, `TIDAK`, `TERIMA_KASIH`, `SAKIT`, dan `TOLONG`.
