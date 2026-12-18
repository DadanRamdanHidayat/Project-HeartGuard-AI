# 🫀 HeartGuard AI
> Sistem Skrining Awal Risiko Penyakit Jantung Berbasis Deep Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?style=flat-square&logo=tensorflow)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)
![Accuracy](https://img.shields.io/badge/Accuracy-88.59%25-green?style=flat-square)
![AUC](https://img.shields.io/badge/AUC-0.9342-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## 📌 Tentang Project

**HeartGuard AI** adalah aplikasi web berbasis Deep Learning yang dirancang untuk mendeteksi dini risiko penyakit jantung. Sistem ini menggunakan model **Multi-Layer Perceptron (MLP)** yang dilatih pada dataset **Heart Failure Prediction (Kaggle 2021)** untuk memprediksi probabilitas risiko kardiovaskular berdasarkan data kesehatan pengguna.

Project ini sejalan dengan **SDG #3 — Good Health and Well-being**, menyediakan akses skrining kesehatan jantung yang **gratis, cepat, dan mudah digunakan**.

---

## ✨ Fitur Utama

- 🔮 **Prediksi Real-time** — Hasil prediksi risiko dalam hitungan detik via Flask API
- 📊 **Data Insight Dashboard** — Visualisasi analisis dataset interaktif dengan Chart.js
- 🧠 **Model MLP** — Deep Learning dengan arsitektur 4 layer, akurasi 88.59%
- 📱 **Responsive UI** — Tampilan optimal di desktop & mobile (Tailwind CSS)
- 🎨 **MDI Icons** — Material Design Icons di seluruh antarmuka
- 🔒 **Privasi Terjaga** — Data tidak disimpan ke database

---

## 📊 Performa Model

| Metrik | Nilai |
|--------|-------|
| **Accuracy** | 88.59% |
| **AUC** | 0.9342 |
| **Precision** | 88.57% |
| **Recall** | 91.18% |
| **F1-Score** | 0.90 |
| **Test Samples** | 184 |

### Confusion Matrix
```
                Pred Sehat   Pred Berisiko
Real Sehat   :     70             12
Real Berisiko:      9             93
```
> Hanya 9 kasus berisiko yang tidak terdeteksi (False Negative) dari 184 sampel test.

---

## 🗂️ Struktur Project

```
heartguard/
├── app.py                    # Flask backend & REST API
├── train.py                  # Script training model MLP
├── requirements.txt          # Python dependencies
├── README.md
│
├── model/
│   ├── model.keras           # Model MLP hasil training (best checkpoint)
│   ├── scaler.pkl            # StandardScaler untuk preprocessing input
│   └── training_history.png  # Plot accuracy/loss/auc per epoch
│
├── data/
│   └── heart.csv             # Dataset Heart Failure Prediction (Kaggle 2021)
│
├── templates/
│   ├── index.html            # Halaman beranda
│   ├── insight.html          # Dashboard data insight & visualisasi
│   ├── prediction.html       # Form prediksi risiko
│   └── about.html            # Tentang project & metodologi
│
└── static/
    └── img/
        └── hero-heart.jpg    # Gambar hero section
```

---

## 🧠 Arsitektur Model MLP

```
Input Layer  (13 fitur setelah encoding)
     ↓
Dense (64)   → BatchNorm → ReLU → Dropout(0.3)
     ↓
Dense (32)   → BatchNorm → ReLU → Dropout(0.3)
     ↓
Dense (16)   → ReLU → Dropout(0.2)
     ↓
Output (1)   → Sigmoid → probabilitas (0.0 – 1.0)
```

| Parameter | Nilai |
|-----------|-------|
| Optimizer | Adam (lr = 0.001) |
| Loss Function | Binary Crossentropy |
| Max Epochs | 100 (Early Stopping aktif) |
| Best Epoch | 8 |
| Batch Size | 32 |
| Train / Test Split | 80 : 20 |
| Validation Split | 15% dari data train |

---

## 📋 Fitur Klinis yang Digunakan

Dataset: **Heart Failure Prediction Dataset** — [Kaggle fedesoriano](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
918 sampel pasien, 11 fitur klinis.

| Fitur | Tipe | Keterangan |
|-------|------|-----------|
| `Age` | Numerik | Usia pasien (tahun) |
| `Sex` | Kategorikal | `M` = Pria, `F` = Wanita |
| `ChestPainType` | Kategorikal | `ATA` / `NAP` / `ASY` / `TA` |
| `RestingBP` | Numerik | Tekanan darah saat istirahat (mm Hg) |
| `Cholesterol` | Numerik | Kolesterol serum (mg/dl) |
| `FastingBS` | Biner | Gula darah puasa > 120 mg/dl (`0`/`1`) |
| `RestingECG` | Kategorikal | `Normal` / `ST` / `LVH` |
| `MaxHR` | Numerik | Detak jantung maksimum saat olahraga (bpm) |
| `ExerciseAngina` | Kategorikal | `Y` = Ya, `N` = Tidak |
| `Oldpeak` | Numerik | ST depression akibat olahraga (0.0 – 6.0) |
| `ST_Slope` | Kategorikal | `Up` / `Flat` / `Down` |

> Kolom kategorikal di-encode menggunakan `pd.get_dummies(drop_first=True)` saat training, sehingga jumlah fitur menjadi **15 kolom** setelah encoding.

---

## 🚀 Cara Menjalankan

### 1. Clone Repository
```bash
git clone https://github.com/dadanramdanhidayat/heartguard-ai.git
cd heartguard-ai
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Siapkan Dataset
Download dataset dari [Kaggle — Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), letakkan di:
```
data/heart.csv
```

### 4. Training Model
```bash
python train.py
```

Output setelah training selesai:
```
✅ Model  → model/model.keras
✅ Scaler → model/scaler.pkl
📊 Plot   → model/training_history.png
```

### 5. Jalankan Flask
```bash
python app.py
```

### 6. Buka Browser
```
http://localhost:5000
```

---

## 🔌 REST API

### `POST /api/predict`
Menerima data kesehatan pasien, mengembalikan prediksi risiko dari model MLP.

**Request Body (JSON):**
```json
{
  "age": 55,
  "sex": "M",
  "cp": "ASY",
  "restingBP": 145,
  "cholesterol": 280,
  "fastingBS": 0,
  "restingECG": "Normal",
  "maxHR": 120,
  "exang": "Y",
  "oldpeak": 2.5,
  "stSlope": "Flat"
}
```

**Response (JSON):**
```json
{
  "status": "ok",
  "probability": 0.8741,
  "level": "high",
  "contributors": [
    { "factor": "Chest Pain Type",         "impact": 0.45 },
    { "factor": "Exercise Induced Angina", "impact": 0.18 },
    { "factor": "ST Depression (Oldpeak)", "impact": 0.20 },
    { "factor": "Tekanan Darah Tinggi",    "impact": 0.13 }
  ]
}
```

**Level Risiko:**
| Level | Probabilitas | Keterangan |
|-------|-------------|------------|
| `low` | < 35% | Risiko Rendah — kondisi relatif baik |
| `moderate` | 35% – 65% | Risiko Sedang — perlu konsultasi dokter |
| `high` | > 65% | Risiko Tinggi — segera periksa ke dokter |

---

### `GET /api/status`
Mengecek apakah model dan scaler sudah ter-load dengan benar.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "scaler_loaded": true
}
```

---

## 📦 Dependencies

| Package | Versi | Fungsi |
|---------|-------|--------|
| `flask` | 3.0.3 | Web framework & routing |
| `tensorflow` | 2.16.1 | Load & inferensi model MLP |
| `keras` | 3.3.3 | API model Deep Learning |
| `scikit-learn` | 1.5.0 | StandardScaler, metrics evaluasi |
| `pandas` | 2.2.2 | Baca & manipulasi `heart.csv` |
| `numpy` | 1.26.4 | Array numerik untuk prediksi |
| `joblib` | 1.4.2 | Simpan & load `scaler.pkl` |
| `matplotlib` | 3.9.0 | Plot training history |

Install semua sekaligus:
```bash
pip install -r requirements.txt
```

---

## 🌐 Halaman Web

| Route | Template | Deskripsi |
|-------|----------|-----------|
| `/` | `index.html` | Beranda — hero, statistik, fitur |
| `/insight` | `insight.html` | Dashboard visualisasi dataset |
| `/prediction` | `prediction.html` | Form prediksi risiko jantung |
| `/about` | `about.html` | Arsitektur model, metodologi, tim |

---

## ⚠️ Disclaimer

> Hasil prediksi HeartGuard AI **hanya bersifat skrining awal** dan **bukan merupakan diagnosis medis**. Selalu konsultasikan kondisi kesehatan Anda dengan tenaga medis atau dokter spesialis jantung yang berkompeten.

---

## 📄 Lisensi

Distributed under the **MIT License**.

---

<p align="center">
  Dibuat dengan ❤️ untuk mendukung <strong>SDG #3 — Good Health and Well-being</strong>
</p>
