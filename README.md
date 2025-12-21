# 📘 Prediksi Pendapatan Penduduk (Census Income)
Proyek Data Science untuk Klasifikasi Pendapatan Menggunakan Machine Learning & Deep Learning.

## 👤 Informasi
- **Nama:** Wisnu Adi Pradana
- **Kelas:** TI - 5B
- **NPM:** 233307059
- **Repo:** [MASUKKAN LINK GITHUB KAMU DI SINI]
- **Video:** [MASUKKAN LINK VIDEO KAMU DI SINI]

---

# 1. 🎯 Ringkasan Proyek
- Menyelesaikan permasalahan klasifikasi pendapatan (Binary Classification) pada domain sosial-ekonomi.
- Melakukan data preparation (Cleaning, Encoding, Scaling).
- Membangun 3 model: **Logistic Regression (Baseline)**, **Random Forest (Advanced)**, **Neural Network (Deep Learning)**.
- Melakukan evaluasi dan menentukan model terbaik berdasarkan akurasi.

---

# 2. 📄 Problem & Goals
**Problem Statements:** - Sulitnya memetakan profil demografi penduduk secara manual untuk menentukan status ekonomi.
- Dibutuhkan model otomatis yang dapat memprediksi apakah seseorang berpenghasilan >$50K berdasarkan data sensus.

**Goals:** - Membangun model ML dengan akurasi di atas 80%.
- Membandingkan performa antara model konvensional (ML) dan Deep Learning.

---
## 📁 Struktur Folder
project/ │ ├── data/ # Dataset (adult.data) │ ├── notebooks/ # Jupyter notebooks (analysis.ipynb) │ ├── src/ # Source code (training.py) │

├── models/ # Saved models │ ├── model_lr.pkl │ ├── model_rf.pkl │ └── model_dl.h5 │ ├── requirements.txt # Dependencies ├── .gitignore └── README.md

---

# 3. 📊 Dataset
- **Sumber:** UCI Machine Learning Repository (Adult Census Income)
- **Jumlah Data:** 32.561 baris
- **Tipe:** Tabular Data

### Fitur Utama
| Fitur | Deskripsi |
|------|-----------|
| age | Usia responden |
| education | Tingkat pendidikan terakhir |
| occupation | Jenis pekerjaan |
| hours-per-week | Jam kerja per minggu |
| income | Target (>50K atau <=50K) |

---

# 4. 🔧 Data Preparation
- **Cleaning:** Menghapus baris dengan nilai kosong (missing values).
- **Transformasi:** Label Encoding untuk fitur kategorikal.
- **Scaling:** StandardScaler untuk normalisasi fitur numerik (Wajib untuk Deep Learning).
- **Splitting:** 80% Train, 20% Test.

---

# 5. 🤖 Modeling
- **Model 1 – Baseline:** Logistic Regression (Model linear sederhana).
- **Model 2 – Advanced ML:** Random Forest Classifier (Ensemble learning dengan 100 trees).
- **Model 3 – Deep Learning:** Neural Network (MLP) dengan 3 layer menggunakan TensorFlow/Keras.

---

# 6. 🧪 Evaluation
**Metrik:** Accuracy

### Hasil Singkat
| Model | Score | Catatan |
|-------|--------|---------|
| Baseline (LR) | 82.47% | Cukup baik untuk model dasar |
| Advanced (RF) | 86.09% | **Model Terbaik (Best Model)** |
| Deep Learning | 85.10% | Sangat kompetitif, butuh tuning lebih lanjut |

---

# 7. 🏁 Kesimpulan
- Model terbaik: **Random Forest** (86.09%).
- Alasan: Mampu menangkap pola non-linear yang kompleks antar variabel demografi tanpa perlu scaling yang ketat (meskipun scaling tetap dilakukan).
- Insight penting: Usia dan jam kerja sangat mempengaruhi tingkat pendapatan.

---

# 8. 🔮 Future Work
- [ ] Tuning Hyperparameter (GridSearch)
- [ ] Mengatasi imbalanced data dengan SMOTE
- [ ] Deployment ke Web App (Streamlit)

---

# 9. 🔁 Reproducibility
Gunakan environment:
`pip install -r requirements.txt`