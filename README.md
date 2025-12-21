# Analisis Prediksi Pendapatan (Census Income) - UAS Data Science 2025

Proyek ini bertujuan untuk memprediksi apakah pendapatan seseorang melebihi $50K/tahun menggunakan dataset UCI Adult Census. Proyek ini disusun untuk memenuhi Ujian Akhir Semester (UAS).

## 👤 Identitas
**Nama**: Wisnu
**NIM**: [233307059]
**Kelas**: TI - 5B
**Mata Kuliah**: Data Science

## 📊 Hasil Evaluasi Model
Berikut adalah perbandingan akurasi dari ketiga model yang telah dilatih:

| Model | Akurasi | Keterangan |
|-------|---------|------------|
| Logistic Regression | 82.47% | Model Baseline |
| Random Forest | 86.09% | Model Terbaik (Juara) |
| Deep Learning (ANN) | 85.10% | Model Jaringan Saraf Tiruan |

*Catatan: Random Forest memberikan performa terbaik karena mampu menangani hubungan non-linear dalam data demografi.*

## 📂 Struktur Folder
- `data/`: Dataset (Adult Census).
- `notebooks/`: Analisis EDA dan eksperimen.
- `src/`: Source code Python.
- `models/`: File model (.pkl dan .h5) yang sudah dilatih.

## 🚀 Cara Menjalankan
1. Clone repository ini.
2. Install library: `pip install -r requirements.txt`
3. Jalankan notebook di folder `notebooks/`.