## INFORMASI PROYEK

**Judul Proyek:** Prediksi Pendapatan Penduduk (Census Income) Menggunakan Machine Learning dan Deep Learning

**Nama Mahasiswa:** Wisnu Adi Pradana  
**NIM:** 233307059  
**Program Studi:** Teknologi Informasi  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin  
**Tahun Akademik:** 2025/Genap  
**Link GitHub Repository:** [https://github.com/wisnubaik/UAS_DataScience_2025.git]  
**Link Video Pembahasan:** [https://drive.google.com/file/d/1DRPI_8Je5HGiviADmxk-m4vmz0-nRKK_/view?usp=sharing]

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. Memahami konteks masalah dan merumuskan problem statement secara jelas
2. Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. Melakukan data preparation yang sesuai dengan karakteristik dataset
4. Mengembangkan tiga model machine learning yang terdiri dari (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML
6. Melaporkan hasil eksperimen secara ilmiah dan sistematis
7. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
8. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW

### 2.1 Latar Belakang
Pendapatan individu merupakan indikator ekonomi yang krusial. Pemerintah dan perusahaan seringkali membutuhkan data klasifikasi pendapatan (misalnya: Siapa yang bergaji tinggi >$50K?) untuk keperluan subsidi tepat sasaran atau marketing. Namun, sensus manual memakan biaya besar.

Proyek ini bertujuan membangun sistem otomatis menggunakan dataset **Adult Census Income** untuk memprediksi kategori pendapatan seseorang berdasarkan atribut demografi seperti usia, pendidikan, dan pekerjaan.

**Referensi:**
> Kohavi, R. (1996). *Scaling Up the Accuracy of Naive-Bayes Classifiers: A Decision-Tree Hybrid*.

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING

### 3.1 Problem Statements
1. Bagaimana cara mengolah data mentah sensus yang memiliki tipe campuran (kategorikal dan numerik) serta *missing values* agar siap dimodelkan oleh mesin?
2. Apakah algoritma Machine Learning mampu membedakan pola pendapatan tinggi (>$50K) dan rendah (<=$50K) hanya berdasarkan atribut demografi publik?
3. Model manakah yang memberikan performa terbaik dalam hal akurasi antara Logistic Regression (Baseline), Random Forest (Ensemble), dan Deep Learning (Neural Network)?

### 3.2 Goals
1. Membangun sistem prediksi otomatis yang dapat membersihkan dan memproses data sensus.
2. Mengembangkan tiga jenis model pembelajaran mesin untuk klasifikasi biner pendapatan.
3. Mencapai akurasi prediksi minimal 80% pada data pengujian (*test set*) untuk memastikan model layak digunakan.

### 3.3 Solution Approach

Mahasiswa menggunakan **tiga model** dengan komposisi sebagai berikut:

#### **Model 1 – Baseline Model**
**Logistic Regression**
Saya memilih Logistic Regression sebagai model *baseline*.
**Alasan:**
Masalah ini adalah masalah klasifikasi biner (output hanya 0 atau 1). Logistic Regression adalah algoritma statistik yang paling sederhana dan efisien untuk kasus ini. Model ini akan menjadi tolok ukur (benchmark); jika model yang lebih kompleks (seperti Deep Learning) tidak bisa mengalahkan akurasi Logistic Regression, maka penggunaan model kompleks tersebut menjadi tidak efisien.

#### **Model 2 – Advanced / ML Model**
**Random Forest Classifier**
Saya memilih Random Forest sebagai model *advanced*.
**Alasan:**
Dataset Census Income memiliki banyak fitur kategorikal dan numerik yang kompleks. Random Forest adalah metode *ensemble* (kumpulan pohon keputusan) yang sangat tangguh (*robust*) terhadap data tabular. Keunggulannya adalah mampu menangkap hubungan non-linear antar fitur dan lebih tahan terhadap *overfitting* dibandingkan Decision Tree tunggal.

#### **Model 3 – Deep Learning Model (WAJIB)**
**Multilayer Perceptron (MLP) / Artificial Neural Network**

**Jenis Implementasi:**
**A. Tabular Data** (Karena data berupa tabel CSV, bukan gambar atau teks).

**Alasan Pemilihan:**
Dataset ini memiliki 14 fitur input yang terstruktur. Arsitektur MLP dengan *Fully Connected Layers* (Dense Layers) sangat cocok untuk mengekstraksi pola dari data tabular setelah dilakukan proses standardisasi (*scaling*).

**Strategi Deep Learning:**
- **Arsitektur:** Menggunakan 3 layer utama (Input Layer, Hidden Layer dengan Dropout, dan Output Layer).
- **Aktivasi:** Menggunakan `ReLU` untuk hidden layer agar proses belajar cepat, dan `Sigmoid` di output layer karena target prediksi adalah biner (0 atau 1).
- **Minimum Requirements:**
  - ✅ Model ditraining selama **20 Epochs**.
  - ✅ Terdapat plot grafik **Loss** dan **Accuracy** per epoch.
  - ✅ Dilakukan evaluasi akhir pada **Test Set**.

---

## 4. DATA UNDERSTANDING
### 4.1 Informasi Dataset
**Sumber Dataset:** UCI Machine Learning Repository (Adult Data Set): https://archive.ics.uci.edu/dataset/20/census+income

**Deskripsi Dataset:**
- Jumlah baris (rows): 32.561
- Jumlah kolom (columns/features): 15
- Tipe data: Tabular (Campuran Numerik & Kategorikal)
- Ukuran dataset: ~4 MB
- Format file: CSV (`adult.data`)

### 4.2 Deskripsi Fitur
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| age | Integer | Usia responden | 25, 38, 50 |
| workclass | Categorical | Kategori status kerja | Private, Local-gov |
| education | Categorical | Pendidikan terakhir | Bachelors, HS-grad |
| marital-status | Categorical | Status pernikahan | Married-civ-spouse, Divorced |
| occupation | Categorical | Jenis pekerjaan | Tech-support, Sales |
| relationship | Categorical | Hubungan dalam keluarga | Husband, Wife, Unmarried |
| race | Categorical | Ras | White, Black, Asian-Pac-Islander |
| sex | Categorical | Jenis Kelamin | Male, Female |
| capital-gain | Integer | Keuntungan kapital | 0, 2174 |
| capital-loss | Integer | Kerugian kapital | 0, 1500 |
| hours-per-week | Integer | Jam kerja per minggu | 40, 50, 60 |
| native-country | Categorical | Negara asal | United-States, Mexico |
| income | Categorical | Target (>50K atau <=50K) | <=50K, >50K |

### 4.3 Kondisi Data
- **Missing Values:** Ada, ditandai dengan karakter '?' pada kolom *workclass*, *occupation*, dan *native-country*.
- **Imbalanced Data:** Ya, kelas pendapatan `<=50K` (mayoritas) jauh lebih banyak sekitar 76% dibandingkan kelas `>50K` (minoritas) 24%.

### 4.4 Exploratory Data Analysis (EDA)

#### Visualisasi 1: Distribusi Income (Target)
**[![alt text](image.png)]**

**Insight:** Data tidak seimbang (*imbalanced*). Sebagian besar responden memiliki pendapatan di bawah $50K. Hal ini perlu diperhatikan karena model bisa bias ke kelas mayoritas jika akurasi dijadikan satu-satunya patokan.

#### Visualisasi 2: Hubungan Umur dan Income
**[![alt text](image-1.png)]**

**Insight:** Terdapat perbedaan median usia yang jelas. Kelompok pendapatan `>50K` (Kotak Oranye/Kanan) memiliki median usia yang lebih tua dibandingkan kelompok `<=50K`. Ini menunjukkan pengalaman kerja (usia) berkorelasi positif dengan pendapatan.

#### Visualisasi 3: Jam Kerja per Minggu
**[![alt text](image-2.png)]**

**Insight:** Rata-rata jam kerja orang dengan pendapatan tinggi `>50K` cenderung lebih tinggi (mendekati 45-50 jam/minggu) dibandingkan pendapatan rendah yang rata-rata di 40 jam/minggu.

---

## 5. DATA PREPARATION

### 5.1 Data Cleaning
**Aktivitas:**
- Handling missing values

Missing Values:

Dataset asli menggunakan tanda '?' untuk data kosong.

Strategi: Mengubah '?' menjadi NaN saat loading data, lalu menghapus baris (Drop Row).

Alasan: Jumlah data cukup banyak (32rb), menghapus sedikit baris yang kosong (sekitar 2rb) lebih aman daripada imputasi yang mungkin bias.

### 5.2 Feature Engineering
**Aktivitas:**
- Feature selection

Menghapus kolom 'fnlwgt' karena merupakan bobot statistik sensus yang tidak relevan untuk prediksi individual.

Menghapus kolom 'education-num' jika sudah ada kolom 'education' (redundan), atau sebaliknya.


### 5.3 Data Transformation

**Untuk Data Tabular:**
1. **Target Encoding:** Mengubah kolom `income` menjadi biner (0 untuk `<=50K`, 1 untuk `>50K`).
2. **Label Encoding:** Mengubah semua fitur kategorikal (*workclass, education, dll*) menjadi angka integer menggunakan `LabelEncoder`.
3. **Scaling:** Menggunakan `StandardScaler` pada data latih dan uji.
   - **Penting:** Langkah ini **WAJIB** dilakukan terutama untuk model Deep Learning agar gradien dapat turun dengan stabil dan fitur dengan nilai besar (*capital-gain*) tidak mendominasi fitur nilai kecil (*age*).

### 5.4 Data Splitting

**Strategi pembagian data:**

Training set: 80% (26.048 samples)

Test set: 20% (6.513 samples)

Random State: 42

```

**Alasan:**
Pembagian 80:20 adalah standar industri yang memberikan cukup banyak data bagi model untuk belajar, namun tetap menyisakan data yang cukup besar untuk pengujian yang valid.

### 5.6 Ringkasan Data Preparation

1. **Load Data**: Membaca CSV dan mendeteksi '?' sebagai NaN.
2. **Cleaning**: Drop rows dengan NaN.
3. **Encoding**: Ubah teks ke angka (LabelEncoder).
4. **Split**: Bagi 80-20.
5. **Scaling**: Standarisasi nilai fitur (StandardScaler).

---

## 6. MODELING

### 6.1 Model 1 — Baseline Model
#### 6.1.1 Deskripsi Model
**Nama Model:** Logistic Regression
**Teori Singkat:** Logistic Regression memodelkan probabilitas kejadian suatu kelas menggunakan fungsi sigmoid.
**Alasan Pemilihan:** Sebagai pembanding dasar (*benchmark*). Jika model Deep Learning tidak bisa mengalahkan akurasi Logistic Regression, berarti model kompleks tersebut gagal atau tidak efisien.

#### 6.1.2 Hyperparameter
**Parameter yang digunakan:**

```

C (regularization): 1.0 (Default)

solver: 'lbfgs' (Default)

max_iter: 100

```


#### 6.1.3 Implementasi (Ringkas)
```python
from sklearn.linear_model import LogisticRegression
model_lr = LogisticRegression()
model_lr.fit(X_train, y_train)
y_pred_lr = model_lr.predict(X_test)

```

#### 6.1.4 Hasil Awal

**[Akurasi awal pada data test mencapai sekitar 82.47%.]**

---

### 6.2 Model 2 — ML / Advanced Model
#### 6.2.1 Deskripsi Model

**Nama Model:** [Random Forest Classifier]
**Teori Singkat:**  
[Random Forest adalah kumpulan dari banyak Decision Trees. Setiap tree memberikan prediksi, dan hasil akhirnya ditentukan oleh voting terbanyak.]

**Alasan Pemilihan:**  
[Sangat robust terhadap data outliers dan data campuran (numerik & kategorikal).]

**Keunggulan:**
- [Akurasi tinggi, risiko overfitting lebih rendah dibanding Decision Tree tunggal.]

**Kelemahan:**
- [Model lebih berat dan sulit diinterpretasi secara visual dibanding satu pohon.]

#### 6.2.2 Hyperparameter

**Parameter yang digunakan:**
```
- n_estimators: 100 (Jumlah pohon)
- random_state: 42 (Untuk reproducibility)
- max_depth: None (Default, pohon tumbuh maksimal)
```

#### 6.2.3 Implementasi (Ringkas)
```python
from sklearn.ensemble import RandomForestClassifier
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_test)
```

#### 6.2.4 Hasil Model

**[Akurasi meningkat menjadi sekitar 86.09%.]**

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model

**Nama Model:** [Multilayer Perceptron (MLP)]

** (Centang) Jenis Deep Learning: **
- [x] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
[Data memiliki struktur tabular dengan 14 fitur input yang saling berinteraksi. MLP dengan Dense Layers cocok untuk mengekstraksi pola non-linear dari data terstruktur ini.]

#### 6.3.2 Arsitektur Model

**Deskripsi Layer:**

[Layer,Tipe,Output Shape,Aktivasi,Deskripsi
1,Dense (Input),"(None, 64)",ReLU,Layer input menerima 14 fitur
2,Dropout,"(None, 64)",-,Mencegah overfitting (20%)
3,Dense (Hidden),"(None, 32)",ReLU,Mengekstrak fitur lebih dalam
4,Dense (Output),"(None, 1)",Sigmoid,Output probabilitas biner (0-1)]
```

#### 6.3.3 Input & Preprocessing Khusus

**Input shape:** [(Jumlah Fitur: 14)]  
**Preprocessing khusus untuk DL:**
- [StandardScaler: Mengubah data menjadi rata-rata 0 dan standar deviasi 1 agar proses Gradient Descent berjalan optimal.]

#### 6.3.4 Hyperparameter

**Training Configuration:**
```
- Optimizer: Adam
- Learning rate: 0.001 (Default Adam)
- Loss function: binary_crossentropy
- Metrics: accuracy
- Batch size: 32
- Epochs: 20
- Validation split: 0.1 (10% dari train set)

```

#### 6.3.5 Implementasi (Ringkas)

**Framework:** TensorFlow/Keras /
```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1)

```

#### 6.3.6 Training Process

**Training Time:**  
[Sekitar 2-3 menit (Local CPU)]

**Computational Resource:**  
[CPU / GPU, platform: Local / Google Colab / Kaggle]

**Training History Visualization:**

[![alt text](image-3.png)]

**Analisis Training:**
Converge: Model konvergen dengan stabil dalam 20 epoch.

Overfitting: Grafik akurasi training dan validation saling berdekatan, menandakan tidak terjadi overfitting yang signifikan berkat penggunaan Layer Dropout.

#### 6.3.7 Model Summary
```
[Model: "sequential"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 dense (Dense)               (None, 64)                960       
                                                                 
 dropout (Dropout)           (None, 64)                0         
                                                                 
 dense_1 (Dense)             (None, 32)                2080      
                                                                 
 dense_2 (Dense)             (None, 1)                 33        
                                                                 
=================================================================
Total params: 3,073
Trainable params: 3,073
Non-trainable params: 0
_________________________________________________________________
]
```

---

## 7. EVALUATION

### 7.1 Metrik Evaluasi

**Metrik yang dipilih: ACCURACY**

Penjelasan: Akurasi menghitung proporsi prediksi yang benar dari total prediksi. Meskipun data agak tidak seimbang, akurasi tetap dipilih sebagai metrik utama karena dalam konteks prediksi pendapatan umum, kita ingin mengetahui seberapa sering model benar secara keseluruhan.

### 7.2 Hasil Evaluasi Model

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
- Accuracy: 82.47%

```

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**
```
- Accuracy: 86.09%

```

**Feature Importance (jika applicable):**  
[Berdasarkan karakteristik Random Forest, fitur Age, Capital-Gain, dan Education-Num biasanya menjadi fitur paling penting dalam memprediksi pendapatan.]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
- Accuracy: 85.10%
```

Analisis: Deep Learning memberikan hasil yang sangat kompetitif dan mendekati Random Forest. Hal ini menunjukkan arsitektur MLP mampu mempelajari representasi data dengan baik.

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

Model,Accuracy,Training Time,Kompleksitas
Baseline (Logistic Regression),82.47%,Sangat Cepat (<1s),Rendah
Advanced (Random Forest),86.09%,Cepat (~5s),Menengah
Deep Learning (MLP),85.10%,Lama (~2m),Tinggi

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   [Random Forest (86.09%).]

2. **Perbandingan dengan Baseline:**  
   [Kedua model lanjutan (RF dan DL) berhasil meningkatkan akurasi sekitar 3-4% dibandingkan baseline (Logistic Regression).]

3. **Trade-off:**  
   [Random Forest memberikan keseimbangan terbaik antara kecepatan training dan akurasi untuk dataset tabular ukuran ini (30.000 data). Deep Learning membutuhkan waktu lebih lama dan tuning lebih rumit untuk hasil yang setara.]

4. **Error Analysis:**  
   [Jenis kesalahan yang paling sering terjadi adalah model memprediksi seseorang berpendapatan <=50K (Rendah), padahal kenyataannya >50K (Tinggi). Hal ini disebabkan oleh ketidakseimbangan data (imbalanced dataset), di mana jumlah data kelas <=50K jauh lebih banyak (76%) dibanding kelas >50K. Model menjadi bias dan lebih "aman" menebak kelas mayoritas.]

5. **Overfitting/Underfitting:**  
   [Mengalami Underfitting. Akurasinya paling rendah (82%) karena model linear terlalu sederhana untuk menangkap kompleksitas hubungan antar variabel demografi (usia, pendidikan, pekerjaan).]

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
[Random Forest]

**Alasan:**  
[Memberikan akurasi tertinggi, stabil, dan cepat dalam pelatihan.]

**Pencapaian Goals:**  
[Target akurasi > 80% berhasil tercapai oleh ketiga model.]

### 8.2 Key Insights

**Insight dari Data:**
- [Semakin tua usia (sampai batas pensiun), semakin besar peluang berpendapatan tinggi.]
- [Jam kerja di atas 40 jam/minggu berkorelasi kuat dengan pendapatan tinggi.]

**Insight dari Modeling:**
- [Preprocessing (Scaling) sangat vital bagi Deep Learning.]
- [Model Ensemble (Random Forest) sangat tangguh untuk data tabular kependudukan.]

### 8.3 Kontribusi Proyek

**Manfaat praktis:**  
[Proyek ini membuktikan bahwa pemerintah dapat mengestimasi status ekonomi penduduk menggunakan data demografi publik tanpa perlu melakukan survei pendapatan manual yang mahal dan intrusif.]

**Pembelajaran yang didapat:**  
[Saya belajar bahwa algoritma canggih seperti Deep Learning sangat sensitif terhadap skala data. Tanpa melakukan Scaling (StandardScaler), model Neural Network gagal belajar dengan baik.]

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [x] Feature engineering lebih lanjut

**Model:**
- [x] Mencoba arsitektur DL yang lebih kompleks
- [x] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [x] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [https://github.com/wisnubaik/UAS_DataScience_2025.git]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll

```