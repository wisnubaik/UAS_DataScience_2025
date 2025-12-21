import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# --- KONFIGURASI PATH (Relative Path) ---
# Asumsi script dijalankan dari folder utama proyek
DATA_PATH = 'data/adult.data'
MODEL_DIR = 'models/'

def load_and_clean_data():
    print(">>> 1. Loading Data...")
    columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 
               'marital-status', 'occupation', 'relationship', 'race', 'sex', 
               'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
    
    # Cek apakah file ada
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: File tidak ditemukan di {DATA_PATH}")
        return None, None, None, None

    df = pd.read_csv(DATA_PATH, names=columns, na_values=' ?', skipinitialspace=True)
    
    # Cleaning
    df.dropna(inplace=True)
    df['income'] = df['income'].apply(lambda x: 1 if x == '>50K' else 0)
    
    # Preprocessing
    X = df.drop('income', axis=1)
    y = df['income']
    
    # Encoding
    cat_cols = X.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    for col in cat_cols:
        X[col] = le.fit_transform(X[col])
        
    # Splitting & Scaling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"Data siap! Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def train_models(X_train, X_test, y_train, y_test):
    # Pastikan folder models ada
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # --- MODEL 1: Logistic Regression ---
    print("\n>>> 2. Training Logistic Regression...")
    lr = LogisticRegression()
    lr.fit(X_train, y_train)
    acc_lr = accuracy_score(y_test, lr.predict(X_test))
    print(f"Akurasi LR: {acc_lr:.2%}")
    joblib.dump(lr, os.path.join(MODEL_DIR, 'model_lr.pkl'))
    
    # --- MODEL 2: Random Forest ---
    print("\n>>> 3. Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    acc_rf = accuracy_score(y_test, rf.predict(X_test))
    print(f"Akurasi RF: {acc_rf:.2%}")
    joblib.dump(rf, os.path.join(MODEL_DIR, 'model_rf.pkl'))
    
    # --- MODEL 3: Deep Learning ---
    print("\n>>> 4. Training Deep Learning...")
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0) # verbose 0 biar ga penuh log
    
    loss, acc_dl = model.evaluate(X_test, y_test, verbose=0)
    print(f"Akurasi DL: {acc_dl:.2%}")
    model.save(os.path.join(MODEL_DIR, 'model_dl.h5'))

    print("\n>>> SEMUA MODEL BERHASIL DISIMPAN DI FOLDER 'models/' <<<")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_clean_data()
    if X_train is not None:
        train_models(X_train, X_test, y_train, y_test)