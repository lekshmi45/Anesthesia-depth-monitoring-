# Anesthesia Depth Monitoring - Python Implementation
# Predicting BIS values from EEG signals using ML

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ── Feature extraction from EEG window ──────────────────────────
def extract_features(eeg_window):
    """Extract statistical and spectral features from EEG segment."""
    features = {
        'mean': np.mean(eeg_window),
        'std': np.std(eeg_window),
        'max': np.max(eeg_window),
        'min': np.min(eeg_window),
        'psd_mean': np.mean(np.abs(np.fft.fft(eeg_window))**2)
    }
    return features

# ── Preprocessing ────────────────────────────────────────────────
def preprocess_eeg(signal):
    """Remove DC offset and normalise EEG signal."""
    signal = signal - np.mean(signal)       # DC offset removal
    signal = (signal - signal.mean()) / signal.std()  # Z-score normalisation
    return signal

# ── Model training ───────────────────────────────────────────────
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Linear Regression baseline
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr.predict(X_test_scaled)))

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf.predict(X_test_scaled)))

    print(f"Linear Regression RMSE : {lr_rmse:.2f}")
    print(f"Random Forest RMSE     : {rf_rmse:.2f}")

    return rf, scaler

if __name__ == "__main__":
    
