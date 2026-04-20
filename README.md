# 🧠 Anesthesia Depth Monitoring Using EEG Signals

> Predicting Bispectral Index (BIS) values from raw EEG signals using machine learning — 
> enabling objective, real-time monitoring of patient sedation depth during surgery.

---

## 📌 Project Overview

During surgery, anesthesiologists monitor a patient's depth of unconsciousness using the 
*Bispectral Index (BIS)* — a value between 0 and 100 where lower values indicate deeper 
anesthesia. This project builds a machine learning pipeline that **predicts BIS values 
directly from EEG signals**, removing dependency on proprietary BIS monitors.

*Key Result:*
- ✅ Random Forest RMSE: *4.05* (strong predictive accuracy)
- 📉 Linear Regression RMSE: 9.25 (baseline comparison)
- 📊 Random Forest explains *25.95% of BIS variance* from basic statistical + spectral features

---

## 🔬 Methodology

### 1. Data
- Raw EEG signal: *775,008 samples* at 128 Hz sampling rate
- BIS labels: *1,241 time-stamped values*
- Source: Real clinical EEG recording (.mat format)

### 2. Signal Preprocessing
- Missing value interpolation (na.approx)
- DC offset removal (mean subtraction)
- *Notch filter* (49–51 Hz) — removes electrical noise
- *Bandpass filter* (0.5–40 Hz, 4th order Butterworth) — retains clinically relevant EEG bands
- Z-score normalisation

### 3. Segmentation
- EEG signal segmented into windows aligned with each BIS timestamp
- Window size = total samples / number of BIS values

### 4. Feature Extraction
Per segment, the following features were extracted:

| Feature | Description |
|---------|-------------|
| Mean | Average amplitude |
| SD | Signal variability |
| Max | Peak amplitude |
| Min | Trough amplitude |
| PSD | Mean Power Spectral Density (via periodogram) |

### 5. Correlation Analysis
- SD and PSD showed *strong positive correlation (0.933)* — key predictors of BIS
- Correlation heatmap confirmed feature relationships before modelling

### 6. Models
| Model | RMSE | Notes |
|-------|------|-------|
| Linear Regression | 9.25 | Baseline, struggles with nonlinear relationships |
| Random Forest (100 trees) | *4.05* | Significantly better, captures nonlinear patterns |

---

## 📈 Results

Random Forest substantially outperforms Linear Regression in predicting BIS values,
confirming that EEG-BIS relationships are *nonlinear* and benefit from ensemble methods.

The Actual vs Predicted plot shows Random Forest closely tracking true BIS trends
throughout the surgical timeline.

---

## 🛠️ Tech Stack

- *Language:* R
- *Libraries:* rhdf5, signal, zoo, randomForest
- *Techniques:* Butterworth filtering, spectral analysis, feature engineering, regression modelling

---

## 🚀 How to Run

r
# Install required packages
install.packages(c("rhdf5", "signal", "zoo", "randomForest"))

# Load your EEG .mat file
file <- "path/to/your/case.mat"

# Run the full pipeline
source("anesthesia_depth_monitoring.R")


---

## 🏥 Clinical Relevance

BIS monitoring helps prevent *intraoperative awareness* (patients waking during surgery)
and *over-sedation* risks. An ML-based approach could provide a cost-effective, 
data-driven alternative to proprietary BIS hardware in resource-limited settings.

---

## 👩‍💻 Author

*Lekshmi S.S* — ML Engineer | EEG Signal Processing | Biomedical AI  

🔗 [LinkedIn](https://www.linkedin.com/in/lekshmi-s-s-506701216)

---

## 📄 License

This project was developed as my study purpose of r programming 
