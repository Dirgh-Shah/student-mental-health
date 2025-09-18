# 🧠 Student Mental Health Predictor

This is an interactive Streamlit dashboard that predicts a student's mental health status using a trained XGBoost model. It also provides personalized recommendations and generates downloadable mental health reports in PDF format.

---

## 🚀 Features

- ✅ Predicts student mental health status (e.g., "Healthy", "Stressed", "At Risk")
- ✅ Accepts custom inputs like mood score, screen time, study stress, academic score, etc.
- ✅ Shows prediction results clearly
- ✅ Generates downloadable PDF reports for students
- ✅ Displays visual insights like:
  - Confusion Matrix
  - Feature Importance
  - Distribution Pie Chart
- ✅ Personalized recommendations based on user input

---


---

## 📦 Requirements

This app is powered by:
- `streamlit`
- `xgboost`
- `scikit-learn`
- `pandas`
- `matplotlib`
- `fpdf`
- `joblib`

All dependencies are listed in the `requirements.txt` file.

---

## ✅ How to Use

1. Go to the app hosted on Hugging Face Spaces.
2. Enter your details like mood score, sleep hours, etc.
3. Get your predicted mental health status.
4. Download your PDF report with recommendations.

---

## 📊 Model Info

- **Model Used:** XGBoost Classifier
- **Accuracy:** ~92.12%
- **Feature Selection:** Based on correlation & SHAP values

---

## 👨‍💻 Author

Developed by Dirgh Shah

---
