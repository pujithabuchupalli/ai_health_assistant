# 🧬 AI Health Risk Assistant
**End-to-End ML System with NLP | Python + Flask + Scikit-learn**

---

## 📌 Project Overview
This is a complete health risk prediction system that uses:
- **NLP Techniques**: Tokenization, Stopword Removal, TF-IDF Vectorization (Bigrams)
- **ML Algorithms**: Logistic Regression, Random Forest, K-Nearest Neighbors
- **Accuracy**: ~85–90% on synthetic health dataset (1200 samples)
- **Backend**: Python Flask REST API
- **Frontend**: Beautiful dark-themed dashboard (pure HTML/CSS/JS)

---

## 🚀 Quick Setup in VS Code

### Step 1: Open the folder in VS Code
```
File → Open Folder → select ai_health_assistant/
```

### Step 2: Create a virtual environment (recommended)
```bash
python -m venv venv

# Activate:
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the app
```bash
python app.py
```

### Step 5: Open in browser
```
http://localhost:5000
```

---

## 📁 Project Structure
```
ai_health_assistant/
│
├── app.py               # Flask web server + API routes
├── ml_model.py          # ML pipeline (NLP + classification)
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── templates/
│   └── index.html       # Frontend UI (dark dashboard)
│
└── models/
    └── health_model.pkl # Auto-saved trained model
```

---

## 🔬 Technical Details

### NLP Pipeline (in `ml_model.py`)
1. **Tokenization** — splits symptom text into tokens
2. **Stopword Removal** — removes common English stopwords via NLTK
3. **TF-IDF Vectorization** — converts text to numerical feature vectors (50 features, bigrams)
4. **Symptom Severity Scoring** — keyword-based weighting (e.g., "chest pain" = high severity)

### ML Models
| Algorithm | Role |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble tree-based classifier (usually best) |
| KNN | Distance-based classifier |

The best-performing model is auto-selected and used for predictions.

### Input Features
- Age, BMI, Blood Pressure (Systolic/Diastolic)
- Cholesterol, Blood Glucose
- Smoking status, Exercise frequency
- Family history of heart disease
- **Free-text symptoms** (processed via NLP)

### Output
- Risk Level: **Low / Moderate / High**
- Confidence score
- Probability breakdown across all classes
- All 3 model predictions for comparison
- Personalized health recommendations

---

## 🛠️ API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Main UI |
| `/predict` | POST | JSON → risk prediction |
| `/model_info` | GET | Model accuracy & metadata |

### Example `/predict` request:
```json
{
  "age": 55,
  "bmi": 28.5,
  "bp_systolic": 145,
  "bp_diastolic": 92,
  "cholesterol": 240,
  "glucose": 115,
  "smoking": 1,
  "exercise_days": 1,
  "family_history": 1,
  "symptoms": "chest pain and shortness of breath"
}
```

---

## ⚠️ Disclaimer
This is an academic/educational project. Do NOT use for actual medical decisions. Always consult a qualified healthcare professional.
