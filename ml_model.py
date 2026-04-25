import numpy as np
import pandas as pd
import pickle
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# Download NLTK data silently
try:
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words("english"))
except:
    STOP_WORDS = set()

RISK_LABELS = ["Low Risk", "Moderate Risk", "High Risk"]

SYMPTOM_KEYWORDS = {
    "chest pain": 3, "shortness of breath": 3, "heart palpitations": 3,
    "dizziness": 2, "fatigue": 2, "headache": 1, "nausea": 1,
    "sweating": 2, "numbness": 2, "blurred vision": 2,
    "fever": 1, "cough": 1, "sore throat": 0, "runny nose": 0,
    "back pain": 1, "joint pain": 1, "muscle ache": 1,
    "loss of appetite": 2, "weight loss": 2, "anxiety": 1,
}

def preprocess_text(text):
    """NLP preprocessing: tokenization, stopword removal, TF-IDF ready."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

def symptom_severity(text):
    """Extract severity score from symptom text."""
    text_lower = text.lower()
    score = 0
    for symptom, weight in SYMPTOM_KEYWORDS.items():
        if symptom in text_lower:
            score += weight
    return min(score, 10)

def generate_synthetic_data(n=1000):
    """Generate synthetic health data for training."""
    np.random.seed(42)
    data = []
    for _ in range(n):
        age = np.random.randint(18, 85)
        bmi = round(np.random.uniform(16, 40), 1)
        bp_sys = np.random.randint(90, 180)
        bp_dia = np.random.randint(60, 110)
        cholesterol = np.random.randint(150, 300)
        glucose = np.random.randint(70, 250)
        smoking = np.random.randint(0, 2)
        exercise = np.random.randint(0, 5)  # days/week
        family_history = np.random.randint(0, 2)
        symptom_score = np.random.randint(0, 10)

        # Risk scoring logic
        risk_score = 0
        if age > 60: risk_score += 2
        elif age > 45: risk_score += 1
        if bmi > 30: risk_score += 2
        elif bmi > 25: risk_score += 1
        if bp_sys > 140: risk_score += 2
        elif bp_sys > 120: risk_score += 1
        if cholesterol > 240: risk_score += 2
        elif cholesterol > 200: risk_score += 1
        if glucose > 126: risk_score += 2
        elif glucose > 100: risk_score += 1
        if smoking: risk_score += 2
        if exercise < 2: risk_score += 1
        if family_history: risk_score += 1
        risk_score += symptom_score // 3

        if risk_score <= 3:
            label = 0  # Low
        elif risk_score <= 6:
            label = 1  # Moderate
        else:
            label = 2  # High

        symptoms_pool = [
            ["feeling fine", "no issues", "healthy"],
            ["mild headache", "occasional fatigue", "slight dizziness"],
            ["chest pain", "shortness of breath", "heart palpitations", "severe fatigue"],
        ]
        symptom_text = np.random.choice(symptoms_pool[label])

        data.append({
            "age": age, "bmi": bmi, "bp_systolic": bp_sys,
            "bp_diastolic": bp_dia, "cholesterol": cholesterol,
            "glucose": glucose, "smoking": smoking, "exercise_days": exercise,
            "family_history": family_history, "symptom_score": symptom_score,
            "symptoms_text": symptom_text, "risk_label": label,
        })
    return pd.DataFrame(data)


class HealthPredictor:
    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=50, ngram_range=(1, 2))
        self.scaler = StandardScaler()
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=5),
        }
        self.best_model_name = None
        self.best_model = None
        self.accuracies = {}
        self.feature_cols = [
            "age", "bmi", "bp_systolic", "bp_diastolic",
            "cholesterol", "glucose", "smoking", "exercise_days",
            "family_history", "symptom_score",
        ]

    def train(self):
        df = generate_synthetic_data(1200)

        # NLP: preprocess + TF-IDF
        df["clean_text"] = df["symptoms_text"].apply(preprocess_text)
        tfidf_matrix = self.tfidf.fit_transform(df["clean_text"]).toarray()
        tfidf_df = pd.DataFrame(tfidf_matrix, columns=[f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])])

        X_num = df[self.feature_cols].values
        X_num = self.scaler.fit_transform(X_num)
        X = np.hstack([X_num, tfidf_matrix])
        y = df["risk_label"].values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        best_acc = 0
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))
            self.accuracies[name] = round(acc * 100, 2)
            if acc > best_acc:
                best_acc = acc
                self.best_model_name = name
                self.best_model = model

        print(f"Training complete. Best model: {self.best_model_name} ({best_acc*100:.1f}%)")

    def predict(self, input_data):
        symptoms_text = input_data.get("symptoms", "")
        clean = preprocess_text(symptoms_text)
        tfidf_vec = self.tfidf.transform([clean]).toarray()

        num_features = np.array([[
            float(input_data.get("age", 30)),
            float(input_data.get("bmi", 22)),
            float(input_data.get("bp_systolic", 120)),
            float(input_data.get("bp_diastolic", 80)),
            float(input_data.get("cholesterol", 180)),
            float(input_data.get("glucose", 90)),
            int(input_data.get("smoking", 0)),
            int(input_data.get("exercise_days", 3)),
            int(input_data.get("family_history", 0)),
            symptom_severity(symptoms_text),
        ]])
        num_scaled = self.scaler.transform(num_features)
        X = np.hstack([num_scaled, tfidf_vec])

        pred = self.best_model.predict(X)[0]
        proba = self.best_model.predict_proba(X)[0]

        # All model predictions
        all_preds = {}
        for name, model in self.models.items():
            p = model.predict(X)[0]
            all_preds[name] = RISK_LABELS[p]

        tips = self._get_tips(pred, input_data)

        return {
            "risk_level": RISK_LABELS[pred],
            "risk_index": int(pred),
            "confidence": round(float(proba[pred]) * 100, 1),
            "probabilities": {
                "Low Risk": round(float(proba[0]) * 100, 1),
                "Moderate Risk": round(float(proba[1]) * 100, 1),
                "High Risk": round(float(proba[2]) * 100, 1),
            },
            "model_used": self.best_model_name,
            "all_model_predictions": all_preds,
            "health_tips": tips,
            "symptom_severity": symptom_severity(symptoms_text),
        }

    def _get_tips(self, risk_index, data):
        tips = []
        if float(data.get("bmi", 22)) > 25:
            tips.append("Maintain a healthy weight through balanced diet and exercise.")
        if float(data.get("bp_systolic", 120)) > 130:
            tips.append("Monitor blood pressure regularly; reduce sodium intake.")
        if float(data.get("cholesterol", 180)) > 200:
            tips.append("Reduce saturated fats and increase fiber intake.")
        if int(data.get("smoking", 0)):
            tips.append("Quit smoking — it's the single biggest lifestyle change you can make.")
        if int(data.get("exercise_days", 3)) < 3:
            tips.append("Aim for at least 150 min of moderate exercise per week.")
        if risk_index == 2:
            tips.append("⚠️ Consult a healthcare professional as soon as possible.")
        if not tips:
            tips.append("Great job! Keep up your healthy lifestyle habits.")
        return tips

    def get_model_info(self):
        return {
            "accuracies": self.accuracies,
            "best_model": self.best_model_name,
            "features_used": self.feature_cols + ["TF-IDF text features"],
            "nlp_techniques": ["Tokenization", "Stopword Removal", "TF-IDF Vectorization", "N-gram (1,2)"],
            "algorithms": list(self.models.keys()),
        }

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    def load(self, path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.__dict__.update(obj.__dict__)
