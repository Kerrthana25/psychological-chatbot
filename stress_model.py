import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "stress_classifier.pkl")
VECT_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

def ensure_model_dir():
    os.makedirs(MODEL_DIR, exist_ok=True)

def train_from_csv(csv_path, text_col="text", label_col="stress_level", test_size=0.2, random_state=42):
    """
    Train a stress classifier. CSV must contain 'text' and 'stress_level' columns.
    stress_level values expected: low, medium, high, extreme
    """
    df = pd.read_csv(csv_path)
    df = df[[text_col, label_col]].dropna()
    X = df[text_col].astype(str).tolist()
    y = df[label_col].astype(str).str.lower().tolist()

    vect = TfidfVectorizer(stop_words="english", max_features=10000)
    X_vect = vect.fit_transform(X)

    scaler = StandardScaler(with_mean=False)
    X_scaled = scaler.fit_transform(X_vect)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=random_state)

    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    ensure_model_dir()
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(vect, VECT_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return {"accuracy": acc, "report": report, "model_path": MODEL_PATH}

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    clf = joblib.load(MODEL_PATH)
    vect = joblib.load(VECT_PATH)
    scaler = joblib.load(SCALER_PATH)
    return {"clf": clf, "vect": vect, "scaler": scaler}

def predict_stress(texts):
    m = load_model()
    if not m:
        return None

    single = False
    if isinstance(texts, str):
        texts = [texts]
        single = True

    vect = m["vect"].transform(texts)
    scaled = m["scaler"].transform(vect)
    preds = m["clf"].predict(scaled)
    return preds[0] if single else preds