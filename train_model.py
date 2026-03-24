from pathlib import Path
import re
import string
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent

def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text

# Load training data
data = pd.read_csv(BASE_DIR / "dataset.csv")
data["text"] = data["text"].apply(clean_text)

X = data["text"]
y = data["intent"]

# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_vectorized, y)

# Save trained artifacts
joblib.dump(model, BASE_DIR / "chatbot_model.pkl")
joblib.dump(vectorizer, BASE_DIR / "vectorizer.pkl")

print("Model and vectorizer saved successfully.")
