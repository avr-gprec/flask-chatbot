from pathlib import Path
import re
import string

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "chatbot_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
DATASET_PATH = BASE_DIR / "dataset.csv"

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
response_df = pd.read_csv(DATASET_PATH)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text


def get_response_from_intent(predicted_intent):
    matches = response_df[response_df["intent"] == predicted_intent]
    if not matches.empty:
        return matches.iloc[0]["response"]
    return "Sorry, I could not understand that."


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.form.get('message', '')
    cleaned_message = clean_text(user_message)
    message_vector = vectorizer.transform([cleaned_message])
    predicted_intent = model.predict(message_vector)[0]
    bot_reply = get_response_from_intent(predicted_intent)

    context = {
        'user_message': user_message,
        'bot_reply': bot_reply,
        'predicted_intent': predicted_intent,
    }
    return render_template('index.html', **context)


if __name__ == '__main__':
    app.run(debug=True)
