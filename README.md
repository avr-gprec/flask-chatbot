# Flask Logistic Regression Chatbot

This project is the Flask version of the original Django chatbot.

## Tech stack
- Flask
- HTML
- CSS
- TF-IDF
- Logistic Regression

## Project flow
1. Train the intent classification model with `train_model.py`
2. Start the Flask server
3. Type a message in the chat UI
4. The model predicts the intent
5. The chatbot returns a mapped response

## Files
- `app.py` -> handles routes and chatbot reply
- `train_model.py` -> trains the chatbot model
- `dataset.csv` -> training dataset with text, intent, and response
- `templates/index.html` -> chat interface
- `static/style.css` -> styling

## Run steps

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (optional if `.pkl` files already exist)
```bash
python train_model.py
```

### 3. Start Flask server
```bash
python app.py
```

### 4. Open browser
`http://127.0.0.1:5000`
