from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="SMS Spam Detection API")

# Find the model relative to this file, so it works no matter where the app is started from
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "spam_model.joblib"

# Load once when the app starts, not on every request
saved = joblib.load(MODEL_PATH)
spam_pipeline = saved["pipeline"]
spam_threshold = saved["threshold"]


class Message(BaseModel):
    # Reject empty messages and absurdly long ones
    text: str = Field(..., min_length=1, max_length=1000)


@app.get("/")
def health_check():
    """Quick check that the API is up and the model loaded."""
    return {"status": "ok", "threshold": round(spam_threshold, 3)}


@app.post("/predict")
def predict(message: Message):
    """Score one message and say whether it looks like spam."""
    spam_probability = float(spam_pipeline.predict_proba([message.text])[0][1])
    is_spam = spam_probability >= spam_threshold

    return {
        "label": "spam" if is_spam else "ham",
        "spam_probability": round(spam_probability, 4),
        "threshold": round(spam_threshold, 3),
    }