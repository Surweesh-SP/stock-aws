import joblib
import numpy as np

from config import MODEL_PATH

model = joblib.load(MODEL_PATH)


def predict_stock(features):

    prediction = model.predict([features])[0]

    probability = model.predict_proba([features])[0]

    confidence = float(np.max(probability) * 100)

    signal = "BUY" if prediction == 1 else "SELL"

    return {
        "prediction": signal,
        "confidence": round(confidence, 2)
    }