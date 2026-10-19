import pickle
import pandas as pd
from src.text_preprocessing import clean_text

model = pickle.load(open("models/model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))
label_encoder = pickle.load(open("models/label_encoder.pkl", "rb"))


def predict_category(text):
    """Return the predicted disease and a DataFrame of probabilities per disease."""
    vec = tfidf.transform([clean_text(text)])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]

    disease = label_encoder.inverse_transform([pred])[0]
    probs = pd.DataFrame({
        "Disease": label_encoder.inverse_transform(model.classes_),
        "Probability": proba,
    }).sort_values("Probability", ascending=False)
    return disease, probs