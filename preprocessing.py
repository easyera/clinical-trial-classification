import pandas as pd
import numpy as np
import nltk
import re
import pickle
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/clinical_trials_raw_patient2trial_conditions.csv")
print("Original shape:", df.shape)

# ── Basic Cleaning ─────────────────────────────────────────────────────────────
df.drop_duplicates(inplace=True)
df.dropna(subset=["brief_summary", "source_condition_query"], inplace=True)
df.reset_index(drop=True, inplace=True)
print("After cleaning:", df.shape)

# ── Text Preprocessing ─────────────────────────────────────────────────────────
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)         # remove punctuation/numbers
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

df["clean_summary"] = df["brief_summary"].apply(clean_text)

# ── Label ──────────────────────────────────────────────────────────────────────
# Use source_condition_query as the disease category label
df["label"] = df["source_condition_query"]

# ── Save ───────────────────────────────────────────────────────────────────────
df.to_csv("data/cleaned_trials.csv", index=False)
print("Saved → data/cleaned_trials.csv")
print(df["label"].value_counts())