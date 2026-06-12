import streamlit as st
import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import plotly.express as px
from PIL import Image
import os

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ── Load assets ─────────────────────────────────────────────────────────────
model = pickle.load(open("data/model.pkl", "rb"))
tfidf = pickle.load(open("data/tfidf.pkl", "rb"))
df    = pd.read_csv("data/cleaned_trials.csv")

stop_words  = set(stopwords.words("english"))
lemmatizer  = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

# ── UI ───────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Clinical Trial Classifier", layout="wide")
st.title("🏥 Clinical Trial Disease Category Classifier")

tabs = st.tabs(["🔍 Predict", "📊 EDA", "📈 Model Report"])

# ── Tab 1: Predict ────────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Predict Disease Category from Clinical Summary")
    user_input = st.text_area("Paste a clinical trial brief summary:", height=200)
    if st.button("Predict"):
        if user_input.strip():
            cleaned = clean_text(user_input)
            vec     = tfidf.transform([cleaned])
            pred    = model.predict(vec)[0]
            proba   = model.predict_proba(vec)[0]
            prob_df = pd.DataFrame({
                "Category": model.classes_,
                "Probability": proba
            }).sort_values("Probability", ascending=False)

            st.success(f"**Predicted Category:** {pred}")
            fig = px.bar(prob_df, x="Probability", y="Category",
                         orientation="h", title="Prediction Probabilities",
                         color="Probability", color_continuous_scale="Blues")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please enter some text.")

# ── Tab 2: EDA ────────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Exploratory Data Analysis")

    # Category distribution
    cat_counts = df["label"].value_counts().reset_index()
    cat_counts.columns = ["Category", "Count"]
    fig1 = px.bar(cat_counts, x="Count", y="Category", orientation="h",
                  title="Disease Category Distribution", color="Count",
                  color_continuous_scale="Teal")
    st.plotly_chart(fig1, use_container_width=True)

    # Summary length
    df["summary_length"] = df["clean_summary"].apply(
        lambda x: len(str(x).split()))
    fig2 = px.histogram(df, x="summary_length", nbins=60,
                        title="Summary Word Count Distribution",
                        color_discrete_sequence=["steelblue"])
    st.plotly_chart(fig2, use_container_width=True)

    # Wordcloud images
    if os.path.exists("data/eda_wordclouds.png"):
        st.image("data/eda_wordclouds.png", caption="Word Clouds per Disease Category",
                 use_container_width=True)

# ── Tab 3: Model Report ───────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Model Performance")
    if os.path.exists("data/confusion_matrix.png"):
        st.image("data/confusion_matrix.png", caption="Confusion Matrix",
                 use_container_width=True)
    st.info("Run `3_model.py` to regenerate evaluation metrics and update charts.")