import streamlit as st
import plotly.express as px
from src.predict import predict_category

st.set_page_config(page_title="Clinical Trial Classifier", page_icon="🏥", layout="wide")

st.title("🏥 Clinical Trial Disease Classifier")
st.write("Paste a clinical trial **brief summary** and the model predicts its disease category.")

EXAMPLES = {
    "(write your own)": "",
    "Diabetes": "This study evaluates whether a new insulin therapy improves blood glucose control in adults.",
    "Glaucoma": "The trial compares two eye drops for lowering intraocular pressure in patients with open angle glaucoma.",
    "Breast cancer": "This study tests chemotherapy followed by surgery to reduce tumor recurrence in women.",
}

choice = st.selectbox("Try an example", list(EXAMPLES.keys()))
text = st.text_area("Clinical trial brief summary", value=EXAMPLES[choice], height=200)

if st.button("Predict", type="primary"):
    if len(text.split()) < 5:
        st.warning("Please enter a longer summary (at least 5 words).")
    else:
        disease, probs = predict_category(text)
        st.success(f"Predicted category: **{disease.title()}**  ({probs.iloc[0]['Probability']:.1%} confidence)")

        fig = px.bar(probs, x="Probability", y="Disease", orientation="h",
                     title="Prediction probability by disease",
                     color="Probability", color_continuous_scale="Blues")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)