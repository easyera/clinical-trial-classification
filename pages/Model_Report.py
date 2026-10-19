import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Model Report", page_icon="📈", layout="wide")
st.title("📈 Model Report")

comparison = pd.read_csv("models/model_comparison.csv")
report = json.load(open("models/classification_report.json"))
cm = pd.read_csv("models/confusion_matrix.csv", index_col=0)

# ── Key numbers ────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
c1.metric("Final model", "Logistic Regression")
c2.metric("Accuracy", f"{report['accuracy']:.1%}")
c3.metric("Macro F1", f"{report['macro avg']['f1-score']:.1%}")

# ── 1. Model comparison ────────────────────────────────────────────────────
st.subheader("1. Model comparison")
left, right = st.columns(2)
left.dataframe(comparison, hide_index=True, use_container_width=True)
fig = px.bar(comparison.melt(id_vars="Model", var_name="Metric", value_name="Score"),
             x="Model", y="Score", color="Metric", barmode="group", range_y=[0.8, 1])
right.plotly_chart(fig, use_container_width=True)
st.caption("Linear SVM scores slightly higher, but Logistic Regression is used because it gives class probabilities.")

# ── 2. Per-class metrics ───────────────────────────────────────────────────
st.subheader("2. Precision, Recall and F1 per disease")
per_class = pd.DataFrame(report).T.drop(["accuracy", "macro avg", "weighted avg"])
per_class = per_class[["precision", "recall", "f1-score", "support"]].round(3)
st.dataframe(per_class, use_container_width=True)

# ── 3. Confusion matrix ────────────────────────────────────────────────────
st.subheader("3. Confusion matrix")
fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                labels=dict(x="Predicted", y="Actual", color="Trials"))
fig.update_layout(height=600)
st.plotly_chart(fig, use_container_width=True)
st.caption("Most mistakes flow into 'anxiety', whose wording overlaps with other diseases. Sickle cell anemia and glaucoma are the cleanest classes.")