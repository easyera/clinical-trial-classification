import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EDA Dashboard", page_icon="📊", layout="wide")
st.title("📊 EDA Dashboard")


@st.cache_data
def load(name):
    return pd.read_csv(f"data/{name}")


cats = load("eda_category_counts.csv")
words = load("eda_word_counts.csv")
top_words = load("eda_top_words.csv")

# ── Key numbers ────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
c1.metric("Total trials", f"{cats['count'].sum():,}")
c2.metric("Disease categories", len(cats))
c3.metric("Median summary length", f"{int(words['word_count'].median())} words")

# ── 1. Category distribution ───────────────────────────────────────────────
st.subheader("1. Disease category distribution")
fig = px.bar(cats.sort_values("count"), x="count", y="category", orientation="h",
             color="count", color_continuous_scale="Blues")
st.plotly_chart(fig, use_container_width=True)
st.caption("Breast cancer is the largest class (~27%) and sickle cell anemia the smallest (~2%).")

# ── 2. Summary length ──────────────────────────────────────────────────────
st.subheader("2. Summary length")
left, right = st.columns(2)
with left:
    fig = px.histogram(words, x="word_count", nbins=50, title="Words per summary")
    st.plotly_chart(fig, use_container_width=True)
with right:
    avg = words.groupby("source_condition_query")["word_count"].mean().round(1).reset_index()
    fig = px.bar(avg.sort_values("word_count"), x="word_count", y="source_condition_query",
                 orientation="h", title="Average words per category")
    st.plotly_chart(fig, use_container_width=True)

# ── 3. Top words per category ──────────────────────────────────────────────
st.subheader("3. Top words per category")
choice = st.selectbox("Choose a category", sorted(top_words["category"].unique()))
sel = top_words[top_words["category"] == choice].sort_values("count")
fig = px.bar(sel, x="count", y="word", orientation="h", title=f"Top words: {choice}")
st.plotly_chart(fig, use_container_width=True)

# ── 4. Study type, status, phase ───────────────────────────────────────────
st.subheader("4. Study type, status and phase")
cols = st.columns(3)
for col, name in zip(cols, ["study_type", "overall_status", "phase"]):
    d = load(f"eda_{name}.csv")
    fig = px.bar(d.sort_values("count"), x="count", y=name, orientation="h",
                 title=name.replace("_", " ").title())
    col.plotly_chart(fig, use_container_width=True)