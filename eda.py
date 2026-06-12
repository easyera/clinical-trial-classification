import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

df = pd.read_csv("data/cleaned_trials.csv")

# ── 1. Category Distribution ────────────────────────────────────────────────
plt.figure(figsize=(10, 5))
sns.countplot(data=df, y="label", order=df["label"].value_counts().index, palette="Set2")
plt.title("Disease Category Distribution")
plt.xlabel("Count")
plt.tight_layout()
plt.savefig("data/eda_category_distribution.png")
plt.show()
print("Saved eda_category_distribution.png")

# ── 2. Summary Length Distribution ──────────────────────────────────────────
df["summary_length"] = df["clean_summary"].apply(lambda x: len(str(x).split()))
plt.figure(figsize=(10, 4))
sns.histplot(df["summary_length"], bins=50, kde=True, color="steelblue")
plt.title("Distribution of Summary Word Count")
plt.xlabel("Word Count")
plt.tight_layout()
plt.savefig("data/eda_summary_length.png")
plt.show()
print("Saved eda_summary_length.png")

# ── 3. WordCloud per category ────────────────────────────────────────────────
categories = df["label"].unique()
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i, cat in enumerate(categories):
    text = " ".join(df[df["label"] == cat]["clean_summary"].dropna())
    wc = WordCloud(width=400, height=300, background_color="white", max_words=80).generate(text)
    axes[i].imshow(wc, interpolation="bilinear")
    axes[i].set_title(cat, fontsize=10)
    axes[i].axis("off")

plt.tight_layout()
plt.savefig("data/eda_wordclouds.png")
plt.show()
print("Saved eda_wordclouds.png")

print("\nBasic Stats:")
print(df.groupby("label")["summary_length"].mean().round(1))