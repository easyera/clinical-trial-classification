import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, accuracy_score,
                             confusion_matrix)

df = pd.read_csv("data/cleaned_trials.csv")
df.dropna(subset=["clean_summary", "label"], inplace=True)

X = df["clean_summary"]
y = df["label"]

# ── Split ───────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     random_state=42,
                                                     stratify=y)

# ── TF-IDF ─────────────────────────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ── Model ──────────────────────────────────────────────────────────────────
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_tfidf, y_train)

# ── Evaluate ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── Confusion Matrix ────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=model.classes_,
            yticklabels=model.classes_, cmap="Blues")
plt.title(f"Confusion Matrix (Accuracy: {acc:.2%})")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("data/confusion_matrix.png")
plt.show()
print("Saved confusion_matrix.png")

# ── Save Model & Vectorizer ─────────────────────────────────────────────────
pickle.dump(model, open("data/model.pkl", "wb"))
pickle.dump(tfidf, open("data/tfidf.pkl", "wb"))
print("Saved model.pkl and tfidf.pkl")