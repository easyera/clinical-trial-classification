# Clinical Trial Disease Category Classification

An end-to-end NLP and Machine Learning pipeline to classify clinical trial summaries into disease categories using TF-IDF and Logistic Regression, with an interactive Streamlit web app.

---

## Project Structure# Clinical Trial Disease Category Classification

An end-to-end NLP and Machine Learning pipeline to classify clinical trial summaries into disease categories using TF-IDF and Logistic Regression, with an interactive Streamlit web app.

---

## Project Structure

clinical_trial_classification/

│

├── data/

│   └── clinical_trials_raw_patient2trial_conditions.csv

│

├── 1_preprocessing.py

├── 2_eda.py

├── 3_model.py

├── app.py

├── requirements.txt

├── .gitignore

└── README.md

---

## Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/clinical-trial-classification.git
cd clinical-trial-classification
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add the dataset**

Place the CSV file inside the `data/` folder: 

data/clinical_trials_raw_patient2trial_conditions.csv

---

## How to Run

Run the scripts in order:

```bash
# Step 1 — Preprocess the data
python 1_preprocessing.py

# Step 2 — Exploratory Data Analysis
python 2_eda.py

# Step 3 — Train the model
python 3_model.py

# Step 4 — Launch the Streamlit app
streamlit run app.py
```

---

## Disease Categories

The model classifies clinical trial summaries into 8 categories:

- Breast Cancer
- Type 2 Diabetes
- COVID-19
- Anxiety
- Chronic Obstructive Pulmonary Disease (COPD)
- Rheumatoid Arthritis
- Glaucoma
- Sickle Cell Anemia

---

## Tech Stack

- **Python** — Core language
- **Pandas / NumPy** — Data processing
- **NLTK** — Text preprocessing (tokenization, lemmatization, stopwords)
- **Scikit-learn** — TF-IDF vectorization, Logistic Regression, evaluation metrics
- **Matplotlib / Seaborn / Plotly** — Data visualization
- **WordCloud** — Word frequency visualization
- **Streamlit** — Interactive web application

---

## Model Performance

| Metric | Score |
|--------|-------|
| Algorithm | Logistic Regression |
| Features | TF-IDF (10,000 features, bigrams) |
| Train/Test Split | 80% / 20% |

Run `3_model.py` to see full classification report with Accuracy, Precision, Recall, and F1-Score.

---

## App Features

| Tab | Description |
|-----|-------------|
| 🔍 Predict | Paste any clinical summary to get predicted disease category with probability chart |
| 📊 EDA | Interactive charts — category distribution, word count histogram, word clouds |
| 📈 Model Report | Confusion matrix and model evaluation results |

---

## Dataset

- **Source:** Clinical trials patient-to-trial conditions dataset
- **Records:** ~60,000 clinical trial entries
- **Key Column Used:** `brief_summary` (input), `source_condition_query` (label)