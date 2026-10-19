# Clinical Trial Disease Category Classification

An end-to-end NLP and machine learning project that reads the **brief summary** of a clinical trial and predicts which of 8 disease categories it belongs to. It includes data cleaning, EDA, text preprocessing, model comparison and a Streamlit app.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression (final) | 94.76% | 93.95% |
| Linear SVM | 95.13% | 94.35% |
| Naive Bayes | 90.59% | 89.08% |

Logistic Regression is used in the app because it gives class probabilities. Every disease class has an F1 above 0.90. Most mistakes flow into *anxiety*, whose wording overlaps with other diseases.

## Disease Categories

Breast Cancer, Type 2 Diabetes, COVID-19, Anxiety, Chronic Obstructive Pulmonary Disease (COPD), Rheumatoid Arthritis, Glaucoma, Sickle Cell Anemia.

## Project Structure

```
clinical-trial-classification/
├── data/
│   ├── raw/            # original CSV (not in repo, too large)
│   ├── cleaned/        # output of Cleaning.ipynb (not in repo)
│   ├── processed/      # output of Preprocessing.ipynb (not in repo)
│   └── eda_*.csv       # small precomputed files for the EDA page
├── notebooks/
│   ├── initial_analysis.ipynb
│   ├── Cleaning.ipynb
│   ├── EDA.ipynb
│   ├── Preprocessing.ipynb
│   └── Model.ipynb
├── src/
│   ├── text_preprocessing.py   # text cleaning (lowercase, stop words, lemmatize)
│   └── predict.py              # loads model and predicts a category
├── models/                     # model.pkl, tfidf.pkl, label_encoder.pkl, reports
├── pages/
│   ├── 1_EDA_Dashboard.py
│   └── 2_Model_Report.py
├── main.py                     # Streamlit app (Predict page)
├── requirements.txt
└── README.md
```

## Pipeline

1. **Initial analysis:** understand columns, nulls, duplicates and the label.
2. **Cleaning:** drop unused columns, remove duplicate and conflicting summaries, fill nulls, drop very short summaries (60,337 to 59,902 rows).
3. **EDA:** category distribution, summary length, top words per category.
4. **Preprocessing:** lowercase, remove punctuation and numbers, remove stop words, lemmatize, encode labels.
5. **Modeling:** stratified 80/20 split, TF-IDF (10,000 features, unigrams and bigrams), compare 3 models, evaluate with Accuracy, Precision, Recall and F1.
6. **App:** Streamlit app for prediction, EDA and model report.

## Setup

```bash
git clone https://github.com/easyera/clinical-trial-classification.git
cd clinical-trial-classification
pip install -r requirements.txt
```

## Run the App

The trained model files are included, so the app runs without the dataset:

```bash
streamlit run main.py
```

## Rebuild From Scratch

1. Put the dataset at `data/raw/clinical_trials_raw_patient2trial_conditions.csv`.
2. Run the notebooks in order: `initial_analysis`, `Cleaning`, `EDA`, `Preprocessing`, `Model`.

## App Pages

| Page | What it shows |
|---|---|
| Predict (`main.py`) | Paste a trial summary, get the predicted disease and probability chart |
| EDA Dashboard | Category distribution, summary length, top words, study type, status, phase |
| Model Report | Model comparison, per-class metrics, confusion matrix |

## Tech Stack

Python, Pandas, NumPy, NLTK, Scikit-learn, Plotly, Matplotlib, Seaborn, Streamlit.

## Dataset

Clinical trial records from ClinicalTrials.gov (about 60,000 trials). Input: `brief_summary`. Label: `source_condition_query`.

**Download:** [Clinical Trial Disease Dataset](https://drive.google.com/file/d/1NJ1JzOR2SLQhFWsPY5L8AMDXFLrQmrK2/view?usp=sharing)