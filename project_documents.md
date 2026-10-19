# Project Documentation: Clinical Trial Disease Category Classification

## 1. Overview

Clinical trial registries hold large amounts of unstructured text. This project builds an end-to-end NLP and machine learning pipeline that reads the **brief summary** of a clinical trial and classifies it into one of 8 disease categories. The pipeline covers data cleaning, exploratory analysis, text preprocessing, model comparison, evaluation and a Streamlit application for live prediction.

## 2. Objectives

- Clean and preprocess clinical trial text data with Python
- Perform exploratory data analysis on medical text
- Apply NLP techniques: tokenization, stop word removal, lemmatization, TF-IDF
- Train and compare machine learning classifiers
- Evaluate with Accuracy, Precision, Recall and F1-Score
- Deploy the best model in an interactive Streamlit app

## 3. Dataset

| Item | Detail |
|---|---|
| Source | ClinicalTrials.gov trial records |
| Raw size | 60,337 trials, 16 columns |
| Input feature | `brief_summary` (what the trial does and why) |
| Target label | `source_condition_query` (disease category) |
| Final size after cleaning | 59,902 trials |

**Categories:** Breast Cancer, Type 2 Diabetes, COVID-19, Anxiety, COPD, Rheumatoid Arthritis, Glaucoma, Sickle Cell Anemia.

**Column guide:** `title` is the trial name, `conditions` lists the patient conditions, `interventions` lists the treatment (drug, therapy, device), and `study_type`, `phase`, `overall_status`, `sex` and age columns describe trial details. Only `brief_summary` is used for modeling.

## 4. Workflow

### 4.1 Initial Analysis (`initial_analysis.ipynb`)
Reviewed columns, data types, missing values and duplicates. Confirmed that every trial has exactly one label, so the task is single-label, 8-class classification. Missing values are in descriptive columns only: `phase`, `interventions`, `maximum_age` and similar. `brief_summary` and the label have no missing values.

### 4.2 Cleaning (`Cleaning.ipynb`)
- Dropped columns not needed for the analysis: `title`, `official_title`, `eligibility_criteria`, `clinicaltrials_url`
- Removed around 30 rows whose summary appeared under more than one label (generic template text with no disease information)
- Kept one copy of each repeated summary with the same label
- Removed very short summaries (under 10 words)
- Filled `phase` with "Not Applicable" (observational and non-drug trials have no phase), `interventions` with "Not Specified" and `healthy_volunteers` with "Unknown"
- Standardized the label text
- Result: **59,902 clean trials**

### 4.3 Exploratory Data Analysis (`EDA.ipynb`)
- **Class distribution:** breast cancer is the largest class (about 27%) and sickle cell anemia the smallest (about 2%), roughly 14 to 1.
- **Conditions column:** values are inconsistently spelled ("Type 2 Diabetes", "Diabetes Mellitus, Type 2") and almost reveal the label, so only `brief_summary` is used as model input.
- **Summary length:** right-skewed, median 69 words, mean 102. Differences between categories are modest (glaucoma shortest, anxiety longest).
- **Word frequency:** the most common words overall are generic clinical terms (study, patients, treatment). Each category has distinctive vocabulary, for example *tumor, chemotherapy* (breast cancer), *glucose, insulin* (diabetes), *iop, ocular* (glaucoma), *scd, sickle* (sickle cell anemia).
- **Trial details:** 75.5% interventional, 24.3% observational; 55.7% completed; 61.4% not phase-based.

### 4.4 Preprocessing (`Preprocessing.ipynb`)
1. Lowercase and remove punctuation, numbers and special characters
2. Tokenize and remove English stop words
3. Lemmatize with WordNet (e.g. "patients" becomes "patient")
4. Encode labels with `LabelEncoder` (0 to 7)

Average summary length drops from 102 to 63 words. No summary became empty.

### 4.5 Modeling (`Model.ipynb`)
- Stratified 80/20 split: 47,921 training and 11,981 test trials
- TF-IDF vectorization (10,000 features, unigrams and bigrams), fitted on training data only
- Three classifiers compared; Logistic Regression and Linear SVM use balanced class weights to handle the class imbalance

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 94.76% | 93.95% |
| Linear SVM | 95.13% | 94.35% |
| Naive Bayes | 90.59% | 89.08% |

**Final model: Logistic Regression.** It performs within 0.4% of the best model and provides class probabilities for the app.

## 5. Evaluation

Per-class results for the final model (test set):

| Disease | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Anxiety | 0.893 | 0.959 | 0.925 | 1,849 |
| Breast Cancer | 0.983 | 0.958 | 0.970 | 3,244 |
| COPD | 0.921 | 0.914 | 0.917 | 1,226 |
| COVID-19 | 0.981 | 0.927 | 0.954 | 2,013 |
| Glaucoma | 0.957 | 0.979 | 0.968 | 428 |
| Rheumatoid Arthritis | 0.877 | 0.935 | 0.905 | 720 |
| Sickle Cell Anemia | 0.920 | 0.916 | 0.918 | 227 |
| Type 2 Diabetes | 0.956 | 0.961 | 0.959 | 2,274 |

Overall accuracy is **94.8%** and macro F1 is **93.9%**.

## 6. Insights

- Every disease class reaches an F1 above 0.90 using only the summary text.
- Breast cancer, glaucoma and type 2 diabetes are the cleanest classes because their vocabulary is distinctive.
- Sickle cell anemia performs well despite having the fewest trials, thanks to balanced class weights and unique terms.
- Anxiety wording (pain, health, intervention) overlaps with other diseases, so some trials from other categories are labelled as anxiety. This reflects real topical overlap, such as anxiety studied in cancer patients.
- Disease-specific terms and abbreviations (copd, scd, iop, sars) are the strongest signals for the model.

## 7. Streamlit Application

| Page | Purpose |
|---|---|
| Predict (`main.py`) | Paste a trial summary, get the predicted disease and a probability chart |
| EDA Dashboard | Category distribution, summary length, top words per disease, trial details |
| Model Report | Model comparison, per-class metrics, confusion matrix |

The app reuses the same text cleaning function as the training pipeline (`src/text_preprocessing.py`), so user input is processed exactly like the training data.

## 8. Tech Stack

Python, Pandas, NumPy, NLTK, Scikit-learn, Plotly, Matplotlib, Seaborn, Streamlit, Jupyter.

## 9. Future Scope

- Try transformer models such as BioBERT or ClinicalBERT
- Support multi-label prediction for trials covering more than one disease
- Tune hyperparameters and extend to more disease categories
- Deploy the app online