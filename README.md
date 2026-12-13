# Fake Job Posting Detector

A machine learning project that classifies job postings as real or fraudulent.

## Tech
Python, Pandas, Scikit-learn, TF-IDF (NLP), Logistic Regression, GridSearchCV, Streamlit

## Dataset
Kaggle: "Real / Fake Job Posting Prediction" (about 18,000 postings, around 5% fake).
Download `fake_job_postings.csv` and place it in this folder.

## Approach
1. Merged title, company profile, description, requirements and benefits into one text field.
2. Added simple features: missing salary, company logo, screening questions, remote flag.
3. TF-IDF (unigrams and bigrams) for text features.
4. Logistic Regression with balanced class weights to handle the rare fake class.
5. Tuned with GridSearchCV, scored on F1 (accuracy is misleading on imbalanced data).

## Results
F1 (fake class): **[add your score]**, Precision: **[ ]**, Recall: **[ ]**

## Run it
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Future improvements
Try Random Forest or XGBoost, use sentence embeddings, and add explainability with SHAP.
