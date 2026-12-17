"""Train a Fake Job Posting detector.
Dataset: Kaggle "Real / Fake Job Posting Prediction" -> fake_job_postings.csv
Place the CSV in the same folder as this file, then run:  python train.py"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,f1_score
from sklearn.model_selection import GridSearchCV,train_test_split
from sklearn.pipeline import Pipeline

DATA_FILE ="fake_job_postings.csv"
TEXT_COLS =["title","company_profile","description","requirements","benefits"]
FLAG_COLS = ["telecommuting","has_company_logo","has_questions"]

#1.load & clean -----
#df = pd.read_csv(DATA_FILE)
df = pd.read_csv(DATA_FILE, encoding="cp1252",on_bad_lines="warn")
print("Rows:",len(df))
print("Fake share: {:.1%}".format(df["fraudulent"].mean()))

df[TEXT_COLS]= df[TEXT_COLS].fillna("")
df["text"]=df[TEXT_COLS].agg(" ".join,axis=1).str.lower()
df["no_salary"]=df["salary_range"].isna().astype(int)
FEATURES= ["text","no_salary"] + FLAG_COLS

X = df[FEATURES]
y = df["fraudulent"]

#2.Split (stratify keeps the fake/real ratio the same in both sets)-----
X_train, X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size =0.2,
    random_state = 42,
    stratify=y
)
#3.Pipeline: TF-IDF on text + simple flag columns -> Logistic Regression-----
preprocess = ColumnTransformer(
    [
        ("tfidf",TfidfVectorizer(stop_words="english",max_features=20000,ngram_range=(1,2)),"text"),
        ("flags","passthrough",["no_salary"]+FLAG_COLS),
    ]
)

pipe = Pipeline(
    [
        ("prep",preprocess),
        #class_weight = "balanced" handles the rarity of fake postings
        ("clf",LogisticRegression(class_weight="balanced",max_iter=1000)),
    ]
)
#4.Tune with cross-validation, optimising F1 (not accuracy)-----
grid= GridSearchCV(
    pipe,
    param_grid={"clf__C":[0.1,1,5,10]},
    scoring="f1",
    cv=3,
    n_jobs=1,
)
grid.fit(X_train,y_train)
print("Best params:",grid.best_params_)
#5.Evaluate on unseen data-----
pred = grid.predict(X_test)
print(classification_report(y_test,pred,target_names=["real","fake"]))
print("F1 score(fake class):{:.3f}".format(f1_score(y_test,pred)))

#6.Save the model for the web app------
joblib.dump(grid.best_estimator_,"model.joblib")
print("saved model.joblib")















    
