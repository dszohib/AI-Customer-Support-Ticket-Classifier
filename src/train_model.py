import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

DATA_PATH = "data/processed/clean_support_tickets.csv"

MODEL_CATEGORY_PATH = "models/ticket_classifier.pkl"
MODEL_PRIORITY_PATH = "models/priority_classifier.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"


def train_models():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    X = df["ticket_text_clean"]
    y_category = df["category"]
    y_priority = df["priority"]

    X_train, X_test, y_cat_train, y_cat_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42, stratify=y_category
    )

    _, _, y_pri_train, y_pri_test = train_test_split(
        X, y_priority, test_size=0.2, random_state=42, stratify=y_priority
    )

    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Category Model
    category_model = LogisticRegression(max_iter=200)
    category_model.fit(X_train_tfidf, y_cat_train)
    y_cat_pred = category_model.predict(X_test_tfidf)

    # Priority Model
    priority_model = LogisticRegression(max_iter=200)
    priority_model.fit(X_train_tfidf, y_pri_train)
    y_pri_pred = priority_model.predict(X_test_tfidf)

    # Save Models
    joblib.dump(category_model, MODEL_CATEGORY_PATH)
    joblib.dump(priority_model, MODEL_PRIORITY_PATH)
    joblib.dump(tfidf, VECTORIZER_PATH)

    print(f"✅ Category Model Saved: {MODEL_CATEGORY_PATH}")
    print(f"✅ Priority Model Saved: {MODEL_PRIORITY_PATH}")
    print(f"✅ Vectorizer Saved: {VECTORIZER_PATH}")

    report_text = "===== CATEGORY CLASSIFICATION REPORT =====\n"
    report_text += classification_report(y_cat_test, y_cat_pred)

    report_text += "\n\n===== PRIORITY CLASSIFICATION REPORT =====\n"
    report_text += classification_report(y_pri_test, y_pri_pred)

    with open("reports/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print("✅ Reports saved in reports/classification_report.txt")
    print(report_text)


if __name__ == "__main__":
    train_models()
