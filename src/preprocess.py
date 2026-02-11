import os
import pandas as pd
import re

RAW_PATH = "data/raw/support_tickets.csv"
PROCESSED_PATH = "data/processed/clean_support_tickets.csv"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_data():
    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    df["ticket_text"] = df["ticket_text"].fillna("").astype(str)
    df["ticket_text_clean"] = df["ticket_text"].apply(clean_text)

    df.to_csv(PROCESSED_PATH, index=False)
    print(f"✅ Cleaned dataset saved at: {PROCESSED_PATH}")
    print(df.head())


if __name__ == "__main__":
    preprocess_data()
