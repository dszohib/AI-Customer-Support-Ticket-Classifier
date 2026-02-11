import joblib

MODEL_CATEGORY_PATH = "models/ticket_classifier.pkl"
MODEL_PRIORITY_PATH = "models/priority_classifier.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"


def load_models():
    category_model = joblib.load(MODEL_CATEGORY_PATH)
    priority_model = joblib.load(MODEL_PRIORITY_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return category_model, priority_model, vectorizer


def predict_ticket(ticket_text):
    category_model, priority_model, vectorizer = load_models()

    ticket_text = str(ticket_text).lower()

    X = vectorizer.transform([ticket_text])

    predicted_category = category_model.predict(X)[0]
    predicted_priority = priority_model.predict(X)[0]

    return predicted_category, predicted_priority


if __name__ == "__main__":
    sample = "My refund is not received and payment got deducted."
    cat, pri = predict_ticket(sample)
    print("Ticket:", sample)
    print("Predicted Category:", cat)
    print("Predicted Priority:", pri)
