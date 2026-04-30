import joblib
import re

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_PATH = r"D:\projects\Email classification system\models\email_model.pkl"
VECTORIZER_PATH = r"D:\projects\Email classification system\models\vectorizer.pkl"

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Model Loaded Successfully ✔")

# ─────────────────────────────────────────────
# CLEAN TEXT
# ─────────────────────────────────────────────
def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─────────────────────────────────────────────
# LABEL MAP (clean output only)
# ─────────────────────────────────────────────
label_map = {
    0: "ORDER",
    1: "COMPLAINT"
}

# ─────────────────────────────────────────────
# PREDICT FUNCTION
# ─────────────────────────────────────────────
def predict_email(subject, body):

    full_text = subject + " " + body
    full_text = clean_text(full_text)

    vec = vectorizer.transform([full_text])
    pred = model.predict(vec)[0]

    return label_map.get(pred, "UNKNOWN")

# ─────────────────────────────────────────────
# CONTINUOUS RUN MODE (NO ASK Y/N)
# ─────────────────────────────────────────────
if __name__ == "__main__":

    print("\n=== EMAIL CLASSIFIER RUNNING ===")

    while True:
        print("\n--- Enter Email ---")

        subject = input("Subject: ")
        body = input("Body: ")

        result = predict_email(subject, body)

        print("\n👉 Prediction:", result)