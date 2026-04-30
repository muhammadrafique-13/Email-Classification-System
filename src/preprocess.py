import pandas as pd
import re
import os

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
INPUT_PATH = r"D:\projects\Email classification system\data\processed\emails_ml_ready.csv"

OUTPUT_DIR = r"D:\projects\Email classification system\data\processed"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "emails_3class_ready.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv(INPUT_PATH)
print("Loaded:", df.shape)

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

df["text"] = df["text"].apply(clean_text)
df = df[df["text"].str.len() > 0]

# ─────────────────────────────────────────────
# CLASSIFICATION RULES
# ─────────────────────────────────────────────
def classify_email(text):

    order_keywords = [
        "order", "purchase", "buy", "shipment", "delivery",
        "track", "invoice", "dispatch", "shipping"
    ]

    complaint_keywords = [
        "issue", "problem", "error", "wrong", "damaged",
        "complain", "not working", "failed", "bad", "refund"
    ]

    text = text.lower()

    if any(word in text for word in complaint_keywords):
        return 1   # Complaint
    elif any(word in text for word in order_keywords):
        return 0   # Order
    else:
        return None

df["label"] = df["text"].apply(classify_email)

# ─────────────────────────────────────────────
# REMOVE UNLABELED
# ─────────────────────────────────────────────
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

print("\nBefore Balancing:")
print(df["label"].value_counts())

# ─────────────────────────────────────────────
# BALANCING DATASET ⭐
# ─────────────────────────────────────────────
df_order = df[df["label"] == 0]
df_complaint = df[df["label"] == 1]

min_size = min(len(df_order), len(df_complaint))

df_order = df_order.sample(min_size, random_state=42)
df_complaint = df_complaint.sample(min_size, random_state=42)

df = pd.concat([df_order, df_complaint]).sample(frac=1, random_state=42)

print("\nAfter Balancing:")
print(df["label"].value_counts())

# ─────────────────────────────────────────────
# FINAL DATA
# ─────────────────────────────────────────────
df = df[["text", "label"]].reset_index(drop=True)

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
df.to_csv(OUTPUT_PATH, index=False)

print("\n=== DONE ===")
print("Final Rows:", len(df))
print("Saved:", OUTPUT_PATH)

# ─────────────────────────────────────────────
# SAMPLE
# ─────────────────────────────────────────────
print("\n=== HEAD ===")
print(df.head(10))

print("\n=== TAIL ===")
print(df.tail(10))