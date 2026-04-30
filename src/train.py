import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
file_path = r"D:\projects\Email classification system\data\processed\emails_ml_ready.csv"
df = pd.read_csv(file_path)

print("\nDataset Loaded:", df.shape)

# ─────────────────────────────────────────────
# 2. CLEAN CHECK (SAFETY)
# ─────────────────────────────────────────────
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

# ─────────────────────────────────────────────
# 3. FEATURES & LABELS
# ─────────────────────────────────────────────
X = df["text"]
y = df["label"]

# ─────────────────────────────────────────────
# 4. TRAIN TEST SPLIT (BALANCED SAFE SPLIT)
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   # ✔ important for balanced dataset
)

print("Train:", len(X_train), "Test:", len(X_test))

# ─────────────────────────────────────────────
# 5. TF-IDF VECTORIZATION
# ─────────────────────────────────────────────
vectorizer = TfidfVectorizer(
    max_features=7000,   # 🔥 slightly improved
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Vectorization Done")

# ─────────────────────────────────────────────
# 6. MODEL TRAINING (IMPROVED)
# ─────────────────────────────────────────────
model = LogisticRegression(
    max_iter=2000,        # 🔥 better convergence
    class_weight="balanced"  # safety for future imbalance
)

model.fit(X_train_vec, y_train)

print("Model Training Done")

# ─────────────────────────────────────────────
# 7. PREDICTION + EVALUATION
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_vec)

print("\n=== ACCURACY ===")
print(accuracy_score(y_test, y_pred))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

# ─────────────────────────────────────────────
# 8. SAVE MODEL
# ─────────────────────────────────────────────
models_dir = r"D:\projects\Email classification system\models"
os.makedirs(models_dir, exist_ok=True)

joblib.dump(model, os.path.join(models_dir, "email_model.pkl"))
joblib.dump(vectorizer, os.path.join(models_dir, "vectorizer.pkl"))

print("\nSaved in models folder ✔")

# ─────────────────────────────────────────────
# 9. SAMPLE CHECK
# ─────────────────────────────────────────────
print("\n=== SAMPLE ===")
print(df.head(5))