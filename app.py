from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import joblib
import re
import os

app = FastAPI()

# ─────────────────────────────
# TEMPLATE PATH (SAFE)
# ─────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# ─────────────────────────────
# MODEL LOAD
# ─────────────────────────────
MODEL_PATH = r"D:\projects\Email classification system\models\email_model.pkl"
VECTORIZER_PATH = r"D:\projects\Email classification system\models\vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Model Loaded Successfully ✔")

# ─────────────────────────────
# CLEAN TEXT
# ─────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─────────────────────────────
# LABEL MAP (2 CLASS ONLY)
# ─────────────────────────────
label_map = {
    0: "📦 ORDER",
    1: "⚠️ COMPLAINT"
}

# ─────────────────────────────
# HOME PAGE
# ─────────────────────────────
@app.get("/", response_class=HTMLResponse)
def home():
    return open("templates/index.html", encoding="utf-8").read()

# ─────────────────────────────
# PREDICT (JSON RESPONSE - FIXED)
# ─────────────────────────────
@app.post("/predict")
def predict(subject: str = Form(""), body: str = Form("")):

    text = clean_text(subject + " " + body)

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]

    result = label_map.get(pred, "UNKNOWN")

    return JSONResponse({"result": result})