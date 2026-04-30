# 📧 Email Classification SystemA Machine Learning + FastAPI based project that automatically classifies emails into categories using NLP.---## 🚀 OverviewThis project classifies emails based on their content (Subject + Body) using a trained ML model.  It helps in automating email sorting and improving productivity.---## 📊 Categories- 📦 Order- ⚠️ Complaint---## 🏗️ Project Structure
Email classification system/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── email_model.pkl
│   └── vectorizer.pkl
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
└── README.md
---## ⚙️ Installation```bashpip install -r requirements.txt

▶️ Run Project
uvicorn app:app --reload
Then open:
http://127.0.0.1:8000

🧠 Train Model
python src/train.py

🔄 How It Works


User enters email (Subject + Body)


Text cleaning (remove links, numbers, symbols)


TF-IDF vectorization


Logistic Regression prediction


Result shown in UI popup (toast)



📊 Model Info


Algorithm: Logistic Regression


Features: TF-IDF (1-2 grams)


Classes: 2 (Order, Complaint)


Preprocessing: Regex cleaning



🛠 Tech Stack


Python 🐍


FastAPI ⚡


Scikit-learn 🤖


Pandas 📊


HTML / CSS / JS 🎨


Jinja2 🧩



🚀 Future Improvements


Add Spam / Invite / Feedback class


Upgrade to BERT / LLM model


Improve dataset balance


Deploy on cloud (Render / AWS)



👨‍💻 Author
Muhammad Rafique
AI / ML Developer 🚀

⭐ If you like this project
Give a star ⭐ on GitHub
---# 💡 Ab simple rule👉 Is file ko `README.md` naam se root folder me save karo  👉 GitHub automatically show karega---Agar next step chaho to main tumhara:✔ GitHub repo clean setup  ✔ deployment (Render)  ✔ ya model accuracy boostsab karwa deta hoon 👍