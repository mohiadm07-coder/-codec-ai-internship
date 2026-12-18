import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Sample dataset fallback if spam.csv isn't in the folder yet
sample_data = {
    "label": ["ham", "spam", "ham", "spam", "ham", "spam", "ham", "spam"],
    "message": [
        "Hey are we meeting for project review today?",
        "WIN A FREE IPHONE NOW! Click http://spam-link.example to claim",
        "Please find the attached notes from today's class.",
        "Urgent: Your bank account is suspended. Verify details immediately!",
        "Can you send me the CSV file when you get a chance?",
        "Congratulations! You won a $1000 cash voucher. Reply YES now!",
        "Let's grab coffee after lab session.",
        "Limited time offer! Cheap loans approved in 5 minutes, apply now!"
    ]
}

try:
    df = pd.read_csv("spam.csv", encoding="latin-1")
    # Standardize column names if using a dataset like SMS Spam Collection (v1, v2)
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    df = df[["label", "message"]].dropna()
except FileNotFoundError:
    print("spam.csv not found yet — running with built-in sample data.")
    df = pd.DataFrame(sample_data)

df["target"] = df["label"].astype(str).str.lower().str.strip().map({"ham": 0, "spam": 1})
df = df.dropna(subset=["target", "message"])

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["target"], test_size=0.25, random_state=42
)

vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

predictions = model.predict(X_test_vec)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=["Ham", "Spam"]))

