"""
Beginner-friendly Spam Email Classifier using TF-IDF and Multinomial Naive Bayes.

Run:
    python spam_classifier.py
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_FILE = Path(__file__).resolve().parent / "emails.csv"


def load_dataset(filepath: Path) -> pd.DataFrame:
    """Load and clean the labeled email dataset from a CSV file."""
    df = pd.read_csv(filepath)
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["spam", "ham"]) & (df["message"] != "")]
    return df


def train_model(df: pd.DataFrame) -> tuple[TfidfVectorizer, MultinomialNB, float, int, int]:
    """Split the dataset, vectorize text with TF-IDF, train Naive Bayes, and evaluate."""
    X = df["message"]
    y = df["label"]

    # Split before vectorizing so test data never leaks into the TF-IDF vocabulary.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    return vectorizer, model, accuracy, len(X_train), len(X_test)


def classify_message(
    message: str,
    vectorizer: TfidfVectorizer,
    model: MultinomialNB,
) -> tuple[str, float]:
    """Predict whether a single message is 'spam' or 'ham' and return confidence."""
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = max(probabilities) * 100
    return prediction, confidence


def run_cli(vectorizer: TfidfVectorizer, model: MultinomialNB) -> None:
    """Start an interactive loop to classify user-entered messages."""
    print("\nEnter an email or message to classify (type 'quit' to exit).")
    print("-" * 55)

    while True:
        try:
            message = input("\nMessage> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting classifier. Goodbye!")
            break

        if not message:
            print("Please enter a non-empty message.")
            continue

        if message.lower() in {"quit", "exit"}:
            print("Exiting classifier. Goodbye!")
            break

        label, confidence = classify_message(message, vectorizer, model)
        print(f"Prediction: {label.upper()} ({confidence:.1f}% confidence)")


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = load_dataset(DATA_FILE)
    spam_count = (df["label"] == "spam").sum()
    ham_count = (df["label"] == "ham").sum()

    vectorizer, model, accuracy, train_size, test_size = train_model(df)

    print("=== Spam Email Classifier (Naive Bayes) ===")
    print(f"Dataset: {len(df)} messages ({spam_count} spam, {ham_count} ham)")
    print(f"Split:   {train_size} train / {test_size} test")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    run_cli(vectorizer, model)


if __name__ == "__main__":
    main()
