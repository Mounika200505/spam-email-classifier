# Spam Email Classifier

A beginner-friendly **Spam Email Classifier** built in Python using **TF-IDF vectorization** and **Multinomial Naive Bayes** from `scikit-learn`.

## Overview

This project loads a labeled sample dataset (`emails.csv`), splits it into training and testing sets, converts text messages into numerical TF-IDF features, trains a Naive Bayes classifier, prints the model accuracy on unseen test messages, and launches an interactive command-line interface (CLI) where you can test your own messages.

## Tech Stack

- **Python 3**
- **pandas** — loading and cleaning the CSV dataset
- **scikit-learn** — `TfidfVectorizer`, `train_test_split`, `MultinomialNB`, and `accuracy_score`

## Project Structure

```text
spam-email-classifier/
├── emails.csv           # Sample dataset (60 labeled spam/ham messages)
├── spam_classifier.py   # Training, evaluation, and interactive CLI
├── requirements.txt     # Python dependencies
├── .gitignore           # Ignores __pycache__, .venv, and .env
└── README.md            # Project documentation
```

## Setup

1. **Create and activate a virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## How to Run

```bash
python spam_classifier.py
```

Type any email text or short message at the `Message>` prompt to see whether it is predicted as `SPAM` or `HAM`. Type `quit` or `exit` (or press `Ctrl+C`) to stop the program.

## Sample Output

```text
=== Spam Email Classifier (Naive Bayes) ===
Dataset: 60 messages (30 spam, 30 ham)
Split:   45 train / 15 test
Model Accuracy: 80.00%

Enter an email or message to classify (type 'quit' to exit).
-------------------------------------------------------

Message> Congratulations! Claim your free cash prize right now!
Prediction: SPAM (77.4% confidence)

Message> Are we still meeting at 3 PM for the project review?
Prediction: HAM (73.1% confidence)

Message> quit
Exiting classifier. Goodbye!
```
