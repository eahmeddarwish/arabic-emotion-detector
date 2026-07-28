"""
Arabic Multimodal Emotion Detection — Evaluation & Model Comparison
=====================================================================
Evaluates a trained AraBERT emotion model on the held-out test set,
produces a classification report + confusion matrix, and (optionally)
compares the normal vs. class-weighted models plus classic ML baselines
(Logistic Regression / Linear SVC / Naive Bayes / Random Forest on
TF-IDF features) to show why a fine-tuned transformer was chosen.

Usage:
    python 3_evaluate_model.py --model ./arabert_emotion_final --tag normal
    python 3_evaluate_model.py --model ./arabert_emotion_weighted_final --tag weighted
    python 3_evaluate_model.py --compare-baselines
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LEN = 128


def evaluate_arabert(model_path: str, tag: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    test_df = pd.read_csv("test.csv")
    emotions = sorted(test_df["Final_Ground_Truth"].unique())
    label2id = {e: i for i, e in enumerate(emotions)}
    test_df["label"] = test_df["Final_Ground_Truth"].map(label2id)

    def tokenize(batch):
        return tokenizer(batch["Text"], padding="max_length", truncation=True, max_length=MAX_LEN)

    test_ds = Dataset.from_pandas(test_df[["Text", "label"]]).map(tokenize, batched=True)
    test_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    all_preds, all_labels = [], []
    with torch.no_grad():
        for i in range(0, len(test_ds), 16):
            batch = test_ds[i:i + 16]
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            all_preds.extend(torch.argmax(outputs.logits, dim=1).numpy())
            all_labels.extend(batch["label"].numpy())

    print("=" * 55)
    print(f"TEST SET EVALUATION — {tag.upper()} MODEL")
    print("=" * 55)
    print(classification_report(all_labels, all_preds, target_names=emotions, zero_division=0))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=emotions, yticklabels=emotions, cmap="Blues")
    plt.title(f"Confusion Matrix — {tag.title()} AraBERT")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    out_path = f"confusion_matrix_{tag}.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")

    test_df["Predicted_Emotion"] = [emotions[p] for p in all_preds]
    test_df["Correct"] = test_df["Final_Ground_Truth"] == test_df["Predicted_Emotion"]
    test_df[["Text", "Final_Ground_Truth", "Predicted_Emotion", "Correct"]].to_excel(
        f"Test_Predictions_{tag}.xlsx", index=False)


def compare_against_baselines():
    """Compare the fine-tuned AraBERT model against classic TF-IDF + ML baselines."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    X_train, y_train = train_df["Text"].astype(str).tolist(), train_df["Final_Ground_Truth"].tolist()
    X_test, y_test = test_df["Text"].astype(str).tolist(), test_df["Final_Ground_Truth"].tolist()

    def metrics(y_true, y_pred):
        return {
            "F1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 2),
            "Recall": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 2),
            "Precision": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 2),
            "Accuracy": round(accuracy_score(y_true, y_pred), 2),
        }

    rows = []
    baselines = {
        "SVC": Pipeline([("tf", TfidfVectorizer(max_features=10000)), ("clf", LinearSVC(max_iter=2000))]),
        "Logistic Reg.": Pipeline([("tf", TfidfVectorizer(max_features=10000)), ("clf", LogisticRegression(max_iter=1000))]),
        "Random Forest": Pipeline([("tf", TfidfVectorizer(max_features=10000)), ("clf", RandomForestClassifier(n_estimators=100))]),
        "Naive Bayes": Pipeline([("tf", TfidfVectorizer(max_features=10000)), ("clf", MultinomialNB())]),
    }
    for name, pipe in baselines.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        rows.append({"Model": name, "Phase": "Train", **metrics(y_train, pipe.predict(X_train))})
        rows.append({"Model": name, "Phase": "Test", **metrics(y_test, pipe.predict(X_test))})

    comp_df = pd.DataFrame(rows)
    print("\n" + comp_df.to_string(index=False))
    comp_df.to_excel("Baseline_Comparison_Table.xlsx", index=False)
    print("\nNote: run evaluate_arabert() separately and add its test-set F1/Accuracy to this")
    print("table by hand for the full AraBERT-vs-classic-ML comparison (see README results).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Path to a trained AraBERT model directory")
    parser.add_argument("--tag", default="normal", help="Label for output files, e.g. 'normal' or 'weighted'")
    parser.add_argument("--compare-baselines", action="store_true",
                         help="Train and score classic TF-IDF + ML baselines for comparison")
    args = parser.parse_args()

    if args.compare_baselines:
        compare_against_baselines()
    elif args.model:
        evaluate_arabert(args.model, args.tag)
    else:
        parser.print_help()
