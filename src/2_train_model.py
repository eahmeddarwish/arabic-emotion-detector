"""
Arabic Multimodal Emotion Detection — Model Training
=====================================================
Fine-tunes AraBERT (aubmindlab/bert-base-arabertv2) as an 8-class Arabic
text emotion classifier on the aggregated dataset produced by
`1_data_aggregation.py`.

Two training modes:
  --mode normal    5 epochs, standard cross-entropy loss.
  --mode weighted  10 epochs, class-weighted cross-entropy loss (via a
                   custom WeightedTrainer) to counter the class imbalance
                   between common emotions (joy, sadness) and rare ones
                   (disgust, neutral).

Usage:
    python 2_train_model.py --mode normal
    python 2_train_model.py --mode weighted
"""

import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "aubmindlab/bert-base-arabertv2"
MAX_LEN = 128


class WeightedTrainer(Trainer):
    """Trainer subclass that applies per-class weights to the loss function."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(outputs.logits.device))
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def load_splits():
    train_df = pd.read_csv("train.csv", encoding="utf-8-sig")
    val_df = pd.read_csv("val.csv", encoding="utf-8-sig")
    emotions = sorted(train_df["Final_Ground_Truth"].unique())
    label2id = {e: i for i, e in enumerate(emotions)}
    id2label = {i: e for e, i in label2id.items()}
    train_df["label"] = train_df["Final_Ground_Truth"].map(label2id)
    val_df["label"] = val_df["Final_Ground_Truth"].map(label2id)
    return train_df, val_df, emotions, label2id, id2label


def tokenize_datasets(train_df, val_df, tokenizer):
    def tokenize(batch):
        return tokenizer(batch["Text"], padding="max_length", truncation=True, max_length=MAX_LEN)

    train_ds = Dataset.from_pandas(train_df[["Text", "label"]]).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df[["Text", "label"]]).map(tokenize, batched=True)
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    val_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    return train_ds, val_ds


def make_compute_metrics(emotions):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        report = classification_report(labels, preds, target_names=emotions,
                                        output_dict=True, zero_division=0)
        return {"accuracy": report["accuracy"], "f1_macro": report["macro avg"]["f1-score"]}
    return compute_metrics


def train(mode: str):
    train_df, val_df, emotions, label2id, id2label = load_splits()
    print("Labels:", label2id)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds, val_ds = tokenize_datasets(train_df, val_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(emotions), id2label=id2label, label2id=label2id)

    weighted = mode == "weighted"
    output_dir = "./arabert_emotion_weighted" if weighted else "./arabert_emotion"
    save_dir = "./arabert_emotion_weighted_final" if weighted else "./arabert_emotion_final"
    num_epochs = 10 if weighted else 5

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        fp16=True,
    )

    compute_metrics = make_compute_metrics(emotions)

    if weighted:
        class_weights = compute_class_weight(
            class_weight="balanced", classes=np.array(range(len(emotions))), y=train_df["label"])
        weights_tensor = torch.tensor(class_weights, dtype=torch.float)
        print("Class weights:")
        for e, w in zip(emotions, class_weights):
            print(f"  {e:<12} {w:.3f}")

        trainer = WeightedTrainer(
            model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
            compute_metrics=compute_metrics, class_weights=weights_tensor)
        print("Training with class weights started...")
    else:
        trainer = Trainer(
            model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
            compute_metrics=compute_metrics)
        print("Training started...")

    trainer.train()
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Model saved: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["normal", "weighted"], default="normal",
                         help="normal = 5 epochs, plain cross-entropy. "
                              "weighted = 10 epochs, class-weighted loss for imbalance.")
    args = parser.parse_args()
    train(args.mode)
