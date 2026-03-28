"""
============================================================
  BERT / Transformer Sentiment Classifier
  File: bert_model.py

  Uses HuggingFace distilbert-base-uncased-finetuned-sst-2
  for zero-shot inference, plus a fine-tuning option on
  your own labelled data.
============================================================
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, classification_report
)

LABEL_NAMES   = ['negative', 'neutral', 'positive']
PRETRAINED    = "distilbert-base-uncased"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
FINETUNE_PATH = "outputs/bert_finetuned"


# ─────────────────────────────────────────────
# PyTorch Dataset wrapper
# ─────────────────────────────────────────────
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=max_len, return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ─────────────────────────────────────────────
# Compute metrics callback for Trainer
# ─────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":    accuracy_score(labels, preds),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
        "f1_macro":    f1_score(labels, preds, average="macro",    zero_division=0),
        "precision":   precision_score(labels, preds, average="weighted", zero_division=0),
        "recall":      recall_score(labels, preds,    average="weighted", zero_division=0),
    }


# ─────────────────────────────────────────────
# BERTSentimentClassifier
# ─────────────────────────────────────────────
class BERTSentimentClassifier:
    """
    Two modes:
      1. zero_shot=True  → use pretrained SST-2 model (binary) with neutral band
      2. zero_shot=False → fine-tune distilbert on your 3-class data
    """

    def __init__(self, zero_shot: bool = False):
        self.zero_shot = zero_shot
        self.tokenizer = None
        self.model     = None
        self.trainer   = None

        print(f"\n🤖 BERT Classifier | Mode: {'Zero-Shot' if zero_shot else 'Fine-Tune'} | Device: {DEVICE.upper()}")

    # ── Zero-shot (fast, no training) ─────────
    def load_zero_shot(self):
        """Load pretrained SST-2 pipeline; map scores to 3 classes."""
        print("⬇️  Loading pretrained DistilBERT-SST2 pipeline...")
        self._pipe = pipeline(
            "text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if DEVICE == "cuda" else -1,
            return_all_scores=True,
        )
        print("✅ Zero-shot model ready.\n")

    def _zero_shot_predict(self, text: str) -> dict:
        scores = self._pipe(text[:512])[0]          # [{'label': 'POSITIVE', 'score': 0.97}, ...]
        score_map = {s['label']: s['score'] for s in scores}
        pos = score_map.get('POSITIVE', 0.5)
        neg = score_map.get('NEGATIVE', 0.5)
        # Map to 3 classes: neutral if neither strongly pos/neg
        if pos > 0.65:
            label, label_id = 'positive', 2
        elif neg > 0.65:
            label, label_id = 'negative', 0
        else:
            label, label_id = 'neutral', 1

        # Simple confidence: normalize pos/neg, add neutral
        total = pos + neg
        return {
            "text": text,
            "sentiment": label,
            "label_id": label_id,
            "confidence": {
                "negative": round(neg / total * 100, 1),
                "neutral":  round(max(0, 100 - (pos / total * 100) - (neg / total * 100)), 1),
                "positive": round(pos / total * 100, 1),
            }
        }

    # ── Fine-tune ─────────────────────────────
    def fine_tune(self, X_train, y_train, X_val, y_val,
                  epochs: int = 3, batch_size: int = 16, lr: float = 2e-5):
        print(f"⬇️  Loading tokenizer & model: {PRETRAINED}")
        self.tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
            PRETRAINED, num_labels=3,
            id2label={i: l for i, l in enumerate(LABEL_NAMES)},
            label2id={l: i for i, l in enumerate(LABEL_NAMES)},
        )

        train_ds = SentimentDataset(X_train, y_train, self.tokenizer)
        val_ds   = SentimentDataset(X_val,   y_val,   self.tokenizer)

        args = TrainingArguments(
            output_dir=FINETUNE_PATH,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=lr,
            warmup_ratio=0.1,
            weight_decay=0.01,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_weighted",
            logging_steps=10,
            report_to="none",
            fp16=DEVICE == "cuda",
        )

        self.trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
        )

        print(f"\n🏋️  Fine-tuning BERT for {epochs} epoch(s)...\n")
        self.trainer.train()
        print(f"\n✅ Fine-tuning complete. Model saved → {FINETUNE_PATH}\n")
        self.model.save_pretrained(FINETUNE_PATH)
        self.tokenizer.save_pretrained(FINETUNE_PATH)

    # ── Evaluate fine-tuned model ─────────────
    def evaluate(self, X_test, y_test) -> dict:
        assert self.trainer is not None, "Fine-tune the model first."
        test_ds = SentimentDataset(X_test, y_test, self.tokenizer)
        out     = self.trainer.predict(test_ds)
        preds   = np.argmax(out.predictions, axis=-1)

        print("\n" + "═"*55)
        print("  📊  BERT Fine-Tuned — Test Evaluation")
        print("═"*55)
        metrics = compute_metrics((out.predictions, y_test))
        for k, v in metrics.items():
            print(f"  {k:<20}: {v:.4f}")
        print("\n  📋 Full Classification Report:")
        print(classification_report(y_test, preds, target_names=LABEL_NAMES, zero_division=0))
        return metrics

    # ── Unified predict ───────────────────────
    def predict(self, text: str) -> dict:
        if self.zero_shot:
            return self._zero_shot_predict(text)

        # Fine-tuned inference
        assert self.tokenizer and self.model, "Model not loaded."
        enc = self.tokenizer(
            text[:512], return_tensors="pt",
            truncation=True, padding=True
        ).to(DEVICE)
        self.model.eval()
        self.model.to(DEVICE)
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs    = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        label_id = int(np.argmax(probs))
        return {
            "text":       text,
            "sentiment":  LABEL_NAMES[label_id],
            "label_id":   label_id,
            "confidence": {LABEL_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)},
        }

    # ── Load saved fine-tuned model ───────────
    @classmethod
    def load_finetuned(cls):
        obj = cls(zero_shot=False)
        print(f"📂 Loading fine-tuned BERT from {FINETUNE_PATH}...")
        obj.tokenizer = AutoTokenizer.from_pretrained(FINETUNE_PATH)
        obj.model     = AutoModelForSequenceClassification.from_pretrained(FINETUNE_PATH)
        obj.model.to(DEVICE)
        print("✅ BERT fine-tuned model loaded.\n")
        return obj
