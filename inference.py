"""
============================================================
  STEP 5: Inference / Prediction Pipeline
  File: inference.py
============================================================
"""

import numpy as np
from data_preprocessing import TextPreprocessor

LABEL_NAMES = ['negative', 'neutral', 'positive']
EMOJI_MAP   = {'negative': '�', 'neutral': '🎯', 'positive': '👍'}


class SentimentPredictor:
    """
    Wraps a trained sklearn model + TF-IDF vectorizer
    for single and batch prediction.
    """

    def __init__(self, model, vectorizer, preprocessor: TextPreprocessor = None):
        self.model       = model
        self.vectorizer  = vectorizer
        self.preprocessor = preprocessor or TextPreprocessor()

    # ── Single prediction ─────────────────────
    def predict(self, text: str) -> dict:
        clean    = self.preprocessor.clean(text)
        vec      = self.vectorizer.transform([clean])
        label_id = self.model.predict(vec)[0]
        label    = LABEL_NAMES[label_id]

        # Confidence (probability) if available
        confidence = None
        if hasattr(self.model, 'predict_proba'):
            proba      = self.model.predict_proba(vec)[0]
            confidence = {LABEL_NAMES[i]: round(float(p), 4) for i, p in enumerate(proba)}

        return {
            "text":       text,
            "clean_text": clean,
            "sentiment":  label,
            "emoji":      EMOJI_MAP[label],
            "label_id":   int(label_id),
            "confidence": confidence,
        }

    # ── Batch prediction ──────────────────────
    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]

    # ── Pretty print ──────────────────────────
    @staticmethod
    def display(result: dict) -> None:
        print("\n" + "─"*55)
        print(f"  📝 Text      : {result['text'][:80]}")
        print(f"  🧹 Cleaned   : {result['clean_text'][:80]}")
        print(f"  🏷️  Sentiment : {result['sentiment'].upper()} {result['emoji']}")
        if result['confidence']:
            print("  📊 Confidence:")
            for lbl, prob in result['confidence'].items():
                bar = '█' * int(prob * 20)
                print(f"       {lbl:<10} {prob:.4f}  {bar}")
        print("─"*55)

    # ── Interactive demo ─────────────────────
    def interactive(self) -> None:
        print("\n" + "═"*55)
        print("  🤖  LIVE SENTIMENT PREDICTOR")
        print("  Type a sentence and press Enter.")
        print("  Type 'quit' or 'exit' to stop.")
        print("═"*55)
        while True:
            try:
                text = input("\n  Enter text: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  👋 Exiting predictor.")
                break
            if text.lower() in ('quit', 'exit', 'q'):
                print("  👋 Exiting predictor.")
                break
            if not text:
                continue
            result = self.predict(text)
            self.display(result)
