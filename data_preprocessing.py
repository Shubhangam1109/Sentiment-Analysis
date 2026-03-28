"""
============================================================
  STEP 2: Data Preparation & Preprocessing
  File: data_preprocessing.py
============================================================
"""

import re
import string
import nltk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ─────────────────────────────────────────────
# Sample dataset (replace with your own CSV)
# ─────────────────────────────────────────────
SAMPLE_DATA = [
    # Positive — Diverse emotional words
    ("I absolutely love this product! It works perfectly.", "positive"),
    ("Amazing experience, highly recommend to everyone!", "positive"),
    ("This is the best purchase I have ever made.", "positive"),
    ("Fantastic quality, exceeded my expectations.", "positive"),
    ("Very happy with the results, will buy again.", "positive"),
    ("Outstanding customer service and fast delivery.", "positive"),
    ("Great value for money, really satisfied.", "positive"),
    ("The product is excellent and works as described.", "positive"),
    ("Wonderful! Everything about this is perfect.", "positive"),
    ("I'm thrilled with my purchase, absolutely brilliant.", "positive"),
    ("Super fast shipping and great packaging.", "positive"),
    ("Love the design and build quality of this item.", "positive"),
    ("Very pleased, does exactly what it says.", "positive"),
    ("Top notch product, would highly recommend.", "positive"),
    ("Incredible experience from start to finish!", "positive"),
    ("I'm so excited about this purchase!", "positive"),
    ("Delighted with the results, very happy customer.", "positive"),
    ("This exceeded all my expectations, magnificent!", "positive"),
    ("Impressed with the quality and performance.", "positive"),
    ("Absolutely stunning, best decision ever made.", "positive"),
    # Negative — Diverse emotional words
    ("Terrible product, broke after one day of use.", "negative"),
    ("Worst purchase I have ever made, avoid this.", "negative"),
    ("Very disappointed, nothing works as advertised.", "negative"),
    ("Horrible quality, complete waste of money.", "negative"),
    ("Do not buy this, total scam and fraud.", "negative"),
    ("Extremely poor customer service, no response.", "negative"),
    ("Product arrived damaged and support is useless.", "negative"),
    ("Absolutely awful, returned immediately.", "negative"),
    ("Defective item, stopped working within a week.", "negative"),
    ("Terrible experience, will never shop here again.", "negative"),
    ("Cheap material, falls apart easily.", "negative"),
    ("False advertising, product is nothing like described.", "negative"),
    ("Very slow shipping and poor packaging.", "negative"),
    ("Garbage product, money down the drain.", "negative"),
    ("Pathetic quality, deeply regret this purchase.", "negative"),
    ("Disgusting product, total disappointment.", "negative"),
    ("Infuriating experience, absolutely hate it.", "negative"),
    ("Appalling quality, never coming back.", "negative"),
    ("Dreadful service, will not recommend.", "negative"),
    ("Awful experience, worst company ever.", "negative"),
    # Neutral — Diverse objective descriptions
    ("The product is okay, nothing special about it.", "neutral"),
    ("It works as expected, nothing more nothing less.", "neutral"),
    ("Average quality, does the job but nothing impressive.", "neutral"),
    ("Shipping was on time, product is decent.", "neutral"),
    ("It is fine for the price, not great not bad.", "neutral"),
    ("The item matches the description, neutral experience.", "neutral"),
    ("Standard product, met basic expectations.", "neutral"),
    ("Okay experience overall, room for improvement.", "neutral"),
    ("Product is usable but lacks premium features.", "neutral"),
    ("Acceptable quality for everyday use.", "neutral"),
    ("Not exceptional but not bad either.", "neutral"),
    ("Moderate satisfaction, could be better.", "neutral"),
    ("The product is adequate for basic tasks.", "neutral"),
    ("Fair pricing, average performance.", "neutral"),
    ("Gets the job done, but nothing to rave about.", "neutral"),
    ("Product arrived as described, serviceable.", "neutral"),
    ("It serves its purpose, fairly typical.", "neutral"),
    ("Decent product, meets basic requirements.", "neutral"),
    ("Neither impressive nor disappointing overall.", "neutral"),
    ("Typical quality for this price range.", "neutral"),
]


class TextPreprocessor:
    """Cleans and normalizes raw text."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)          # URLs
        text = re.sub(r'@\w+|#\w+', '', text)               # mentions/hashtags
        text = re.sub(r'[^a-z\s]', '', text)                # non-alpha
        text = re.sub(r'\s+', ' ', text).strip()            # extra spaces
        tokens = text.split()
        tokens = [t for t in tokens if t not in self.stop_words]
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return ' '.join(tokens)


class DataManager:
    """Handles dataset loading, splitting, and vectorization."""

    LABEL_MAP = {'negative': 0, 'neutral': 1, 'positive': 2}
    LABEL_NAMES = ['negative', 'neutral', 'positive']

    def __init__(self, csv_path: str = None):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=10_000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        self.csv_path = csv_path

    # ── Load ──────────────────────────────────
    def load(self) -> pd.DataFrame:
        if self.csv_path:
            df = pd.read_csv(self.csv_path)
            assert 'text' in df.columns and 'label' in df.columns, \
                "CSV must have 'text' and 'label' columns."
        else:
            print("ℹ️  No CSV provided — using built-in sample dataset.")
            df = pd.DataFrame(SAMPLE_DATA, columns=['text', 'label'])

        df['clean_text'] = df['text'].apply(self.preprocessor.clean)
        df['label_id']   = df['label'].map(self.LABEL_MAP)
        print(f"✅ Loaded {len(df)} samples | Label distribution:\n"
              f"{df['label'].value_counts().to_string()}\n")
        return df

    # ── Split ─────────────────────────────────
    def split(self, df: pd.DataFrame, test_size=0.20, val_size=0.10):
        X = df['clean_text'].to_numpy()
        y = df['label_id'].to_numpy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size / (1 - test_size),
            random_state=42, stratify=y_train
        )

        print(f"📊 Split → Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ── TF-IDF vectors ────────────────────────
    def vectorize(self, X_train, X_val, X_test):
        X_train_v = self.vectorizer.fit_transform(X_train)
        X_val_v   = self.vectorizer.transform(X_val)
        X_test_v  = self.vectorizer.transform(X_test)
        print(f"🔢 TF-IDF vocab size: {len(self.vectorizer.vocabulary_)}")
        return X_train_v, X_val_v, X_test_v
