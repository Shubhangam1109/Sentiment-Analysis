"""
============================================================
  Main Runner — Full Sentiment Analysis Pipeline v2
  File: main.py

  Usage:
    python main.py                        # Train ML models (sample data)
    python main.py --csv data.csv         # Train ML models (your CSV)
    python main.py --tune                 # + GridSearch hyperparameter tuning
    python main.py --bert                 # + BERT zero-shot evaluation
    python main.py --bert --finetune      # + BERT fine-tuning on your data
    python main.py --all                  # Run everything
    python main.py --predict              # Interactive CLI prediction
    python main.py --web                  # Launch Flask web UI
============================================================
"""

import argparse
import joblib
import os
import sys

from data_preprocessing      import DataManager
from model_training          import ModelTrainer
from evaluation              import Evaluator
from inference               import SentimentPredictor
from hyperparameter_tuning   import run_grid_search, run_optuna_search, retrain_best
from bert_model              import BERTSentimentClassifier

OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.pkl")
VEC_PATH   = os.path.join(OUTPUT_DIR, "vectorizer.pkl")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# TRAIN (ML models)
# ─────────────────────────────────────────────
def run_training(csv_path=None):
    print("\n" + "█"*58)
    print("  🚀  SENTIMENT ANALYSIS — FULL PIPELINE v2")
    print("█"*58)

    dm  = DataManager(csv_path=csv_path)
    df  = dm.load()
    X_train, X_val, X_test, y_train, y_val, y_test = dm.split(df)
    X_train_v, X_val_v, X_test_v = dm.vectorize(X_train, X_val, X_test)

    trainer = ModelTrainer()
    trained = trainer.train_all(X_train_v, y_train)
    trainer.cv_summary()

    evaluator = Evaluator()
    evaluator.evaluate_all(trained, X_test_v, y_test)

    best_name, best_model = trainer.save_best(MODEL_PATH)
    joblib.dump(dm.vectorizer, VEC_PATH)
    print(f"💾 Vectorizer saved → {VEC_PATH}")

    # Sample predictions
    print("\n" + "═"*55)
    print("  Sample Predictions with Best ML Model")
    print("═"*55)
    predictor = SentimentPredictor(best_model, dm.vectorizer)
    for text in [
        "Absolutely love this, best thing ever!",
        "It's okay, nothing to write home about.",
        "Complete disaster. Worst experience ever.",
    ]:
        SentimentPredictor.display(predictor.predict(text))

    return dm, X_train_v, X_val_v, X_test_v, X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# HYPERPARAMETER TUNING
# ─────────────────────────────────────────────
def run_tuning(X_train_v, y_train):
    print("\n" + "█"*58)
    print("  🔬  HYPERPARAMETER TUNING")
    print("█"*58)

    grid_results = run_grid_search(X_train_v, y_train, cv=5)
    retrain_best(grid_results, X_train_v, y_train)

    try:
        import optuna
        print("\n⚡ Running Optuna (Bayesian) search...")
        run_optuna_search(X_train_v, y_train, n_trials=20)
    except ImportError:
        print("ℹ️  Optuna not installed. Skipping Bayesian search.")
        print("   Install with: pip install optuna")


# ─────────────────────────────────────────────
# BERT
# ─────────────────────────────────────────────
def run_bert(X_train=None, X_val=None, X_test=None,
             y_train=None, y_val=None, y_test=None,
             finetune: bool = False):
    print("\n" + "█"*58)
    print("  🤖  BERT TRANSFORMER")
    print("█"*58)

    if finetune and X_train is not None:
        bert = BERTSentimentClassifier(zero_shot=False)
        bert.fine_tune(X_train, y_train, X_val, y_val, epochs=3)
        bert.evaluate(X_test, y_test)
    else:
        bert = BERTSentimentClassifier(zero_shot=True)
        bert.load_zero_shot()
        print("\n  📝  Zero-shot BERT Predictions:")
        for text in [
            "This is absolutely fantastic!",
            "Meh, it's alright.",
            "Worst decision of my life.",
        ]:
            r = bert.predict(text)
            print(f"\n  Text      : {text}")
            print(f"  Sentiment : {r['sentiment'].upper()}")
            print(f"  Confidence: {r['confidence']}")
    return bert


# ─────────────────────────────────────────────
# WEB UI
# ─────────────────────────────────────────────
def run_web():
    try:
        import flask
    except ImportError:
        print("❌ Flask not installed. Run: pip install flask")
        sys.exit(1)
    os.system("python app.py")


# ─────────────────────────────────────────────
# PREDICT CLI
# ─────────────────────────────────────────────
def run_predict():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
        print("❌ No trained model found. Run training first: python main.py")
        sys.exit(1)
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    SentimentPredictor(model, vectorizer).interactive()


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentiment Analysis Pipeline v2")
    parser.add_argument('--csv',      type=str,            help="Path to CSV (text, label columns)")
    parser.add_argument('--tune',     action='store_true', help="Run hyperparameter tuning")
    parser.add_argument('--bert',     action='store_true', help="Run BERT model")
    parser.add_argument('--finetune', action='store_true', help="Fine-tune BERT (use with --bert)")
    parser.add_argument('--all',      action='store_true', help="Run entire pipeline")
    parser.add_argument('--predict',  action='store_true', help="Interactive CLI predictor")
    parser.add_argument('--web',      action='store_true', help="Launch Flask web UI")
    args = parser.parse_args()

    if args.predict:
        run_predict()
    elif args.web:
        run_web()
    else:
        do_tune     = args.tune or args.all
        do_bert     = args.bert or args.all
        do_finetune = args.finetune

        dm, Xtrv, Xvv, Xtev, Xtr, Xv, Xte, ytr, yv, yte = run_training(args.csv)

        if do_tune:
            run_tuning(Xtrv, ytr)

        if do_bert:
            run_bert(Xtr, Xv, Xte, ytr, yv, yte, finetune=do_finetune)

        print("\n" + "█"*58)
        print("  ✅  ALL DONE")
        print(f"  Charts & models saved in: ./{OUTPUT_DIR}/")
        print("  Launch web UI: python app.py")
        print("█"*58 + "\n")
