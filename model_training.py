"""
============================================================
  STEP 3: Model Training — Multiple Models + Comparison
  File: model_training.py
============================================================
"""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score


# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────
def get_models() -> dict:
    """Return a dict of model_name → sklearn estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver='lbfgs', random_state=42
        ),
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Linear SVM": LinearSVC(
            C=1.0, max_iter=2000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42
        ),
    }


# ─────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────
class ModelTrainer:

    def __init__(self):
        self.models   = get_models()
        self.trained  = {}          # name → fitted model
        self.cv_scores = {}         # name → cross-val F1 mean

    # ── Train all models ──────────────────────
    def train_all(self, X_train, y_train, cv_folds: int = 5):
        print("\n" + "═"*55)
        print("  STEP 3 ▶ Training Models")
        print("═"*55)

        for name, model in self.models.items():
            print(f"\n🔧 Training  →  {name}")

            # Cross-validation on training set
            cv_f1 = cross_val_score(
                model, X_train, y_train,
                cv=cv_folds, scoring='f1_weighted', n_jobs=-1
            )
            self.cv_scores[name] = cv_f1
            print(f"   CV F1 (weighted): {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

            # Final fit on full training split
            model.fit(X_train, y_train)
            self.trained[name] = model

        print("\n✅ All models trained successfully!\n")
        return self.trained

    # ── Save / Load best model ────────────────
    def save_best(self, path: str = "best_model.pkl"):
        best_name = max(self.cv_scores, key=lambda n: self.cv_scores[n].mean())
        best_model = self.trained[best_name]
        joblib.dump(best_model, path)
        print(f"💾 Best model saved: '{best_name}' → {path}")
        return best_name, best_model

    @staticmethod
    def load(path: str = "best_model.pkl"):
        model = joblib.load(path)
        print(f"📂 Model loaded from {path}")
        return model

    # ── CV summary table ─────────────────────
    def cv_summary(self) -> None:
        print("\n" + "─"*55)
        print(f"  {'Model':<25} {'Mean F1':>10} {'Std F1':>10}")
        print("─"*55)
        for name, scores in sorted(
            self.cv_scores.items(), key=lambda x: x[1].mean(), reverse=True
        ):
            print(f"  {name:<25} {scores.mean():>10.4f} {scores.std():>10.4f}")
        print("─"*55 + "\n")
