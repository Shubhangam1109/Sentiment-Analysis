"""
============================================================
  STEP 4: Evaluation — F1, Precision, Recall, Accuracy,
           ROC-AUC, Confusion Matrix, Classification Report
  File: evaluation.py
============================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)

LABEL_NAMES = ['negative', 'neutral', 'positive']
OUTPUT_DIR  = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Core metrics computation
# ─────────────────────────────────────────────
def compute_metrics(y_true, y_pred, model_name: str = "") -> dict:
    """Return a full dict of classification metrics."""
    acc       = accuracy_score(y_true, y_pred)
    prec_w    = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec_w     = recall_score(y_true, y_pred,    average='weighted', zero_division=0)
    f1_w      = f1_score(y_true, y_pred,        average='weighted', zero_division=0)
    f1_macro  = f1_score(y_true, y_pred,        average='macro',    zero_division=0)
    f1_micro  = f1_score(y_true, y_pred,        average='micro',    zero_division=0)
    f1_per    = f1_score(y_true, y_pred,        average=None,       zero_division=0)
    prec_per  = precision_score(y_true, y_pred, average=None,       zero_division=0)
    rec_per   = recall_score(y_true, y_pred,    average=None,       zero_division=0)

    return {
        "model":            model_name,
        "accuracy":         round(acc,      4),
        "precision_w":      round(prec_w,   4),
        "recall_w":         round(rec_w,    4),
        "f1_weighted":      round(f1_w,     4),
        "f1_macro":         round(f1_macro, 4),
        "f1_micro":         round(f1_micro, 4),
        "f1_per_class":     {LABEL_NAMES[i]: round(v, 4) for i, v in enumerate(f1_per)},
        "precision_per_class": {LABEL_NAMES[i]: round(v, 4) for i, v in enumerate(prec_per)},
        "recall_per_class": {LABEL_NAMES[i]: round(v, 4) for i, v in enumerate(rec_per)},
    }


# ─────────────────────────────────────────────
# Pretty console printer
# ─────────────────────────────────────────────
def print_metrics(metrics: dict) -> None:
    name = metrics.get("model", "Model")
    print("\n" + "═"*55)
    print(f"  📊  Evaluation Report — {name}")
    print("═"*55)
    print(f"  Accuracy            : {metrics['accuracy']:.4f}")
    print(f"  Precision (weighted): {metrics['precision_w']:.4f}")
    print(f"  Recall    (weighted): {metrics['recall_w']:.4f}")
    print(f"  F1 Score  (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  F1 Score  (macro)   : {metrics['f1_macro']:.4f}")
    print(f"  F1 Score  (micro)   : {metrics['f1_micro']:.4f}")
    print("─"*55)
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("─"*55)
    for label in LABEL_NAMES:
        p = metrics['precision_per_class'].get(label, 0)
        r = metrics['recall_per_class'].get(label, 0)
        f = metrics['f1_per_class'].get(label, 0)
        print(f"  {label:<12} {p:>10.4f} {r:>10.4f} {f:>10.4f}")
    print("═"*55 + "\n")


# ─────────────────────────────────────────────
# Classification Report (sklearn's full report)
# ─────────────────────────────────────────────
def print_classification_report(y_true, y_pred) -> None:
    print("\n  📋  Full Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, zero_division=0))


# ─────────────────────────────────────────────
# Confusion Matrix Plot
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name: str = "model") -> str:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax
    )
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label',      fontsize=11)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"🖼️  Confusion matrix saved → {path}")
    return path


# ─────────────────────────────────────────────
# F1 Comparison bar chart across models
# ─────────────────────────────────────────────
def plot_model_comparison(results: list) -> str:
    """results: list of metric dicts (one per model)."""
    names  = [r['model']       for r in results]
    f1_w   = [r['f1_weighted'] for r in results]
    f1_mac = [r['f1_macro']    for r in results]
    acc    = [r['accuracy']    for r in results]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width,  f1_w,   width, label='F1 Weighted', color='steelblue',   alpha=0.85)
    ax.bar(x,          f1_mac, width, label='F1 Macro',    color='darkorange',  alpha=0.85)
    ax.bar(x + width,  acc,    width, label='Accuracy',    color='forestgreen', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — F1 & Accuracy', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"🖼️  Model comparison chart saved → {path}")
    return path


# ─────────────────────────────────────────────
# Evaluator class — wraps everything
# ─────────────────────────────────────────────
class Evaluator:

    def __init__(self):
        self.all_results = []

    def evaluate(self, model, X_test, y_test, model_name: str) -> dict:
        print(f"\n🔍 Evaluating: {model_name}")
        y_pred = model.predict(X_test)

        metrics = compute_metrics(y_test, y_pred, model_name)
        print_metrics(metrics)
        print_classification_report(y_test, y_pred)
        plot_confusion_matrix(y_test, y_pred, model_name)

        self.all_results.append(metrics)
        return metrics

    def evaluate_all(self, trained_models: dict, X_test, y_test) -> list:
        print("\n" + "═"*55)
        print("  STEP 4 ▶ Evaluating All Models")
        print("═"*55)

        for name, model in trained_models.items():
            self.evaluate(model, X_test, y_test, name)

        plot_model_comparison(self.all_results)
        self._print_leaderboard()
        return self.all_results

    def _print_leaderboard(self) -> None:
        ranked = sorted(self.all_results, key=lambda r: r['f1_weighted'], reverse=True)
        print("\n" + "═"*60)
        print("  🏆  LEADERBOARD  (sorted by F1 Weighted)")
        print("═"*60)
        print(f"  {'Rank':<5} {'Model':<25} {'F1-W':>8} {'F1-Mac':>8} {'Acc':>8}")
        print("─"*60)
        for i, r in enumerate(ranked, 1):
            print(f"  {i:<5} {r['model']:<25} {r['f1_weighted']:>8.4f} "
                  f"{r['f1_macro']:>8.4f} {r['accuracy']:>8.4f}")
        print("═"*60)
        print(f"\n  🥇  Best Model: {ranked[0]['model']}")
