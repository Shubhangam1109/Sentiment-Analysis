"""
============================================================
  Hyperparameter Tuning
  File: hyperparameter_tuning.py

  Two strategies:
    1. GridSearchCV   — exhaustive grid over a parameter space
    2. Optuna         — Bayesian / TPE search (install: pip install optuna)
============================================================
"""

import os
import warnings
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer

warnings.filterwarnings("ignore")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

f1_weighted = make_scorer(f1_score, average='weighted', zero_division=0)


# ─────────────────────────────────────────────
# 1. Grid Search
# ─────────────────────────────────────────────
GRID_CONFIGS = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "C":       [0.01, 0.1, 1.0, 10.0],
            "solver":  ["lbfgs", "saga"],
            "penalty": ["l2"],
        },
    },
    "Linear SVM": {
        "model": LinearSVC(max_iter=2000, random_state=42),
        "params": {
            "C":    [0.01, 0.1, 1.0, 5.0, 10.0],
            "loss": ["hinge", "squared_hinge"],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth":    [None, 10, 20],
            "min_samples_split": [2, 5],
        },
    },
}


def run_grid_search(X_train, y_train, cv: int = 5, verbose: int = 1) -> dict:
    """Run GridSearchCV for all configured models."""
    print("\n" + "═"*60)
    print("  🔍  GRID SEARCH — Hyperparameter Tuning")
    print("═"*60)

    best_results = {}

    for name, cfg in GRID_CONFIGS.items():
        print(f"\n⚙️  Tuning: {name}")
        gs = GridSearchCV(
            estimator=cfg["model"],
            param_grid=cfg["params"],
            scoring=f1_weighted,
            cv=cv,
            n_jobs=-1,
            verbose=verbose,
            refit=True,
            return_train_score=True,
        )
        gs.fit(X_train, y_train)

        best_results[name] = {
            "best_estimator": gs.best_estimator_,
            "best_params":    gs.best_params_,
            "best_score":     round(gs.best_score_, 4),
            "cv_results":     gs.cv_results_,
        }

        print(f"   ✅ Best F1 (CV): {gs.best_score_:.4f}")
        print(f"   📌 Best Params : {gs.best_params_}")

    _print_tuning_summary(best_results)
    _plot_tuning_results(best_results)
    return best_results


# ─────────────────────────────────────────────
# 2. Optuna (Bayesian / TPE search)
# ─────────────────────────────────────────────
def run_optuna_search(X_train, y_train, n_trials: int = 30, cv: int = 5) -> dict:
    """Optuna TPE search over Logistic Regression + SVM hyperparams."""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("⚠️  Optuna not installed. Run: pip install optuna")
        return {}

    print("\n" + "═"*60)
    print(f"  🧪  OPTUNA SEARCH — {n_trials} trials per model")
    print("═"*60)

    results = {}

    # ── LR objective ─────────────────────────
    def lr_objective(trial):
        C       = trial.suggest_float("C", 1e-3, 100.0, log=True)
        solver  = trial.suggest_categorical("solver", ["lbfgs", "saga"])
        model   = LogisticRegression(C=C, solver=solver, max_iter=1000, random_state=42)
        scores  = cross_val_score(model, X_train, y_train, cv=cv, scoring=f1_weighted, n_jobs=-1)
        return scores.mean()

    print("\n⚙️  Optimising: Logistic Regression")
    lr_study = optuna.create_study(direction="maximize",
                                   sampler=optuna.samplers.TPESampler(seed=42))
    lr_study.optimize(lr_objective, n_trials=n_trials, show_progress_bar=False)
    results["Logistic Regression (Optuna)"] = {
        "best_params": lr_study.best_params,
        "best_score":  round(lr_study.best_value, 4),
        "study":       lr_study,
    }
    print(f"   ✅ Best F1: {lr_study.best_value:.4f} | Params: {lr_study.best_params}")

    # ── SVM objective ─────────────────────────
    def svm_objective(trial):
        C    = trial.suggest_float("C", 1e-3, 100.0, log=True)
        loss = trial.suggest_categorical("loss", ["hinge", "squared_hinge"])
        model = LinearSVC(C=C, loss=loss, max_iter=2000, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=f1_weighted, n_jobs=-1)
        return scores.mean()

    print("\n⚙️  Optimising: Linear SVM")
    svm_study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
    svm_study.optimize(svm_objective, n_trials=n_trials, show_progress_bar=False)
    results["Linear SVM (Optuna)"] = {
        "best_params": svm_study.best_params,
        "best_score":  round(svm_study.best_value, 4),
        "study":       svm_study,
    }
    print(f"   ✅ Best F1: {svm_study.best_value:.4f} | Params: {svm_study.best_params}")

    _plot_optuna_history(results)
    _print_tuning_summary(results)
    return results


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _print_tuning_summary(results: dict):
    print("\n" + "─"*60)
    print(f"  {'Model':<30} {'Best CV F1':>12}")
    print("─"*60)
    for name, r in sorted(results.items(), key=lambda x: x[1]["best_score"], reverse=True):
        print(f"  {name:<30} {r['best_score']:>12.4f}")
    print("─"*60)


def _plot_tuning_results(grid_results: dict):
    names  = list(grid_results.keys())
    scores = [r["best_score"] for r in grid_results.values()]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names, scores, color='steelblue', alpha=0.85)
    ax.bar_label(bars, fmt='%.4f', padding=4)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Best CV F1 (weighted)")
    ax.set_title("Grid Search — Best F1 per Model", fontsize=13, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "grid_search_results.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n🖼️  Grid search chart saved → {path}")


def _plot_optuna_history(optuna_results: dict):
    try:
        import optuna
    except ImportError:
        return

    fig, axes = plt.subplots(1, len(optuna_results), figsize=(7 * len(optuna_results), 4))
    if len(optuna_results) == 1:
        axes = [axes]

    for ax, (name, r) in zip(axes, optuna_results.items()):
        study = r.get("study")
        if study is None:
            continue
        vals = [t.value for t in study.trials if t.value is not None]
        best = np.maximum.accumulate(vals)
        ax.plot(vals, alpha=0.4, color='steelblue', label='Trial F1')
        ax.plot(best, color='darkorange', linewidth=2, label='Best so far')
        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.set_xlabel("Trial")
        ax.set_ylabel("F1 (weighted)")
        ax.legend(fontsize=8)
        ax.grid(linestyle='--', alpha=0.4)

    plt.suptitle("Optuna Optimisation History", fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "optuna_history.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"🖼️  Optuna history chart saved → {path}")


# ─────────────────────────────────────────────
# Retrain best model with tuned params
# ─────────────────────────────────────────────
def retrain_best(grid_results: dict, X_train, y_train) -> tuple:
    best_name = max(grid_results, key=lambda n: grid_results[n]["best_score"])
    best_est  = grid_results[best_name]["best_estimator"]
    best_est.fit(X_train, y_train)

    path = os.path.join(OUTPUT_DIR, "tuned_best_model.pkl")
    joblib.dump(best_est, path)
    print(f"\n💾 Tuned best model saved: '{best_name}' → {path}")
    return best_name, best_est
