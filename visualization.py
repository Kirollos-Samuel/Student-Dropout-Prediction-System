# ─────────────────────────────────────────────
#  visualization.py  —  all plots
# ─────────────────────────────────────────────

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score, accuracy_score, f1_score,
)
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import RANDOM_STATE, OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

ENGINEERED = {
    "Grade_Trend", "Approval_Rate_1sem", "Approval_Rate_2sem",
    "Total_Approved", "Avg_Grade", "Financial_Risk", "Total_Evaluations",
    "Risk_x_Approval", "Grade_x_Approved", "Eval_to_Approved",
}


# ── LR: C optimization ────────────────────────────────────────────────────────

def plot_lr_c_optimization(C_values, cv_means, best_C):
    cv_means = np.array(cv_means)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogx(C_values, cv_means, "o-", color="#378ADD", linewidth=2,
                markersize=5, label="CV accuracy")
    ax.axvline(best_C, color="#639922", linestyle="--", linewidth=1.5,
               label=f"Best C={best_C}")
    ax.axhline(0.90, color="#e74c3c", linestyle=":", linewidth=1,
               label="90% target")
    ax.set_xlabel("C (log scale)", fontsize=11)
    ax.set_ylabel("CV Accuracy", fontsize=11)
    ax.set_title("LR — C Optimization", fontsize=12)
    ax.set_ylim(0.84, 0.94)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/lr_c_optimization.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/lr_c_optimization.png")


# ── RF: search results ────────────────────────────────────────────────────────

def _clf_params(best_params: dict) -> dict:
    """Strip Pipeline prefix (model__) from RandomizedSearchCV best_params_."""
    prefix = "model__"
    return {
        k[len(prefix):]: v for k, v in best_params.items() if k.startswith(prefix)
    }


def plot_rf_optimization(rf_search, X_train, y_train, best_params):
    results_df = (pd.DataFrame(rf_search.cv_results_)
                  .sort_values("mean_test_score", ascending=False)
                  .reset_index(drop=True))

    from sklearn.ensemble import RandomForestClassifier
    from preprocessing import FeaturePreprocessor

    clf_p = _clf_params(best_params)
    n_range = [10, 50, 100, 200, 300, 500]
    nm, ns = [], []
    for n in n_range:
        pipe = Pipeline([
            ("prep", FeaturePreprocessor()),
            ("model", RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1, n_estimators=n,
                max_depth=clf_p["max_depth"],
                min_samples_split=clf_p["min_samples_split"],
                min_samples_leaf=clf_p["min_samples_leaf"],
                max_features=clf_p["max_features"],
                class_weight=clf_p["class_weight"],
            )),
        ])
        s = cross_val_score_helper(pipe, X_train, y_train)
        nm.append(s.mean()); ns.append(s.std())

    nm = np.array(nm); ns = np.array(ns)
    best_n_idx = int(np.argmax(nm))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors_t = ["#639922" if i == 0 else "#378ADD" for i in range(len(results_df))]
    axes[0].barh(range(len(results_df))[::-1], results_df["mean_test_score"],
                 xerr=results_df["std_test_score"], color=colors_t[::-1],
                 height=0.7, capsize=2, edgecolor="none")
    axes[0].axvline(rf_search.best_score_, color="#639922", linestyle="--",
                    linewidth=1.2, label=f"Best: {rf_search.best_score_:.4f}")
    axes[0].axvline(0.90, color="#e74c3c", linestyle=":", linewidth=1, label="90% target")
    axes[0].set_xlabel("CV Accuracy"); axes[0].set_yticks([])
    axes[0].set_title("RF — All 20 RandomizedSearchCV Trials", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)

    axes[1].plot(n_range, nm, "o-", color="#378ADD", linewidth=2, markersize=6,
                 label="CV accuracy")
    axes[1].fill_between(n_range, nm - ns, nm + ns, alpha=0.15, color="#378ADD")
    axes[1].scatter([n_range[best_n_idx]], [nm[best_n_idx]], color="#639922", s=80, zorder=5)
    axes[1].axvline(n_range[best_n_idx], color="#639922", linestyle="--", linewidth=1.5,
                    label=f"Best n={n_range[best_n_idx]}")
    axes[1].axhline(0.90, color="#e74c3c", linestyle=":", linewidth=1, label="90% target")
    axes[1].set_xlabel("n_estimators"); axes[1].set_ylabel("CV Accuracy")
    axes[1].set_title("RF — CV Accuracy vs Number of Trees", fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/rf_optimization.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/rf_optimization.png")


def cross_val_score_helper(model, X, y):
    from sklearn.model_selection import cross_val_score
    return cross_val_score(model, X, y, cv=CV, scoring="accuracy")


# ── XGBoost: Optuna convergence ───────────────────────────────────────────────

def plot_optuna_results(study):
    import optuna
    trial_nums  = [t.number for t in study.trials]
    trial_vals  = [t.value  for t in study.trials]
    best_so_far = [max(trial_vals[:i+1]) for i in range(len(trial_vals))]
    importances = optuna.importance.get_param_importances(study)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].scatter(trial_nums, trial_vals, alpha=0.4, s=18,
                    color="#378ADD", label="Trial CV acc")
    axes[0].plot(trial_nums, best_so_far, color="#639922", linewidth=2,
                 label="Best so far")
    axes[0].axhline(0.90, color="#e74c3c", linestyle=":", linewidth=1.2,
                    label="90% target")
    axes[0].set_xlabel("Trial", fontsize=11); axes[0].set_ylabel("CV Accuracy", fontsize=11)
    axes[0].set_title("Optuna — Convergence", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)

    imp_names = list(importances.keys())
    imp_vals  = list(importances.values())
    colors_imp = ["#e74c3c" if v == max(imp_vals) else "#378ADD" for v in imp_vals]
    axes[1].barh(imp_names, imp_vals, color=colors_imp, height=0.65, edgecolor="none")
    axes[1].set_xlabel("Importance Score", fontsize=11)
    axes[1].set_title("Optuna — Hyperparameter Importance", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/xgb_optuna_search.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/xgb_optuna_search.png")


# ── Confusion matrices ────────────────────────────────────────────────────────

def plot_confusion_matrices(results: dict, y_test):
    items = list(results.items())
    fig, axes = plt.subplots(1, len(items), figsize=(5 * len(items) + 1, 4))
    if len(items) == 1:
        axes = [axes]
    cmaps = ["Blues", "Greens", "Reds"]
    for ax, (name, res), cmap in zip(axes, items, cmaps):
        acc = accuracy_score(y_test, res["y_pred"])
        cm = confusion_matrix(y_test, res["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["Dropout", "Graduate"]).plot(
            ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(f"{name}\nacc={acc:.3f}", fontsize=10)
    plt.suptitle("Confusion Matrices", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/confusion_matrices.png")


# ── ROC curves ───────────────────────────────────────────────────────────────

def plot_roc_curves(results: dict, y_test):
    colors = ["#378ADD", "#639922", "#e74c3c"]
    fig, ax = plt.subplots(figsize=(6, 5))
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        auc = roc_auc_score(y_test, res["y_proba"])
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name}  (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4, label="Random baseline")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve — All Models", fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/roc_curves.png")


# ── Feature importance ────────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names, title="Feature Importance",
                             importance_type="sklearn", top_n=15):
    if importance_type == "xgb_gain":
        imp_dict  = model.get_booster().get_score(importance_type="gain")
        imp_array = np.array([imp_dict.get(f, 0.0) for f in feature_names])
        xlabel    = "Feature Importance (gain)"
    else:
        imp_array = model.feature_importances_
        xlabel    = "Feature Importance (mean impurity decrease)"

    top_idx   = np.argsort(imp_array)[-top_n:]
    top_names = [feature_names[i] for i in top_idx]
    top_vals  = imp_array[top_idx]
    bar_colors = ["#e74c3c" if n in ENGINEERED else "#378ADD" for n in top_names]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_names, top_vals, color=bar_colors, height=0.65, edgecolor="none")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(f"{title} — Top {top_n}", fontsize=13, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9)
    ax.legend(handles=[
        Patch(color="#378ADD", label="Original feature"),
        Patch(color="#e74c3c", label="Engineered feature"),
    ], fontsize=9)
    plt.tight_layout()
    fname = title.lower().replace(" ", "_").replace("—", "").replace("(", "").replace(")", "")
    path  = f"{OUTPUT_DIR}/{fname}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path}")


# ── Learning curves ───────────────────────────────────────────────────────────

def plot_learning_curves(models_dict: dict, X_train, y_train):
    n = len(models_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    colors = ["#378ADD", "#639922", "#e74c3c"]

    for ax, (name, model), color in zip(axes, models_dict.items(), colors):
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train,
            cv=CV, scoring="accuracy",
            train_sizes=np.linspace(0.1, 1.0, 10),
            n_jobs=-1,
        )
        tm, ts = train_scores.mean(axis=1), train_scores.std(axis=1)
        vm, vs = val_scores.mean(axis=1),   val_scores.std(axis=1)
        gap    = tm[-1] - vm[-1]

        verdict = (
            "Underfitting"        if vm[-1] < 0.75 else
            "Overfitting"         if gap > 0.10    else
            "Slight Overfitting"  if gap > 0.05    else
            "Good Generalization"
        )

        ax.plot(train_sizes, tm, "o-",  color=color, linewidth=2, label="Train accuracy")
        ax.plot(train_sizes, vm, "s--", color=color, linewidth=2, label="CV accuracy", alpha=0.6)
        ax.fill_between(train_sizes, tm - ts, tm + ts, alpha=0.1, color=color)
        ax.fill_between(train_sizes, vm - vs, vm + vs, alpha=0.1, color=color)
        ax.axhline(0.90, color="gray", linestyle=":", linewidth=1, label="90% target")
        ax.set_title(f"{name}\nGap: {gap:.3f}  |  {verdict}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Set Size", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_ylim(0.75, 1.02)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Learning Curves — All Models", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/learning_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/learning_curves.png")


# ── Generalization bar chart ──────────────────────────────────────────────────

def plot_generalization_summary(results: dict, X_train, y_train, y_test):
    model_names = list(results.keys())
    x = np.arange(len(model_names))
    w = 0.25

    train_accs = [r["train_acc"] for r in results.values()]
    cv_accs    = [r["cv_scores"].mean() for r in results.values()]
    test_accs  = [r["test_acc"] for r in results.values()]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w, train_accs, w, label="Train",      color="#9FC5E8", edgecolor="#378ADD", linewidth=0.8)
    ax.bar(x,     cv_accs,    w, label="CV (5-fold)", color="#B6D7A8", edgecolor="#639922", linewidth=0.8)
    ax.bar(x + w, test_accs,  w, label="Test",        color="#F9CB9C", edgecolor="#BA7517", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylim(0.88, 1.0)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.axhline(0.90, color="#e74c3c", linestyle=":", linewidth=1.2, label="90% target")
    ax.set_title("Generalization Check — Train vs CV vs Test", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/generalization_summary.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/generalization_summary.png")


# ── Final comparison table ────────────────────────────────────────────────────

def print_comparison_table(results: dict, y_test):
    rows = []
    for name, res in results.items():
        rows.append({
            "Model"          : name,
            "Train acc"      : round(res["train_acc"], 4),
            "CV acc"         : f"{res['cv_scores'].mean():.4f} ± {res['cv_scores'].std():.4f}",
            "Test acc"       : round(res["test_acc"], 4),
            "Train-test gap" : round(res["gap"], 4),
            "AUC"            : round(res["auc"], 4),
            "F1 Dropout"     : round(f1_score(y_test, res["y_pred"], pos_label=0), 4),
            "F1 Graduate"    : round(f1_score(y_test, res["y_pred"], pos_label=1), 4),
        })
    cmp_df = pd.DataFrame(rows).set_index("Model")
    print("\n" + "="*70)
    print("  FINAL COMPARISON TABLE")
    print("="*70)
    print(cmp_df.to_string())
    cmp_df.to_csv(f"{OUTPUT_DIR}/comparison_table.csv")
    print(f"\nSaved -> {OUTPUT_DIR}/comparison_table.csv")
    return cmp_df
