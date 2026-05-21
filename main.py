# ─────────────────────────────────────────────
#  main.py  —  entry point
#  Run: python main.py
# ─────────────────────────────────────────────

import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # headless — remove this line if running in a notebook/IDE

from config import OUTPUT_DIR
from preprocessing import run_preprocessing
from models import (
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    evaluate_model,
)
from visualization import (
    plot_lr_c_optimization,
    plot_rf_optimization,
    plot_optuna_results,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_feature_importance,
    plot_learning_curves,
    plot_generalization_summary,
    print_comparison_table,
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    # ── 1. Preprocessing ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 1 - PREPROCESSING")
    print("="*60)
    X_train, X_test, y_train, y_test, _, X_fit, X_test_fit = run_preprocessing()
    feature_names = list(X_train.columns)

    # ── 2. Logistic Regression ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 2 - LOGISTIC REGRESSION")
    print("="*60)
    lr_pipe, best_C, C_values, cv_means = train_logistic_regression(X_fit, y_train)
    lr_results = evaluate_model(
        f"LR (C={best_C})", lr_pipe,
        X_fit, X_test_fit, y_train, y_test,
    )
    plot_lr_c_optimization(C_values, cv_means, best_C)

    # ── 3. Random Forest ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 3 - RANDOM FOREST")
    print("="*60)
    rf_pipe, rf_search = train_random_forest(X_fit, y_train)
    rf_model = rf_pipe.named_steps["model"]
    rf_results = evaluate_model(
        "RF (optimized)", rf_pipe,
        X_fit, X_test_fit, y_train, y_test,
    )
    plot_rf_optimization(rf_search, X_fit, y_train, rf_search.best_params_)
    plot_feature_importance(
        rf_model, feature_names,
        title="RF Feature Importance", importance_type="sklearn",
    )

    # ── 4. XGBoost ────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 4 - XGBOOST")
    print("="*60)
    xgb_pipe, study, optimal_n = train_xgboost(X_fit, y_train, n_trials=80)
    xgb_model = xgb_pipe.named_steps["model"]
    xgb_results = evaluate_model(
        f"XGB (n={optimal_n})", xgb_pipe,
        X_fit, X_test_fit, y_train, y_test,
    )
    plot_optuna_results(study)
    plot_feature_importance(
        xgb_model, feature_names,
        title="XGB Feature Importance", importance_type="xgb_gain",
    )

    # ── 5. Comparison & visualizations ────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 5 - COMPARISON & PLOTS")
    print("="*60)
    all_results = {
        f"LR (C={best_C})"   : lr_results,
        "RF (optimized)"     : rf_results,
        f"XGB (n={optimal_n})": xgb_results,
    }

    plot_confusion_matrices(all_results, y_test)
    plot_roc_curves(all_results, y_test)
    plot_learning_curves(
        {k: v["model"] for k, v in all_results.items()},
        X_fit, y_train,
    )
    plot_generalization_summary(all_results, X_fit, y_train, y_test)
    print_comparison_table(all_results, y_test)

    print("\n[OK] All done. Outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
