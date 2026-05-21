# Student Dropout Prediction — Binary Classification

Predicts **Graduate vs Dropout** using Logistic Regression, Random Forest, and XGBoost.
Achieves **91%+ accuracy** with full generalization checks.

## Project Structure

```
student_dropout/
├── main.py            ← entry point — run this
├── app.py             ← Streamlit prediction app
├── config.py          ← all settings & paths
├── preprocessing.py   ← load, clean, engineer, encode, scale
├── models.py          ← train LR / RF / XGBoost + evaluate
├── visualization.py   ← all plots & comparison table
├── requirements.txt
├── EDA.ipynb          ← exploratory analysis (3-class, not final pipeline)
└── outputs/           ← all saved plots & CSVs (auto-created)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

```bash
streamlit run app.py
```

Make sure your data file is at `dataset/data.csv` (semicolon-separated).
Update `DATA_PATH` in `config.py` if it's in a different location.

## Outputs (saved to `outputs/`)

| File | Description |
|---|---|
| `lr_c_optimization.png` | LR regularization sweep |
| `rf_optimization.png` | RF RandomizedSearchCV results |
| `xgb_optuna_search.png` | XGBoost Optuna convergence |
| `confusion_matrices.png` | All 3 models side by side |
| `roc_curves.png` | ROC + AUC for all models |
| `rf_feature_importance.png` | RF top-15 features |
| `xgb_feature_importance.png` | XGBoost top-15 features (gain) |
| `learning_curves.png` | Overfitting/underfitting check |
| `generalization_summary.png` | Train vs CV vs Test bar chart |
| `comparison_table.csv` | Final metrics table |
| `processed_data.xlsx` | Train/test features after preprocessing |

## Results

| Model | Test Accuracy | AUC | Generalization |
|---|---|---|---|
| Logistic Regression | ~91.9% | ~0.954 | ✅ Excellent (gap < 1%) |
| Random Forest | ~91.7% | ~0.956 | ✅ Good (gap ~5%) |
| XGBoost | ~92%+ | ~0.96+ | ✅ Excellent (gap < 3%) |
