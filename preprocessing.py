# ─────────────────────────────────────────────
#  preprocessing.py  —  load, clean, engineer,
#                        encode, scale
# ─────────────────────────────────────────────

import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    DATA_PATH, SEP, RANDOM_STATE, TEST_SIZE,
    COLS_TO_CAP, HIGH_CARD_COLS, SKIP_SCALING_COLS,
    TARGET_ENCODE_SMOOTHING, PROCESSED_DATA_PATH, OUTPUT_DIR,
)


# ── 1. Load ───────────────────────────────────────────────────────────────────

def load_data(path: str = DATA_PATH, sep: str = SEP) -> pd.DataFrame:
    df = pd.read_csv(path, sep=sep)
    df.columns = df.columns.str.strip()
    print(f"Full dataset loaded: {df.shape}")
    print(df["Target"].value_counts().to_string())
    return df


# ── 2. Filter to binary (Graduate vs Dropout) ────────────────────────────────

def filter_binary(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["Target"].isin(["Graduate", "Dropout"])].copy()
    print(f"\nBinary dataset (Enrolled removed): {df.shape}")
    print(df["Target"].value_counts().to_string())
    return df


# ── 3. Outlier capping (train-fitted bounds) ──────────────────────────────────

def fit_cap_bounds(df_train: pd.DataFrame, cols: list = COLS_TO_CAP) -> dict:
    """Compute IQR bounds from training data only."""
    bounds = {}
    for col in cols:
        if col not in df_train.columns:
            continue
        q1, q3 = df_train[col].quantile(0.25), df_train[col].quantile(0.75)
        iqr = q3 - q1
        bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return bounds


def apply_cap_bounds(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    df = df.copy()
    for col, (lower, upper) in bounds.items():
        if col not in df.columns:
            continue
        n = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  '{col}': {n} outliers capped")
    return df


def cap_outliers_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    cols: list = COLS_TO_CAP,
):
    """Fit caps on train, apply to train and test."""
    bounds = fit_cap_bounds(X_train, cols)
    print("Outlier capping (train-fitted bounds):")
    X_train = apply_cap_bounds(X_train, bounds)
    X_test = apply_cap_bounds(X_test, bounds)
    print("Outlier capping done.")
    return X_train, X_test, bounds


# Backward-compatible helper (single dataframe — prefer train/test split flow)
def cap_outliers(df: pd.DataFrame, cols: list = COLS_TO_CAP) -> pd.DataFrame:
    bounds = fit_cap_bounds(df, cols)
    print("Outlier capping:")
    return apply_cap_bounds(df, bounds)


# ── 4. Feature engineering ───────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Grade_Trend"] = (
        df["Curricular units 2nd sem (grade)"] - df["Curricular units 1st sem (grade)"]
    )
    df["Approval_Rate_1sem"] = (
        df["Curricular units 1st sem (approved)"]
        / df["Curricular units 1st sem (enrolled)"].replace(0, np.nan)
    ).fillna(0)
    df["Approval_Rate_2sem"] = (
        df["Curricular units 2nd sem (approved)"]
        / df["Curricular units 2nd sem (enrolled)"].replace(0, np.nan)
    ).fillna(0)
    df["Total_Approved"] = (
        df["Curricular units 1st sem (approved)"] + df["Curricular units 2nd sem (approved)"]
    )
    df["Avg_Grade"] = (
        df["Curricular units 1st sem (grade)"] + df["Curricular units 2nd sem (grade)"]
    ) / 2
    df["Financial_Risk"] = (
        (df["Debtor"] == 1) | (df["Tuition fees up to date"] == 0)
    ).astype(int)
    df["Total_Evaluations"] = (
        df["Curricular units 1st sem (evaluations)"]
        + df["Curricular units 2nd sem (evaluations)"]
    )
    df["Risk_x_Approval"] = df["Financial_Risk"] * df["Approval_Rate_2sem"]
    df["Grade_x_Approved"] = df["Avg_Grade"] * df["Total_Approved"]
    df["Eval_to_Approved"] = (
        df["Total_Approved"] / df["Total_Evaluations"].replace(0, np.nan)
    ).fillna(0)

    print(f"Feature engineering done. Shape: {df.shape}")
    return df


# ── 5. Encode target & split ─────────────────────────────────────────────────

def encode_and_split(df: pd.DataFrame):
    df = df.copy()
    df["Target"] = df["Target"].map({"Dropout": 0, "Graduate": 1})
    X = df.drop(columns=["Target"])
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


# ── 6. Target encoding (smoothed, fit on train only) ─────────────────────────

def _smoothed_target_means(y_train, categories, smoothing: float):
    global_mean = y_train.mean()
    stats = y_train.groupby(categories).agg(["mean", "count"])
    smooth = (
        stats["count"] * stats["mean"] + smoothing * global_mean
    ) / (stats["count"] + smoothing)
    return smooth, global_mean


def target_encode(
    X_train,
    X_test,
    y_train=None,
    cols: list = HIGH_CARD_COLS,
    smoothing: float = TARGET_ENCODE_SMOOTHING,
    maps: dict = None,
    verbose: bool = True,
):
    """Target-encode high-cardinality columns. Pass maps= to apply train-fitted maps."""
    X_train = X_train.copy()
    X_test = X_test.copy()
    if maps is None:
        maps = {}

    for col in cols:
        if col not in X_train.columns:
            continue
        if col not in maps:
            if y_train is None:
                raise ValueError("y_train is required when fitting target encoding maps")
            smooth, global_mean = _smoothed_target_means(y_train, X_train[col], smoothing)
            maps[col] = {"smooth": smooth, "global_mean": global_mean}

        m = maps[col]
        X_train[col + "_te"] = X_train[col].map(m["smooth"]).fillna(m["global_mean"])
        X_test[col + "_te"] = X_test[col].map(m["smooth"]).fillna(m["global_mean"])
        X_train.drop(columns=[col], inplace=True)
        X_test.drop(columns=[col], inplace=True)

    if verbose:
        print(f"Target encoding done. Shape: {X_train.shape}")
    return X_train, X_test, maps


# ── 7. Scaling (fit on train only) ───────────────────────────────────────────

def scale_features(X_train, X_test, skip_cols: list = SKIP_SCALING_COLS, scaler=None):
    cols_to_scale = [c for c in X_train.columns if c not in skip_cols]
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train[cols_to_scale])
    else:
        X_train_scaled = scaler.transform(X_train[cols_to_scale])

    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[cols_to_scale] = X_train_scaled
    X_test_s[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    print(f"Scaled {len(cols_to_scale)} columns, skipped {len(skip_cols)}")
    print(f"Final feature count: {X_train_s.shape[1]}")
    return X_train_s, X_test_s, scaler, cols_to_scale


# ── 8. Sklearn transformer (refit per CV fold) ────────────────────────────────

class FeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Target encoding + scaling; refit inside sklearn Pipeline for leak-free CV."""

    def __init__(
        self,
        high_card_cols=None,
        skip_scaling_cols=None,
        smoothing=TARGET_ENCODE_SMOOTHING,
    ):
        self.high_card_cols = high_card_cols or HIGH_CARD_COLS
        self.skip_scaling_cols = skip_scaling_cols or SKIP_SCALING_COLS
        self.smoothing = smoothing

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        X_enc, _, self.encode_maps_ = target_encode(
            X, X.copy(), y,
            cols=self.high_card_cols,
            smoothing=self.smoothing,
            verbose=False,
        )
        self.cols_to_scale_ = [c for c in X_enc.columns if c not in self.skip_scaling_cols]
        self.scaler_ = StandardScaler()
        self.scaler_.fit(X_enc[self.cols_to_scale_])
        self.feature_names_ = list(X_enc.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X_enc, _, _ = target_encode(
            X, X.copy(),
            cols=self.high_card_cols,
            smoothing=self.smoothing,
            maps=self.encode_maps_,
            verbose=False,
        )
        X_enc[self.cols_to_scale_] = self.scaler_.transform(X_enc[self.cols_to_scale_])
        return X_enc

    def scale_column_value(self, col: str, raw_value: float) -> float:
        """Scale a single raw feature value using the fitted scaler."""
        idx = self.cols_to_scale_.index(col)
        return (raw_value - self.scaler_.mean_[idx]) / self.scaler_.scale_[idx]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)


def save_processed_data(X_train_s, X_test_s, y_train, y_test, path: str = PROCESSED_DATA_PATH):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_out = X_train_s.copy()
    train_out["Target"] = y_train.values
    test_out = X_test_s.copy()
    test_out["Target"] = y_test.values
    pd.concat([train_out, test_out], axis=0).to_excel(path, index=False)
    print(f"Processed data saved -> {path}")


# ── Master pipeline ───────────────────────────────────────────────────────────

def run_preprocessing():
    """
    Returns:
        X_train_s, X_test_s: processed feature matrices
        y_train, y_test: labels
        preprocessor: fitted FeaturePreprocessor
        X_train_raw, X_test_raw: capped features before encode/scale (for CV pipelines)
    """
    df = load_data()
    df = filter_binary(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = encode_and_split(df)
    X_train, X_test, _ = cap_outliers_train_test(X_train, X_test)

    preprocessor = FeaturePreprocessor()
    preprocessor.fit(X_train, y_train)
    X_train_s = preprocessor.transform(X_train)
    X_test_s = preprocessor.transform(X_test)

    save_processed_data(X_train_s, X_test_s, y_train, y_test)
    return X_train_s, X_test_s, y_train, y_test, preprocessor, X_train, X_test


def build_prediction_sample(
    preprocessor: FeaturePreprocessor,
    X_train_s: pd.DataFrame,
    overrides: dict,
) -> pd.DataFrame:
    """
    Build one processed row for inference.
    Starts from training means; overrides raw or unscaled values correctly.
    """
    sample = pd.DataFrame([X_train_s.mean().to_dict()])
    for col, val in overrides.items():
        if col not in sample.columns:
            continue
        if col in preprocessor.cols_to_scale_:
            sample[col] = preprocessor.scale_column_value(col, val)
        else:
            sample[col] = val
    return sample
