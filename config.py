# ─────────────────────────────────────────────
#  config.py  —  all project-wide settings
# ─────────────────────────────────────────────

DATA_PATH   = "dataset/data.csv"   # update if your file lives elsewhere
SEP         = ";"
RANDOM_STATE = 42
TEST_SIZE    = 0.2

# Columns to winsorize (outlier capping)
COLS_TO_CAP = [
    "Age at enrollment",
    "Admission grade",
    "Previous qualification (grade)",
]

# High-cardinality columns → target encoding
HIGH_CARD_COLS = [
    "Mother's occupation",
    "Father's occupation",
    "Nacionality",
    "Course",
    "Application mode",
    "Previous qualification",
    "Marital status",
]

# Smoothing for target encoding (reduces overfitting / leakage)
TARGET_ENCODE_SMOOTHING = 10

# Columns to skip during StandardScaler (already bounded/binary)
SKIP_SCALING_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
    "Financial_Risk",
    "Approval_Rate_1sem",
    "Approval_Rate_2sem",
    "Risk_x_Approval",
    "Eval_to_Approved",
]

# Output paths
OUTPUT_DIR          = "outputs"
PROCESSED_DATA_PATH = "outputs/processed_data.xlsx"
