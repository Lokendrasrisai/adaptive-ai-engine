from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

USERS_PATH = OUTPUTS_DIR / "users.csv"
ITEMS_PATH = OUTPUTS_DIR / "items.csv"
INTERACTIONS_PATH = OUTPUTS_DIR / "interactions.csv"
RECOMMENDATIONS_PATH = OUTPUTS_DIR / "recommendations.csv"
SHIFT_PATH = OUTPUTS_DIR / "behavior_shift_summary.json"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.txt"
MODEL_PATH = MODELS_DIR / "profile_artifacts.joblib"

RANDOM_STATE = 42
N_USERS = 30
N_ITEMS = 120
TOP_K = 8
