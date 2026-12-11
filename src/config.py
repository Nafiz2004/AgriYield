
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATASET_DIR = ROOT / "datasets" / "raw"
CLEAN_DATASET_DIR = ROOT / "datasets" / "clean"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_DATASET_FILE = RAW_DATASET_DIR / "SPAS-Dataset-BD.csv"
