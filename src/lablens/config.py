
from pathlib import Path


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Main data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"
MANIFEST_DIR = DATA_DIR / "manifests"
EVAL_DIR = DATA_DIR / "eval"

# External documents
EXTERNAL_DIR = RAW_DIR / "external"
FDA_DIR = EXTERNAL_DIR / "fda"

# Synthetic documents
SYNTHETIC_DIR = RAW_DIR / "synthetic"
NOVACELL_DIR = SYNTHETIC_DIR / "novacell"
HELIXPOINT_DIR = SYNTHETIC_DIR / "helixpoint"

# Data files
SOURCE_MANIFEST_PATH = MANIFEST_DIR / "sources.jsonl"
DATABASE_PATH = INDEX_DIR / "lablens.db"
QDRANT_PATH = INDEX_DIR / "qdrant"

# Evaluation files
DEVELOPMENT_EVAL_PATH = EVAL_DIR / "development.jsonl"
HOLDOUT_EVAL_PATH = EVAL_DIR / "holdout.jsonl"
