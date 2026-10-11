"""Shared project configuration.

Only variables available before an FEA run belong in ``INPUT_FEATURES``.
Keeping this list short makes accidental target leakage easier to detect.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "plainPipe_dataset_v4.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

INPUT_FEATURES = ("R", "spacing", "OD", "t_wall", "tension_mt")
TARGETS = ("peak_strain_pct", "peak_moment")

RANDOM_STATE = 42
TEST_SIZE = 0.20
