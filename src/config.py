"""Configuration constants for the pitcher level classifier."""

from pathlib import Path
import os

# Project root directory
# resolve() makes this absolute so paths are correct regardless of the current
# working directory (e.g. when the notebook runs from notebooks/ via a relative
# sys.path entry, __file__ can be relative).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths - configurable via environment variable or default to relative path
OPENBIOMECHANICS_PATH = Path(
    os.environ.get(
        "OPENBIOMECHANICS_PATH",
        PROJECT_ROOT.parent / "openbiomechanics"
    )
)

# Source data files
POI_METRICS_PATH = OPENBIOMECHANICS_PATH / "baseball_pitching" / "data" / "poi" / "poi_metrics.csv"
METADATA_PATH = OPENBIOMECHANICS_PATH / "baseball_pitching" / "data" / "metadata.csv"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Ensure output directories exist
for dir_path in [MODELS_DIR, FIGURES_DIR, REPORTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42

# Cross-validation settings
CV_FOLDS = 5
TEST_SIZE = 0.2

# Target column configuration
TARGET_COLUMN = "playing_level"
ATHLETE_ID_COLUMN = "user"  # Athlete identifier in metadata.csv
SESSION_ID_COLUMN = "session"

# Binary target mapping
# Professional: milb
# Amateur: college, high_school, independent
PROFESSIONAL_LEVELS = ["milb"]
AMATEUR_LEVELS = ["college", "high_school", "independent"]

# Target encoding
TARGET_MAPPING = {
    "professional": 1,
    "amateur": 0
}

# Columns to exclude from features (ID columns, metadata)
EXCLUDE_COLUMNS = [
    "session",
    "session_pitch",
    "user",
    "pitch_type",
    "playing_level",
    "p_throws",
    "pitch_speed_mph",
]

# Feature groups (for interpretation)
# These are the main biomechanical metrics from poi_metrics.csv
KINEMATIC_FEATURES = [
    "hip_rotation_fp",
    "hip_rotation_mer",
    "hip_rotation_br",
    "torso_rotation_fp",
    "torso_rotation_mer",
    "torso_rotation_br",
    "torso_flexion_fp",
    "torso_flexion_mer",
    "torso_flexion_br",
    "torso_lateral_flexion_fp",
    "torso_lateral_flexion_mer",
    "torso_lateral_flexion_br",
    "pelvis_rotation_fp",
    "pelvis_rotation_mer",
    "pelvis_rotation_br",
    "pelvis_anterior_tilt_fp",
    "pelvis_anterior_tilt_mer",
    "pelvis_anterior_tilt_br",
    "pelvis_lateral_tilt_fp",
    "pelvis_lateral_tilt_mer",
    "pelvis_lateral_tilt_br",
    "shoulder_horizontal_abduction_fp",
    "shoulder_horizontal_abduction_mer",
    "shoulder_horizontal_abduction_br",
    "shoulder_abduction_fp",
    "shoulder_abduction_mer",
    "shoulder_abduction_br",
    "shoulder_external_rotation_fp",
    "shoulder_external_rotation_mer",
    "shoulder_external_rotation_br",
    "elbow_flexion_fp",
    "elbow_flexion_mer",
    "elbow_flexion_br",
    "lead_knee_flexion_fp",
    "lead_knee_flexion_mer",
    "lead_knee_flexion_br",
]

VELOCITY_FEATURES = [
    "hip_rotation_velocity_max",
    "torso_rotation_velocity_max",
    "pelvis_rotation_velocity_max",
    "shoulder_internal_rotation_velocity_max",
    "elbow_extension_velocity_max",
]

TIMING_FEATURES = [
    "time_fp_to_mer",
    "time_mer_to_br",
    "time_fp_to_br",
]
