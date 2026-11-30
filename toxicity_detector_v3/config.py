"""Shared constants. Edit here if you want to tweak behaviour."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"                 # every training run gets its own folder: runs/<run_name>/

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
DISPLAY = {
    "toxic": "Toxic",
    "severe_toxic": "Severe toxic",
    "obscene": "Obscene",
    "threat": "Threat",
    "insult": "Insult",
    "identity_hate": "Identity hate",
}
SEVERE_LABELS = ("severe_toxic", "threat", "identity_hate")   # any of these flagged => "Severe"

MODEL_NAME = "microsoft/deberta-v3-base"
DATA_CANDIDATES = [ROOT / "data" / "train.csv", ROOT / "data" / "train.csv.zip"]

MAX_LEN = 192            # tokens per window (training AND evaluation AND the app)
WINDOW_OVERLAP = 48      # overlap between windows of long comments
MAX_WINDOWS = 64         # safety cap per text
HEAD_DIM = 256           # BiGRU output size (128 per direction)
N_MIX_LAYERS = 4         # number of top encoder layers that are mixed together

# ---- UI / explanations ----
MAX_INPUT_CHARS = 10000
MAX_BATCH_ROWS = 5000
HL_MIN_PROB = 0.20       # highlight a category if prob >= min(this, its threshold)
HL_MIN_DROP = 0.60       # word must lower the category logit by at least this when removed
HL_MIN_REL = 0.35        # ... and by at least this fraction of the strongest word's drop
HL_MAX_WORDS = 200       # max words scored for highlighting
SENSITIVITY = {"Strict": 0.6, "Balanced": 1.0, "Lenient": 1.5}   # multiplies the tuned thresholds


def resolve_model_dir(arg=None, runs_dir=None) -> Path:
    """`arg` may be a model folder, a run name, or None (= runs/main, else the newest run)."""
    runs_dir = Path(runs_dir or RUNS_DIR)
    if arg:
        for cand in (Path(arg), Path(arg) / "best", runs_dir / str(arg) / "best"):
            if (cand / "model.pt").exists():
                return cand
        raise FileNotFoundError(f"No trained model found for '{arg}' (looked in it and in {runs_dir}).")
    main = runs_dir / "main" / "best"
    if (main / "model.pt").exists():
        return main
    found = [p.parent for p in runs_dir.glob("*/best/model.pt") if p.parent.parent.name != "smoke"]
    found = found or [p.parent for p in runs_dir.glob("*/best/model.pt")]
    if found:
        return max(found, key=lambda p: (p / "model.pt").stat().st_mtime)
    raise FileNotFoundError(f"No trained model in {runs_dir}. Run  python train.py  first.")
