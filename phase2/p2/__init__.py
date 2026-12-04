"""Phase 2 code. It reuses the Phase 1 package (phase1/src) for data loading, features, models and metrics."""
import os
import sys
import warnings
from pathlib import Path

# scikit-learn's parallel workers repeat a harmless joblib notice millions of times; keep the console readable.
# PYTHONWARNINGS is inherited by the worker processes, the filter below covers this process.
_NOISE = "ignore:`sklearn.utils.parallel.delayed` should be used:UserWarning"
os.environ["PYTHONWARNINGS"] = ",".join(filter(None, [os.environ.get("PYTHONWARNINGS"), _NOISE]))
warnings.filterwarnings("ignore", message="`sklearn.utils.parallel.delayed` should be used", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]          # phase2/
PHASE1 = ROOT.parent / "phase1"
if str(PHASE1) not in sys.path:
    sys.path.insert(0, str(PHASE1))

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PAPER = ROOT / "paper"
for _p in (TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
