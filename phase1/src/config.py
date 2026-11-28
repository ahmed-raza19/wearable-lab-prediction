"""Shared paths and constants for the Phase 1 reproduction."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
STANFORD_DIR = PROCESSED / "stanford_basis"
BIGIDEAS_DIR = PROCESSED / "big_ideas"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PAPER_REPORTED = ROOT / "paper_reported"

# Stanford iPOP wearables release (Li et al. 2017; cited as the watch-data source in Dunn et al. 2021)
STANFORD_TAR_URL = "http://ipop-data.stanford.edu/wearable_data/Stanford_Wearables_data.tar"
STANFORD_MANIFEST = Path(__file__).resolve().parent / "data" / "stanford_tar_manifest.tsv"

# PhysioNet BIG IDEAs Lab Glycemic Variability and Wearable Device Data (Bent et al.).
# Downloaded from PhysioNet's AWS open-data mirror (v1.1.2), which is much faster than physionet.org; its data
# files are checked against the v1.1.3 SHA-256 list (see src/data/big_ideas.py verify-113).
BIGIDEAS_VERSION = "1.1.2"
BIGIDEAS_ZIP_URL = "https://physionet-open.s3.amazonaws.com/big-ideas-glycemic-wearable/big-ideas-glycemic-wearable-1.1.2.zip"
BIGIDEAS_ZIP_SIZE = 5_015_249_922
BIGIDEAS_SHA256_113_URL = "https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/SHA256SUMS.txt"

SEED = 42
N_BOOTSTRAP = 1000

for _p in (RAW, STANFORD_DIR, BIGIDEAS_DIR, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
