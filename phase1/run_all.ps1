# Reproduce every Phase 1 result from scratch (Windows PowerShell). Run from the phase1 folder.
# Downloads stream ~25 GB in total but keep only ~150 MB of per-minute summaries on disk.
$ErrorActionPreference = "Stop"

python -m pip install -r requirements.txt

# 1. Data
python -m src.data.stanford_basis --workers 4          # 48 Basis watch files -> data/processed/stanford_basis
python -m src.data.big_ideas download --parts 8        # 5.0 GB zip -> data/raw/big_ideas.zip
python -m src.data.big_ideas process --workers 4       # -> data/processed/big_ideas (zip deleted afterwards)

# 2. Experiments (tables -> results/tables, figures -> results/figures)
python -m src.experiments.e0_describe_bigideas
python -m src.experiments.e1_resting_hr
python -m src.experiments.e2_lab_prediction --n-boot 200
python -m src.experiments.e3_time_windows --n-boot 100
python -m src.experiments.e4_personalized
python -m src.experiments.e5_cca --n-boot 100

# 3. Report assets (LaTeX tables + figures copied into report/)
python -m src.make_report_assets
