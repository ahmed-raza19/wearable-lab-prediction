#!/usr/bin/env bash
# Reproduce every Phase 1 result from scratch (Linux/macOS/Git Bash). Run from the phase1 folder.
set -euo pipefail
python -m pip install -r requirements.txt
python -m src.data.stanford_basis --workers 4
python -m src.data.big_ideas download --parts 8
python -m src.data.big_ideas process --workers 4
python -m src.experiments.e0_describe_bigideas
python -m src.experiments.e1_resting_hr
python -m src.experiments.e2_lab_prediction --n-boot 200
python -m src.experiments.e3_time_windows --n-boot 100
python -m src.experiments.e4_personalized
python -m src.experiments.e5_cca --n-boot 100
python -m src.make_report_assets
