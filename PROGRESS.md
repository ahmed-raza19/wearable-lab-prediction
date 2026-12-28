# Phase 3 progress

| Step | Date | Commit | Check result | Open questions |
|---|---|---|---|---|
| 0.2 | 2026-12-28 | b3f3463 | Cloned (PC + VM), branch phase3, PLAN.md pushed; VM Python 3.12.3, 142 GB free, RAM 7.8 GiB; physionet.org and physionet-open.s3.amazonaws.com reachable (200). PC Python 3.13.7, so steps run on the VM. | none |
| 0.3 | 2026-12-28 | — | venv created; pip freeze matches phase2/requirements.txt (numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pytest 9.2.0) | none |
| 0.4 | 2026-12-28 | — | `python -m pytest -q tests` in phase2: 11 passed in 154.94s | none |
| 0.5 | 2026-12-28 | this commit | PROGRESS.md created | none |
| 1.1 | 2026-12-28 | — | CGMacros downloaded (626M, no checksum errors), built; `p2.datasets.cgmacros()` table (439, 96) | none |
| 1.2 | 2026-12-28 | — | BIG IDEAs zip downloaded in 2224s (8/8 parts), processed; `p2.datasets.bigideas()` table (76, 173) | none |
| 1.3 | 2026-12-28 | this commit | CGMacros 45 people; eligible GLU 36, MEAN24 42, SD24 42 (matches plan). BIG IDEAs 12 people; eligible GLU 7, MEAN24 11, SD24 11 | STOP |
| 2.1 | 2026-12-28 | this commit | RELATED_WORK.md: 10 entries, all links open; no prior study tests early vs spaced vs late at fixed k | STOP |
| 2.2 | 2026-12-28 | this commit | PROTOCOL.md = PLAN.md section 2 exactly + limitations; tag protocol-v1 pushed | STOP |
| 3.1 | 2026-12-28 | pending | .gitignore !phase3/results/*.log; p3/schedules.py; early-only run OK | none |
| 3.2 | 2026-12-28 | pending | Regression vs phase2 Shrunk mean: CGMacros k=1,2,3,5 max diff 5.7e-14 (2196 rows); BIG IDEAs k=1,2 max diff 1.4e-14 (234 rows). Note: stale BIG IDEAs table cache from interrupted processing gave 12 people; cache rebuilt, 16 people, eligible GLU 9/MEAN24 14/SD24 14 (corrects 1.3 counts) | none |
| 3.3 | 2026-12-28 | pending | p3/weighting.py; h=inf vs unweighted k=5 max diff 0.0 | none |
| 3.4 | 2026-12-28 | pending | tests/test_p3.py (a)-(g): 8 passed; phase2 tests: 11 passed | none |
| 3.5 | 2026-12-28 | pending | p3/evaluate.py; hand-made unit test passed (in test_p3.py) | none |
| 4.1 | 2026-12-28 | pending | Run twice, identical hashes; same n_test all schedules; predictions 6624 rows | none |
| 4.2 | 2026-12-28 | pending | H1-H4 table in phase3/results/comparisons.csv | STOP |
| 5.1 | 2026-12-28 | pending | p3/figures.py run: schedule_diagram.png 61264 B, rmse_by_schedule.png 149081 B, h1_h2_differences.png 80033 B | none |
| 5.2 | 2026-12-28 | pending | phase3/README.md: question, design, results from CSVs, limitations, exact commands | none |
| 5.3 | 2026-12-28 | pending | p3/export_demo.py + demo/index.html 22811 B, self-contained, no external links, aggregate only | none |
| 5.4 | 2026-12-28 | pending | report/main.tex IEEEtran (report/preprint wording); no LaTeX compiler on VM, .tex only, page count unverified | none |
| 6.1 | 2026-12-28 | pending | Root README Phase 3 row + section with plan's exact line | none |
| 6.2 | 2026-12-28 | pending | Root README licence note: MIT code only; CGMacros CC BY-NC-SA 4.0; BIG IDEAs ODC-By 1.0 | none |
| 6.3 | 2026-12-28 | — | Skipped: needs Ahmed's confirmation | Ahmed confirm |
| 6.4 | 2026-12-28 | pending | Fresh clone of committed phase3 (763bce2) lacks steps 3-5 files (uncommitted); results CSV sha256 match run.log exactly; phase3 tests 8 passed; history scan: no data/token/secret files (only src/data code). Full rerun needs dataset downloads (not in repo) | commit then re-clone |
