"""Stream the Intel Basis watch CSVs out of the remote Stanford tar and reduce them to per-minute summaries.

The public release (http://ipop-data.stanford.edu/wearable_data/Stanford_Wearables_data.tar, 20.4 GB) is the
watch-data source cited by Dunn et al. (2021). Each Basis CSV holds 1-second rows with columns
``time, hr, accel_magnitude, skin_temp``. Instead of downloading the whole tar, every CSV is fetched on its own
with an HTTP range request (offsets in ``stanford_tar_manifest.tsv``), reduced to one row per local-time minute,
written to Parquet, and the raw file is deleted. Peak disk use is roughly one raw CSV per worker (<= 1.1 GB).

Usage (from the ``phase1`` folder):
    python -m src.data.stanford_basis --workers 4
    python -m src.data.stanford_basis --only Basis_010 Basis_022 --keep-raw
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW, STANFORD_DIR, STANFORD_MANIFEST, STANFORD_TAR_URL

TAR_HEADER = 512
# Per-minute counts of seconds whose accel_magnitude exceeds each threshold (raw Basis units).
ACC_THRESHOLDS = (100, 300, 1000, 3000, 10000)
CHUNK_ROWS = 4_000_000


def load_manifest() -> pd.DataFrame:
    man = pd.read_csv(STANFORD_MANIFEST, sep="\t")
    man["file"] = man["name"].str.extract(r"(Basis_[0-9a-z]+)\.csv$", expand=False)
    return man


def file_to_id(stem: str) -> tuple[str, str]:
    """'Basis_02b' -> ('002', 'b'); 'Basis_022' -> ('022', '')."""
    m = re.match(r"Basis_(\d+)([a-z]?)$", stem)
    return f"{int(m.group(1)):03d}", m.group(2)


def download_member(offset: int, size: int, dest: Path, retries: int = 6) -> None:
    """Range-request one tar member; resumes a partially downloaded file instead of starting over."""
    start = offset + TAR_HEADER
    end = start + size - 1
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have == size:
            return
        if have > size:
            dest.unlink()
            have = 0
        cmd = ["curl", "-s", "-S", "-f", "--connect-timeout", "30", "-r", f"{start + have}-{end}", STANFORD_TAR_URL]
        with open(dest, "ab") as fh:
            res = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE)
        if res.returncode == 0 and dest.stat().st_size == size:
            return
        print(f"  retry {attempt} for {dest.name}: rc={res.returncode} {res.stderr.decode(errors='replace').strip()[:200]}",
              flush=True)
        time.sleep(10 * attempt)
    raise RuntimeError(f"download failed for {dest.name}")


def aggregate_minutes(csv_path: Path) -> pd.DataFrame:
    """Reduce a 1-second Basis CSV to per-minute sums/counts, chunk by chunk, then finalise."""
    partials = []
    reader = pd.read_csv(csv_path, header=0, names=["time", "hr", "acc", "temp"],
                         dtype={"time": str, "hr": "float32", "acc": "float32", "temp": "float32"},
                         chunksize=CHUNK_ROWS)
    for chunk in reader:
        # Local wall-clock minute (the paper reasons in local time, e.g. 07:00-09:00 clinic visits).
        key = chunk["time"].str.slice(0, 16)
        acc = chunk["acc"]
        frame = pd.DataFrame({
            "minute": key,
            "hr_sum": chunk["hr"], "hr_n": chunk["hr"].notna().astype("int32"),
            "hr_min": chunk["hr"], "hr_max": chunk["hr"],
            "acc_sum": acc, "acc_n": acc.notna().astype("int32"), "acc_max": acc,
            "temp_sum": chunk["temp"], "temp_n": chunk["temp"].notna().astype("int32"),
        })
        for t in ACC_THRESHOLDS:
            frame[f"acc_gt{t}"] = (acc > t).astype("int32")
        agg = {c: "sum" for c in frame.columns if c != "minute"}
        agg.update({"hr_min": "min", "hr_max": "max", "acc_max": "max"})
        partials.append(frame.groupby("minute", sort=False).agg(agg))
    combined = pd.concat(partials)
    agg = {c: "sum" for c in combined.columns}
    agg.update({"hr_min": "min", "hr_max": "max", "acc_max": "max"})
    m = combined.groupby(level=0).agg(agg).sort_index()

    out = pd.DataFrame(index=pd.to_datetime(m.index, format="%Y-%m-%d %H:%M"))
    out.index.name = "minute"
    with np.errstate(invalid="ignore", divide="ignore"):
        out["hr_mean"] = (m["hr_sum"] / m["hr_n"].replace(0, np.nan)).to_numpy("float32")
        out["acc_mean"] = (m["acc_sum"] / m["acc_n"].replace(0, np.nan)).to_numpy("float32")
        out["temp_mean"] = (m["temp_sum"] / m["temp_n"].replace(0, np.nan)).to_numpy("float32")
    out["hr_min"] = m["hr_min"].to_numpy("float32")
    out["hr_max"] = m["hr_max"].to_numpy("float32")
    out["acc_max"] = m["acc_max"].to_numpy("float32")
    for c in ["hr_n", "acc_n", "temp_n"] + [f"acc_gt{t}" for t in ACC_THRESHOLDS]:
        out[c] = m[c].to_numpy("int16")
    return out


def process_one(row: dict, keep_raw: bool) -> str:
    stem = row["file"]
    sid, suffix = file_to_id(stem)
    out_path = STANFORD_DIR / f"basis_{sid}{suffix}.parquet"
    if out_path.exists():
        return f"{stem}: already processed"
    raw_path = RAW / f"{stem}.csv"
    t0 = time.time()
    download_member(int(row["offset"]), int(row["size"]), raw_path)
    t1 = time.time()
    minutes = aggregate_minutes(raw_path)
    minutes.insert(0, "subject", sid)
    minutes.insert(1, "device_file", stem)
    tmp = out_path.with_suffix(".tmp")
    minutes.to_parquet(tmp)
    tmp.replace(out_path)
    if not keep_raw:
        raw_path.unlink(missing_ok=True)
    return (f"{stem}: {row['size']/1e6:.0f} MB downloaded in {t1-t0:.0f}s, "
            f"{len(minutes):,} minutes, aggregated in {time.time()-t1:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="process only these files, e.g. Basis_010")
    ap.add_argument("--keep-raw", action="store_true", help="keep the raw 1-second CSVs in data/raw")
    args = ap.parse_args()

    man = load_manifest()
    if args.only:
        man = man[man["file"].isin(args.only)]
    # Partially downloaded files first (resume), then largest first so the long downloads start early.
    man["partial"] = [(RAW / f"{f}.csv").exists() for f in man["file"]]
    rows = man.sort_values(["partial", "size"], ascending=False).to_dict("records")
    print(f"{len(rows)} files, {man['size'].sum()/1e9:.1f} GB to stream", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, r, args.keep_raw): r["file"] for r in rows}
        for fut in as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # keep going; report at the end
                failures.append(futs[fut])
                print(f"{futs[fut]}: FAILED {e}", flush=True)
    if failures:
        raise SystemExit(f"failed: {failures} (re-run the same command to resume)")
    print("done", flush=True)


if __name__ == "__main__":
    main()
