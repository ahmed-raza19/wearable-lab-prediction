"""Download the PhysioNet BIG IDEAs glycemic/wearable dataset and reduce it to per-minute summaries.

Dataset: BIG IDEAs Lab Glycemic Variability and Wearable Device Data (Bent et al., PhysioNet, ODC-By 1.0).
16 participants, 8-10 days each, Empatica E4 wristband (HR 1 Hz, EDA 4 Hz, skin temperature 4 Hz,
3-axis accelerometer 32 Hz) and Dexcom G6 interstitial glucose every 5 minutes, plus food logs and HbA1c.

Steps
1. ``download``: fetch the 5.0 GB zip (v1.1.2, PhysioNet's AWS open-data mirror) with parallel range requests.
2. ``process``: verify checksums, confirm the used files are identical to v1.1.3 on physionet.org, then stream
   each participant's HR, EDA, TEMP, ACC, Dexcom and food-log CSV straight out of the zip (BVP and IBI are not
   used) and write per-minute Parquet files. The zip is deleted afterwards unless ``--keep-zip`` is given.

Usage (from the ``phase1`` folder):
    python -m src.data.big_ideas download --parts 8
    python -m src.data.big_ideas process --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from ..config import BIGIDEAS_DIR, BIGIDEAS_SHA256_113_URL, BIGIDEAS_ZIP_SIZE, BIGIDEAS_ZIP_URL, RAW

ZIP_PATH = RAW / "big_ideas.zip"
FS_ACC = 32.0
ACC_CHUNK = 32 * 3600 * 6  # six hours of 32 Hz samples per chunk


# ----------------------------------------------------------------------------------------------- download
def _fetch_range(i: int, start: int, end: int, part: Path) -> Path:
    expected = end - start + 1
    for attempt in range(1, 8):
        have = part.stat().st_size if part.exists() else 0
        if have == expected:
            return part
        if have > expected:
            part.unlink()
            have = 0
        cmd = ["curl", "-s", "-S", "-f", "-L", "--connect-timeout", "30", "-r", f"{start + have}-{end}",
               BIGIDEAS_ZIP_URL]
        with open(part, "ab") as fh:
            res = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, text=False)
        if res.returncode != 0:
            print(f"  part {i} attempt {attempt}: curl rc={res.returncode}", flush=True)
            time.sleep(5 * attempt)
    if part.stat().st_size != expected:
        raise RuntimeError(f"part {i} incomplete")
    return part


def download(parts: int) -> None:
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == BIGIDEAS_ZIP_SIZE:
        print("zip already present")
        return
    bounds = np.linspace(0, BIGIDEAS_ZIP_SIZE, parts + 1).astype(np.int64)
    part_files = [RAW / f"big_ideas.part{i:02d}" for i in range(parts)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=parts) as ex:
        futs = [ex.submit(_fetch_range, i, int(bounds[i]), int(bounds[i + 1]) - 1, part_files[i])
                for i in range(parts)]
        for n, f in enumerate(as_completed(futs), 1):
            f.result()
            print(f"  {n}/{parts} parts done ({time.time()-t0:.0f}s)", flush=True)
    # Concatenate, deleting each part as soon as it is appended (keeps peak disk ~ 1 zip).
    with open(ZIP_PATH, "wb") as out:
        for p in part_files:
            with open(p, "rb") as fh:
                while buf := fh.read(16 << 20):
                    out.write(buf)
            p.unlink()
    assert ZIP_PATH.stat().st_size == BIGIDEAS_ZIP_SIZE, "zip size mismatch"
    print(f"zip downloaded in {time.time()-t0:.0f}s")


# ------------------------------------------------------------------------------------------------ helpers
def _members(zf: zipfile.ZipFile) -> dict:
    found: dict = {"participants": {}}
    for name in zf.namelist():
        m = re.search(r"/(\d{3})/(ACC|BVP|Dexcom|EDA|HR|IBI|TEMP)_\d{3}\.csv$", name)
        if m:
            found["participants"].setdefault(m.group(1), {})[m.group(2)] = name
            continue
        m = re.search(r"/(\d{3})/Food_Log_\d{3}\.csv$", name)
        if m:
            found["participants"].setdefault(m.group(1), {})["Food"] = name
        elif name.endswith("Demographics.csv"):
            found["demographics"] = name
        elif name.endswith("SHA256SUMS.txt"):
            found["sha"] = name
    return found


def _minute_key(ts: pd.Series) -> pd.Series:
    """Local wall-clock minute as 'YYYY-MM-DD HH:MM'. Fast path for ISO strings, parser otherwise."""
    ts = ts.astype(str).str.strip()
    first = ts.iloc[0]
    if re.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", first):
        return ts.str.slice(0, 16).str.replace("T", " ", regex=False)
    parsed = pd.to_datetime(ts, format="mixed")
    return parsed.dt.strftime("%Y-%m-%d %H:%M")


def _read_signal(zf: zipfile.ZipFile, member: str, value_cols: list[str], chunksize: int | None = None):
    with zf.open(member) as fh:
        reader = pd.read_csv(fh, header=0, names=["datetime"] + value_cols, dtype={"datetime": str},
                             chunksize=chunksize, encoding="utf-8-sig", skipinitialspace=True)
        if chunksize is None:
            yield reader
        else:
            yield from reader


def _per_minute_simple(zf, member: str, col: str, extra_stats=False) -> pd.DataFrame:
    parts = []
    for chunk in _read_signal(zf, member, [col], chunksize=2_000_000):
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("float32")
        chunk["minute"] = _minute_key(chunk["datetime"])
        g = chunk.groupby("minute")[col]
        agg = pd.DataFrame({"sum": g.sum(), "n": g.count(), "min": g.min(), "max": g.max(),
                            "sumsq": chunk.assign(sq=chunk[col].astype("float64") ** 2).groupby("minute")["sq"].sum()})
        parts.append(agg)
    a = pd.concat(parts).groupby(level=0).agg({"sum": "sum", "n": "sum", "min": "min", "max": "max", "sumsq": "sum"})
    out = pd.DataFrame(index=a.index)
    n = a["n"].replace(0, np.nan)
    out[f"{col}_mean"] = a["sum"] / n
    if extra_stats:
        var = (a["sumsq"] / n - (a["sum"] / n) ** 2).clip(lower=0)
        out[f"{col}_sd"] = np.sqrt(var)
        out[f"{col}_min"] = a["min"]
        out[f"{col}_max"] = a["max"]
    out[f"{col}_n"] = a["n"]
    return out


def _acc_per_minute(zf, member: str) -> pd.DataFrame:
    """ENMO, movement variability and a step proxy from 32 Hz wrist acceleration (units of 1/64 g).

    Step proxy: band-pass 0.5-3 Hz the vector magnitude, count peaks > 0.1 g at least 0.25 s apart, and keep
    only peaks inside 5-s windows that contain >= 4 peaks (sustained rhythmic movement such as walking).
    """
    sos = butter(4, [0.5, 3.0], btype="bandpass", fs=FS_ACC, output="sos")
    parts = []
    for chunk in _read_signal(zf, member, ["x", "y", "z"], chunksize=ACC_CHUNK):
        xyz = chunk[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").to_numpy("float32") / 64.0
        ok = ~np.isnan(xyz).any(axis=1)
        chunk = chunk.loc[ok]
        xyz = xyz[ok]
        if len(chunk) < 64:
            continue
        mag = np.sqrt((xyz ** 2).sum(axis=1))
        minute = _minute_key(chunk["datetime"]).to_numpy()
        filt = sosfiltfilt(sos, mag)
        peaks, _ = find_peaks(filt, height=0.1, distance=8)
        step = np.zeros(len(mag), dtype="int32")
        if len(peaks):
            win = peaks // int(5 * FS_ACC)
            counts = pd.Series(win).map(pd.Series(win).value_counts())
            keep = peaks[counts.to_numpy() >= 4]
            step[keep] = 1
        df = pd.DataFrame({"minute": minute, "enmo": np.maximum(mag - 1.0, 0.0), "mag": mag,
                           "mag_sq": mag.astype("float64") ** 2, "steps": step})
        g = df.groupby("minute")
        parts.append(pd.DataFrame({"enmo_sum": g["enmo"].sum(), "mag_sum": g["mag"].sum(),
                                   "mag_sq": g["mag_sq"].sum(), "steps": g["steps"].sum(),
                                   "acc_n": g["enmo"].count()}))
    a = pd.concat(parts).groupby(level=0).sum()
    n = a["acc_n"].replace(0, np.nan)
    out = pd.DataFrame(index=a.index)
    out["enmo_mean"] = a["enmo_sum"] / n
    out["mag_sd"] = np.sqrt((a["mag_sq"] / n - (a["mag_sum"] / n) ** 2).clip(lower=0))
    out["steps"] = a["steps"]
    out["acc_n"] = a["acc_n"]
    return out


def _glucose(zf, member: str) -> pd.DataFrame:
    with zf.open(member) as fh:
        d = pd.read_csv(fh, encoding="utf-8-sig")
    tcol = [c for c in d.columns if c.startswith("Timestamp")][0]
    gcol = [c for c in d.columns if c.startswith("Glucose Value")][0]
    d = d[d["Event Type"].astype(str).str.upper() == "EGV"].copy()
    val = d[gcol].astype(str).str.strip().replace({"Low": "40", "High": "400", "LOW": "40", "HIGH": "400"})
    out = pd.DataFrame({"time": pd.to_datetime(d[tcol], format="mixed"),
                        "glucose": pd.to_numeric(val, errors="coerce")})
    return out.dropna().sort_values("time").reset_index(drop=True)


def process_participant(pid: str, files: dict, zip_path: str) -> str:
    out_min = BIGIDEAS_DIR / f"minute_{pid}.parquet"
    if out_min.exists():
        return f"{pid}: already processed"
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        hr = _per_minute_simple(zf, files["HR"], "hr", extra_stats=True)
        eda = _per_minute_simple(zf, files["EDA"], "eda", extra_stats=True)
        temp = _per_minute_simple(zf, files["TEMP"], "temp")
        acc = _acc_per_minute(zf, files["ACC"])
        glu = _glucose(zf, files["Dexcom"])
        food = None
        if "Food" in files:
            with zf.open(files["Food"]) as fh:
                food = pd.read_csv(fh, encoding="utf-8-sig", header=None, dtype=str)  # some logs lack a header
    m = hr.join([eda, temp, acc], how="outer")
    m.index = pd.to_datetime(m.index, format="%Y-%m-%d %H:%M")
    m.index.name = "minute"
    m = m.sort_index().astype("float32")
    m.insert(0, "subject", pid)
    m.to_parquet(out_min)
    glu.assign(subject=pid).to_parquet(BIGIDEAS_DIR / f"glucose_{pid}.parquet")
    if food is not None:
        food.assign(subject=pid).to_csv(BIGIDEAS_DIR / f"food_{pid}.csv", index=False)
    return (f"{pid}: {len(m):,} minutes ({m.index.min()} -> {m.index.max()}), "
            f"{len(glu):,} glucose readings, {time.time()-t0:.0f}s")


def verify_checksums(zf: zipfile.ZipFile, sha_member: str, members: list[str]) -> None:
    with zf.open(sha_member) as fh:
        lines = fh.read().decode().splitlines()
    sums = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in lines if ln.strip()}
    for mem in members:
        rel = mem.split("/", 1)[1]
        if rel not in sums:
            continue
        h = hashlib.sha256()
        with zf.open(mem) as fh:
            while buf := fh.read(16 << 20):
                h.update(buf)
        status = "ok" if h.hexdigest() == sums[rel] else "MISMATCH"
        print(f"  sha256 {rel}: {status}")
        if status != "ok":
            raise SystemExit(f"checksum mismatch for {rel}")


def compare_with_113(zf: zipfile.ZipFile, sha_member: str) -> None:
    """Check that every file we use has the same published SHA-256 in the mirror (v1.1.2) and in v1.1.3."""
    with zf.open(sha_member) as fh:
        ours = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in fh.read().decode().splitlines() if ln.strip()}
    res = subprocess.run(["curl", "-s", "-f", "-L", "-m", "120", BIGIDEAS_SHA256_113_URL],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print("  could not fetch the v1.1.3 checksum list; skipping version comparison")
        return
    v113 = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in res.stdout.splitlines() if ln.strip()}
    used = [k for k in ours if re.search(r"(ACC|Dexcom|EDA|HR|TEMP|Food_Log)_\d{3}\.csv$|Demographics\.csv$", k)]
    rows = [{"file": k, "sha256_mirror": ours[k], "sha256_v113": v113.get(k), "identical": ours[k] == v113.get(k)}
            for k in sorted(used)]
    tab = pd.DataFrame(rows)
    tab.to_csv(BIGIDEAS_DIR / "version_check_vs_1.1.3.csv", index=False)
    print(f"  {tab['identical'].sum()}/{len(tab)} used files identical to v1.1.3")
    only_113 = sorted(set(v113) - set(ours))
    if only_113:
        print(f"  files only in v1.1.3: {only_113}")


def update_food_logs_113() -> None:
    """Replace food logs that changed in v1.1.3 with the v1.1.3 files from physionet.org (checksum-verified)."""
    path = BIGIDEAS_DIR / "version_check_vs_1.1.3.csv"
    if not path.exists():
        return
    tab = pd.read_csv(path)
    for _, r in tab[~tab["identical"] & tab["file"].str.contains("Food_Log")].iterrows():
        pid = r["file"].split("/")[0]
        url = BIGIDEAS_SHA256_113_URL.replace("SHA256SUMS.txt", r["file"])
        res = subprocess.run(["curl", "-s", "-f", "-L", "-m", "120", url], capture_output=True)
        digest = hashlib.sha256(res.stdout).hexdigest()
        if res.returncode != 0 or digest != r["sha256_v113"]:
            raise SystemExit(f"could not fetch a verified v1.1.3 copy of {r['file']}")
        from io import BytesIO
        food = pd.read_csv(BytesIO(res.stdout), encoding="utf-8-sig", header=None, dtype=str)
        food.assign(subject=pid).to_csv(BIGIDEAS_DIR / f"food_{pid}.csv", index=False)
        print(f"  {r['file']}: replaced with v1.1.3 (sha256 ok)")


def process(workers: int, keep_zip: bool) -> None:
    with zipfile.ZipFile(ZIP_PATH) as zf:
        mem = _members(zf)
        if "sha" in mem:  # verify the small files fully; the large ones are covered by the zip CRC
            small = [mem["demographics"]] + [f["Dexcom"] for f in mem["participants"].values()]
            verify_checksums(zf, mem["sha"], small)
            compare_with_113(zf, mem["sha"])
        with zf.open(mem["demographics"]) as fh:
            demo = pd.read_csv(fh, encoding="utf-8-sig")
    demo.to_csv(BIGIDEAS_DIR / "demographics.csv", index=False)
    print(f"{len(mem['participants'])} participants", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_participant, pid, files, str(ZIP_PATH)): pid
                for pid, files in sorted(mem["participants"].items())}
        for fut in as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as e:
                failures.append(futs[fut])
                print(f"{futs[fut]}: FAILED {type(e).__name__}: {e}", flush=True)
    if failures:
        raise SystemExit(f"failed participants: {failures}")
    update_food_logs_113()
    if not keep_zip:
        ZIP_PATH.unlink()
        print("zip deleted (use --keep-zip to keep it)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--parts", type=int, default=8)
    p = sub.add_parser("process")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep-zip", action="store_true")
    sub.add_parser("update-food", help="replace food logs that changed in v1.1.3 (run after process)")
    args = ap.parse_args()
    if args.cmd == "download":
        download(args.parts)
    elif args.cmd == "update-food":
        update_food_logs_113()
    else:
        process(args.workers, args.keep_zip)


if __name__ == "__main__":
    main()
