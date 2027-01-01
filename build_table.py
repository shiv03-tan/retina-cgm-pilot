"""Step 1. One row per participant: clinical variables + CGM outcomes (CPU only).

python build_table.py --root /data/aireadi --out work
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

# name -> measurement_source_value prefix (matched case-insensitively)
CORE = {
    "hba1c": "hba1c", "bmi": "bmi", "whr": "waist to hip ratio",
    "sbp": "systolic", "dbp": "diastolic", "heart_rate": "heart rate",
    "total_chol": "total cholesterol", "triglycerides": "triglycerides",
    "hdl": "hdl cholesterol", "ldl": "ldl cholesterol",
    "creatinine": "creatinine", "urine_albumin": "urine albumin",
    "urine_creatinine": "urine creatinine",
}
EXTENDED = {"lab_glucose": "glucose", "c_peptide": "c-peptide", "lab_insulin": "insulin"}


def pid(x):
    s = str(x).strip().replace("AIREADI-", "")
    return s[:-2] if s.endswith(".0") else s


def read_cgm(path):
    """Return a mg/dL series indexed by time. Dexcom 'Low'/'High' become 39/401."""
    body = json.loads(Path(path).read_text())["body"]
    records = body.get("cgm", body) if isinstance(body, dict) else body
    if isinstance(records, dict):
        records = [records]
    t, v = [], []
    for r in records:
        g = r.get("blood_glucose") or {}
        raw = g.get("value")
        if isinstance(raw, str) and raw.strip().lower() in ("low", "high"):
            val = 39.0 if raw.strip().lower() == "low" else 401.0
        else:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if "mmol" in str(g.get("unit", "")).lower():
                val *= 18.016
        when = ((r.get("effective_time_frame") or {}).get("time_interval") or {}).get("start_date_time")
        if when is None or not np.isfinite(val):
            continue
        t.append(when); v.append(val)
    s = pd.Series(v, index=pd.to_datetime(t, utc=True, format="ISO8601"), dtype=float).sort_index()
    return s.groupby(s.index.floor("5min")).mean()


def cgm_metrics(args):
    person, path = args
    try:
        s = read_cgm(path)
    except Exception as e:
        return {"person_id": person, "cgm_error": f"{type(e).__name__}: {e}"}
    if len(s) < 2:
        return {"person_id": person, "cgm_error": "no readings"}
    return {
        "person_id": person, "cgm_days": len(s) / 288,
        "tir": 100 * s.between(70, 180).mean(), "tar": 100 * (s > 180).mean(),
        "tbr": 100 * (s < 70).mean(), "mean_glucose": s.mean(),
        "cv": 100 * s.std() / s.mean(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True); p.add_argument("--out", default="work")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)

    part = pd.read_csv(root / "participants.tsv", sep="\t", dtype={"person_id": str})
    need = {"person_id", "age", "study_group", "clinical_site"}
    if need - set(part):
        raise SystemExit(f"participants.tsv lacks {need - set(part)}; it has {list(part)}")
    part["person_id"] = part.person_id.map(pid)
    table = part[sorted(need)].set_index("person_id")

    m = pd.read_csv(root / "clinical_data/measurement.csv", dtype={"person_id": str}, low_memory=False)
    m["person_id"] = m.person_id.map(pid)
    name = m.measurement_source_value.astype(str)
    # Some releases write "code, label"; compare against the label only.
    label = name.str.split(",", n=1).str[-1].str.strip().str.lower()
    names = name.value_counts(); names.to_csv(out / "measurement_names.csv")
    report = []
    for col, prefix in {**CORE, **EXTENDED}.items():
        hit = label.str.match(rf"{prefix}(\s*\(|$)")
        vals = pd.to_numeric(m.loc[hit, "value_as_number"], errors="coerce")
        table[col] = vals.groupby(m.loc[hit, "person_id"]).mean()
        report.append((col, sorted(name[hit].unique()), int(table[col].notna().sum())))
    print("\nClinical variables (CHECK the matched names):")
    for col, src, n in report:
        print(f"  {col:17s} n={n:5d}  {src if src else '*** NOT FOUND, see measurement_names.csv ***'}")
    if table.hba1c.notna().sum() == 0:
        raise SystemExit("HbA1c not found. Fix the CORE mapping before going on.")

    man = pd.read_csv(root / "wearable_blood_glucose/manifest.tsv", sep="\t", dtype=str)
    col = next(c for c in man if "filepath" in c.lower())
    jobs = [(pid(r.person_id), root / str(getattr(r, col)).lstrip("/")) for r in man.itertuples()]
    with ProcessPoolExecutor(a.workers) as ex:
        cgm = pd.DataFrame(ex.map(cgm_metrics, jobs, chunksize=16))
    if "cgm_error" in cgm:
        bad = cgm[cgm.cgm_error.notna()]; bad.to_csv(out / "cgm_errors.csv", index=False)
        print(f"\nCGM files that failed: {len(bad)} (see cgm_errors.csv)")
        cgm = cgm[cgm.cgm_error.isna()].drop(columns="cgm_error")
    cgm = cgm.sort_values("cgm_days").drop_duplicates("person_id", keep="last").set_index("person_id")
    table = table.join(cgm); table.to_csv(out / "table.csv")
    print("\nCGM outcomes by study group (at least 7 days of readings):")
    print(table[table.cgm_days >= 7].groupby("study_group")[["tir", "cv", "mean_glucose"]]
          .agg(["count", "mean", "std"]).round(1).to_string())
    print(f"\nWrote {out/'table.csv'}: {len(table)} participants")


if __name__ == "__main__":
    main()
