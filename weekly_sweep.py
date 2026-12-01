"""
weekly_sweep.py — Automated Monday Rubin/LSST discovery sweep.

Runs:
  1. ANTARES live LSST extragalactic seed refresh -> seeds/antares_lsst_seeds.csv
  2. rubin_survey_v3.py --seeds seeds/antares_lsst_seeds.csv --settings rubin --workers 4
  3. run_pipeline.py --mode rubin
  4. Lasair gravitational lens watchlists 1053 (LaStBeRu) & 1192 (Euclid DR1) check
  5. Windows desktop notification summarizing any new candidates or Lasair updates
"""

import argparse
import csv
import datetime
import math
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from notify_windows import send_windows_notification
from rubin_tap_adapter import fetch_objects_tap, get_tap_service

BASE_DIR = Path(__file__).resolve().parent
PYTHON_EXE = BASE_DIR / ".venv64" / "Scripts" / "python.exe"
SEEDS_FILE = BASE_DIR / "seeds" / "antares_lsst_seeds.csv"
SURVEY_DB = BASE_DIR / "outputs" / "survey_v3" / "survey_results.db"
VETTED_CSV = BASE_DIR / "outputs" / "vetted_survivors.csv"
LOG_FILE = BASE_DIR / "outputs" / "weekly_sweep.log"

KNOWN_BENCHMARKS = {"SDSS1029+2623", "SDSS1004+4112", "RXJ0921+4529"}


def _log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _count_candidates() -> int:
    if not SURVEY_DB.exists():
        return 0
    conn = sqlite3.connect(SURVEY_DB)
    try:
        cur = conn.execute("SELECT COUNT(*) FROM candidates")
        return int(cur.fetchone()[0])
    except Exception:
        return 0
    finally:
        conn.close()


def refresh_antares_seeds(max_seeds: int = 200) -> int:
    from antares_client.search import search

    query = {
        "query": {
            "bool": {
                "filter": [
                    {"exists": {"field": "properties.survey.lsst"}},
                    {"range": {"properties.num_mag_values": {"gte": 20}}},
                    {"term": {"tags": "extragalactic"}},
                ]
            }
        }
    }
    rows = []
    for locus in search(query):
        ndet = locus.properties.get("num_mag_values", 0)
        rows.append((locus.locus_id, locus.ra, locus.dec, ndet))
        if len(rows) >= max_seeds:
            break

    if rows:
        SEEDS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with SEEDS_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "ra", "dec", "ndet"])
            writer.writerows(rows)
    return len(rows)


def check_lasair_watchlists() -> dict[int, str]:
    results = {}
    for wid in (1053, 1192):
        url = f"https://lasair.lsst.ac.uk/watchlists/{wid}/"
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                m = re.findall(r"(\d+)\s*(?:objects|cones|matches|alerts)", r.text, re.I)
                results[wid] = m[0] if m else "OK"
            else:
                results[wid] = f"HTTP {r.status_code}"
        except Exception as exc:
            results[wid] = f"err: {exc}"
    return results


def _split_pair_ids(pair_id: str) -> tuple[str, str] | None:
    """Split '<idA>x<idB>' into (idA, idB) for ANTARES or numeric IDs."""
    m = re.match(r"^(ANT\w{16})x(ANT\w{16})$", pair_id)
    if m:
        return m.group(1), m.group(2)
    m = re.match(r"^(\d+)x(\d+)$", pair_id)
    if m:
        return m.group(1), m.group(2)
    if "xANT" in pair_id:
        left, right = pair_id.split("xANT", 1)
        return left, "ANT" + right
    return None


def _check_antares_and_dp2(
    id_a: str | None,
    id_b: str | None,
    ra: float,
    dec: float,
    lag_days: float,
) -> tuple[bool, str]:
    """Check Rule 4 (baseline/overlap) and Rules 1-3 (distinct dp2 Objects & DiaObjects, |dmag|<=3)."""
    pos_a, pos_b = (ra, dec), None
    ov_note = "no_split"

    if id_a and id_b and id_a.startswith("ANT") and id_b.startswith("ANT"):
        try:
            from antares_client.search import get_by_id
            la = get_by_id(id_a)
            lb = get_by_id(id_b)
            if la is None or lb is None:
                return False, "locus_not_found"
            pos_a = (float(la.ra), float(la.dec))
            pos_b = (float(lb.ra), float(lb.dec))
            pa, pb = la.properties or {}, lb.properties or {}
            a0, a1 = float(pa.get("oldest_alert_observation_time", 0)), float(pa.get("newest_alert_observation_time", 0))
            b0, b1 = float(pb.get("oldest_alert_observation_time", 0)), float(pb.get("newest_alert_observation_time", 0))
            span_a, span_b = a1 - a0, b1 - b0
            if min(span_a, span_b) < 60.0:
                return False, f"short_baseline({min(span_a, span_b):.1f}d)"
            ov_plus = min(a1, b1 + lag_days) - max(a0, b0 + lag_days)
            ov_minus = min(a1, b1 - lag_days) - max(a0, b0 - lag_days)
            overlap = max(ov_plus, ov_minus)
            if overlap < 45.0:
                return False, f"low_overlap({overlap:.1f}d)"
            ov_note = f"overlap={overlap:.1f}d"
        except Exception as exc:
            ov_note = f"antares_skip({exc})"

    try:
        service = get_tap_service()
        if pos_b is not None:
            # Query dp2.DiaObject and dp2.Object within 2" of each exact component
            def _nearest_obj(ra_c: float, dec_c: float):
                r_deg = 2.0 / 3600.0
                qd = f"SELECT diaObjectId, nDiaSources FROM dp2.DiaObject WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_c}, {dec_c}, {r_deg})) = 1 AND nDiaSources >= 5"
                qo = f"SELECT objectId, r_psfFlux FROM dp2.Object WHERE CONTAINS(POINT('ICRS', coord_ra, coord_dec), CIRCLE('ICRS', {ra_c}, {dec_c}, {r_deg})) = 1 AND r_psfFlux > 0"
                dias = list(service.search(qd, maxrec=5))
                objs = list(service.search(qo, maxrec=5))
                return dias, objs

            dias_a, objs_a = _nearest_obj(*pos_a)
            dias_b, objs_b = _nearest_obj(*pos_b)
            if not dias_a or not dias_b:
                return False, f"dp2_DiaObj_missing(A={len(dias_a)},B={len(dias_b)})"
            if {int(d["diaObjectId"]) for d in dias_a} == {int(d["diaObjectId"]) for d in dias_b}:
                return False, "same_dp2_DiaObject"
            if objs_a and objs_b:
                ids_oa = {int(o["objectId"]) for o in objs_a}
                ids_ob = {int(o["objectId"]) for o in objs_b}
                if ids_oa & ids_ob:
                    return False, "same_dp2_Object"
                mag_a = 31.4 - 2.5 * math.log10(float(objs_a[0]["r_psfFlux"]))
                mag_b = 31.4 - 2.5 * math.log10(float(objs_b[0]["r_psfFlux"]))
                dmag = abs(mag_a - mag_b)
                if dmag > 3.0:
                    return False, f"dmag={dmag:.2f}>3.0"
                return True, f"{ov_note}; dp2_ok(r={mag_a:.2f},{mag_b:.2f},dmag={dmag:.2f})"
            return True, f"{ov_note}; dp2_DiaObj_distinct"

        dias = fetch_objects_tap(ra, dec, radius_arcsec=35.0, min_nobs=5, max_results=10, schema="dp2")
        if len(dias) < 2:
            return False, f"dp2_DiaObj={len(dias)}<2"
        return True, f"{ov_note}; dp2_DiaObj={len(dias)}"
    except Exception as exc:
        return False, f"dp2_err({exc})"


def vet_candidates() -> list[dict]:
    """Deduplicate survey_results.db and apply all 4 automated lens-vetting rules."""
    if not SURVEY_DB.exists():
        return []
    conn = sqlite3.connect(SURVEY_DB)
    try:
        df = pd.read_sql("SELECT * FROM candidates ORDER BY score DESC", conn)
    finally:
        conn.close()

    # Deduplicate by 35" sky region, skipping known benchmarks
    unique_rows = []
    for _, row in df.iterrows():
        if row["anchor"] in KNOWN_BENCHMARKS:
            continue
        if any(
            np.hypot(
                (row["ra"] - s["ra"]) * np.cos(np.radians(s["dec"])) * 3600.0,
                (row["dec"] - s["dec"]) * 3600.0,
            ) < 35.0
            for s in unique_rows
        ):
            continue
        unique_rows.append(row)

    survivors = []
    for row in unique_rows:
        if float(row["sep"]) < 0.7:
            continue
        if int(row["rungs"]) < 4:
            continue

        ids = _split_pair_ids(str(row["pair_id"]))
        id_a, id_b = ids if ids is not None else (None, None)
        ok, notes = _check_antares_and_dp2(id_a, id_b, float(row["ra"]), float(row["dec"]), float(row["lag_days"]))
        if not ok:
            _log(f"  Rejected {row['anchor']}: {notes}")
            continue

        survivors.append({
            "anchor": row["anchor"],
            "pair_id": row["pair_id"],
            "ra": round(float(row["ra"]), 5),
            "dec": round(float(row["dec"]), 5),
            "sep": round(float(row["sep"]), 2),
            "lag_days": round(float(row["lag_days"]), 1),
            "score": round(float(row["score"]), 3),
            "rungs": int(row["rungs"]),
            "notes": notes,
        })

    if survivors:
        pd.DataFrame(survivors).to_csv(VETTED_CSV, index=False)
    elif VETTED_CSV.exists():
        VETTED_CSV.unlink()
    return survivors


def main() -> int:
    parser = argparse.ArgumentParser(description="Weekly Rubin/LSST automated sweep & vetting.")
    parser.add_argument("--vet-only", action="store_true", help="Only run the 4-rule vetting on existing survey_results.db")
    args = parser.parse_args()

    _log("=== Weekly Rubin/LSST Sweep Started ===")
    before_count = _count_candidates()

    if not args.vet_only:
        try:
            n_seeds = refresh_antares_seeds()
            _log(f"ANTARES seeds refreshed: {n_seeds} loci")
        except Exception as exc:
            _log(f"ANTARES seed refresh failed (continuing with existing seeds): {exc}")

        py = str(PYTHON_EXE if PYTHON_EXE.exists() else Path(sys.executable))

        for cmd in (
            [py, "rubin_survey_v3.py", "--seeds", "seeds/antares_lsst_seeds.csv", "--settings", "rubin", "--workers", "4"],
            [py, "run_pipeline.py", "--mode", "rubin", "--analysis-only"],
        ):
            _log(f"Running: {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True)
            if proc.returncode != 0:
                _log(f"Command failed ({proc.returncode}): {proc.stderr[-500:]}")

    lasair = check_lasair_watchlists()
    _log(f"Lasair watchlists: {lasair}")

    survivors = vet_candidates()
    after_count = _count_candidates()
    new_count = max(0, after_count - before_count)

    euclid_matches = lasair.get(1192, "0")
    has_euclid = euclid_matches.isdigit() and int(euclid_matches) > 0

    summary = (
        f"{len(survivors)} vetted survivor(s) (DB total={after_count}, +{new_count} raw). "
        f"Lasair 1053={lasair.get(1053)}, 1192={euclid_matches}."
    )
    _log(f"Sweep complete: {summary}")

    if survivors or has_euclid:
        send_windows_notification("Rubin LSST Candidate Alert", summary)
    else:
        _log("0 vetted survivors and 0 Euclid DR1 matches — desktop notification suppressed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
