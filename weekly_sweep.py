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
import os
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


# ══════════════════════════════════════════════════════════════════════════════
# VETTING RULES  (every rule fails closed: if it can't be checked, the pair is
# rejected with a reason, never silently passed)
# ══════════════════════════════════════════════════════════════════════════════
#
#   1. Geometry   0.7" ≤ component separation ≤ 5.0"   (galaxy-scale lenses;
#                 <0.7" = one source split by DIA, >5" = mostly unrelated pairs)
#   2. Variable   each component has its own dp2.DiaObject within 1",
#                 with ≥ 10 DIA detections, and the two are different objects
#   3. Distinct   each component has its own dp2.Object within 1"; |Δr| ≤ 3 mag
#   4. Time       both ANTARES baselines ≥ 60 d, overlap after shifting by the
#                 lag ≥ 90 d, and |lag| ≤ half the shorter baseline
#                 (longer lags can't be measured from these light curves and
#                 are where seasonal-gap aliases live)
#   5. Precision  lag_unc / |lag| ≤ 0.30. Synthetic tests (test_dp2_controls.py
#                 C3) show this — not the rung count — is what separates real
#                 lags from unrelated red-noise pairs on Rubin seasons.

SEP_MIN_AS      = 0.7
SEP_MAX_AS      = 5.0
MATCH_RADIUS_AS = 1.0
MIN_DIA_SOURCES = 10
MAX_DMAG        = 3.0
MIN_BASELINE_D  = 60.0
MIN_OVERLAP_D   = 90.0
MAX_LAG_FRAC    = 0.5
MAX_FRAC_LAG_UNC = 0.30


def _sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    return 3600.0 * math.hypot((ra1 - ra2) * math.cos(math.radians(0.5 * (dec1 + dec2))),
                               dec1 - dec2)


def _check_time_overlap(a0: float, a1: float, b0: float, b1: float,
                        lag_days: float) -> tuple[bool, str]:
    """Rule 4 from the two components' detection baselines (MJD)."""
    if not (a0 and a1 and b0 and b1):
        return False, "baseline_unknown"
    span = min(a1 - a0, b1 - b0)
    if span < MIN_BASELINE_D:
        return False, f"short_baseline({span:.0f}d)"
    lag = abs(lag_days)
    if lag > MAX_LAG_FRAC * span:
        return False, f"lag_too_long({lag:.0f}d > {MAX_LAG_FRAC:.1f}x{span:.0f}d baseline)"
    ov_plus  = min(a1, b1 + lag) - max(a0, b0 + lag)
    ov_minus = min(a1, b1 - lag) - max(a0, b0 - lag)
    overlap = max(ov_plus, ov_minus)
    if overlap < MIN_OVERLAP_D:
        return False, f"low_overlap({overlap:.0f}d)"
    return True, f"baseline={span:.0f}d overlap={overlap:.0f}d"


def _antares_baseline(locus) -> tuple[float, float]:
    p = locus.properties or {}
    return (float(p.get("oldest_alert_observation_time", 0) or 0),
            float(p.get("newest_alert_observation_time", 0) or 0))


def _dp2_baseline(service, dia_object_id: int) -> tuple[float, float]:
    q = ("SELECT MIN(midpointMjdTai) AS t0, MAX(midpointMjdTai) AS t1 FROM dp2.DiaSource "
         f"WHERE diaObjectId = {int(dia_object_id)}")
    rows = list(service.search(q))
    if not rows or rows[0]["t0"] is None:
        return 0.0, 0.0
    return float(rows[0]["t0"]), float(rows[0]["t1"])


def _nearest_dp2(service, ra_c: float, dec_c: float):
    """Nearest dp2.DiaObject and dp2.Object within MATCH_RADIUS_AS of (ra_c, dec_c)."""
    r_deg = MATCH_RADIUS_AS / 3600.0
    qd = ("SELECT diaObjectId, ra, dec, nDiaSources FROM dp2.DiaObject "
          f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_c}, {dec_c}, {r_deg})) = 1")
    qo = ("SELECT objectId, coord_ra, coord_dec, r_psfFlux FROM dp2.Object "
          f"WHERE CONTAINS(POINT('ICRS', coord_ra, coord_dec), CIRCLE('ICRS', {ra_c}, {dec_c}, {r_deg})) = 1")
    dias = list(service.search(qd, maxrec=20))
    objs = list(service.search(qo, maxrec=20))
    dia = min(dias, key=lambda d: _sep_arcsec(ra_c, dec_c, float(d["ra"]), float(d["dec"])), default=None)
    obj = min(objs, key=lambda o: _sep_arcsec(ra_c, dec_c, float(o["coord_ra"]), float(o["coord_dec"])), default=None)
    return dia, obj


def _check_dp2(service, pos_a, pos_b):
    """Rules 2 and 3 at the two exact component positions -> (ok, note, (diaIdA, diaIdB))."""
    dia_a, obj_a = _nearest_dp2(service, *pos_a)
    dia_b, obj_b = _nearest_dp2(service, *pos_b)
    if dia_a is None or dia_b is None:
        return False, f"dp2_DiaObj_missing(A={dia_a is not None},B={dia_b is not None})", None
    ids = (int(dia_a["diaObjectId"]), int(dia_b["diaObjectId"]))
    if ids[0] == ids[1]:
        return False, "same_dp2_DiaObject", ids
    n_a, n_b = int(dia_a["nDiaSources"]), int(dia_b["nDiaSources"])
    if min(n_a, n_b) < MIN_DIA_SOURCES:
        return False, f"few_DIA_detections(A={n_a},B={n_b})", ids
    if obj_a is None or obj_b is None:
        return False, f"dp2_Object_missing(A={obj_a is not None},B={obj_b is not None})", ids
    if int(obj_a["objectId"]) == int(obj_b["objectId"]):
        return False, "same_dp2_Object", ids
    fa, fb = obj_a["r_psfFlux"], obj_b["r_psfFlux"]
    if not (fa and fb and float(fa) > 0 and float(fb) > 0):
        return False, "dp2_r_flux_missing", ids
    mag_a = 31.4 - 2.5 * math.log10(float(fa))
    mag_b = 31.4 - 2.5 * math.log10(float(fb))
    dmag = abs(mag_a - mag_b)
    if dmag > MAX_DMAG:
        return False, f"dmag={dmag:.2f}>{MAX_DMAG}", ids
    return True, f"nDIA={n_a},{n_b} r={mag_a:.2f},{mag_b:.2f} dmag={dmag:.2f}", ids


def _component_positions(row, id_a, id_b):
    """
    (pos_a, pos_b, loci) for a candidate row. ANTARES loci give exact positions
    and baselines; otherwise use the stored (ra, dec) / (ra_b, dec_b).
    """
    if id_a and id_b and id_a.startswith("ANT") and id_b.startswith("ANT"):
        from antares_client.search import get_by_id
        la, lb = get_by_id(id_a), get_by_id(id_b)
        if la is None or lb is None:
            return None, None, None
        return (float(la.ra), float(la.dec)), (float(lb.ra), float(lb.dec)), (la, lb)
    ra_b, dec_b = row.get("ra_b"), row.get("dec_b")
    if ra_b is not None and dec_b is not None and pd.notna(ra_b) and pd.notna(dec_b):
        return (float(row["ra"]), float(row["dec"])), (float(ra_b), float(dec_b)), None
    return None, None, None


def vet_candidates() -> list[dict]:
    """Apply the 4 vetting rules to every candidate pair in survey_results.db."""
    if not SURVEY_DB.exists():
        return []
    conn = sqlite3.connect(SURVEY_DB)
    try:
        df = pd.read_sql("SELECT * FROM candidates ORDER BY score DESC", conn)
    finally:
        conn.close()

    # Deduplicate by pair_id only. (The old 35" region dedup let a high-score
    # wide pair hide a compact pair in the same field.)
    df = df[~df["anchor"].isin(KNOWN_BENCHMARKS)].drop_duplicates(subset="pair_id")

    service = None
    survivors, reasons = [], {}

    def reject(row, why):
        key = why.split("(")[0].split("=")[0]
        reasons[key] = reasons.get(key, 0) + 1
        _log(f"  Rejected {row['anchor']} [{row['pair_id']}]: {why}")

    for _, row in df.iterrows():
        row = row.to_dict()
        if int(row["rungs"]) < 4:
            reject(row, f"rungs={int(row['rungs'])}<4")
            continue
        if not (SEP_MIN_AS <= float(row["sep"]) <= SEP_MAX_AS):
            reject(row, f"sep_outside_window({float(row['sep']):.2f}\")")
            continue
        lag, lag_unc = abs(float(row["lag_days"] or 0)), row.get("lag_unc")
        if lag_unc is None or pd.isna(lag_unc) or lag <= 0:
            reject(row, "lag_unc_missing")
            continue
        if float(lag_unc) / lag > MAX_FRAC_LAG_UNC:
            reject(row, f"lag_imprecise({float(lag_unc):.0f}/{lag:.0f}d > {MAX_FRAC_LAG_UNC:.2f})")
            continue

        ids = _split_pair_ids(str(row["pair_id"]))
        id_a, id_b = ids if ids is not None else (None, None)
        try:
            pos_a, pos_b, loci = _component_positions(row, id_a, id_b)
        except Exception as exc:
            reject(row, f"position_lookup_failed({exc})")
            continue
        if pos_a is None:
            reject(row, "no_component_positions")
            continue

        sep = _sep_arcsec(*pos_a, *pos_b)
        if not (SEP_MIN_AS <= sep <= SEP_MAX_AS):
            reject(row, f"component_sep_outside_window({sep:.2f}\")")
            continue

        try:
            if service is None:
                service = get_tap_service()
            ok, d_note, dia_ids = _check_dp2(service, pos_a, pos_b)
        except Exception as exc:
            ok, d_note, dia_ids = False, f"dp2_err({exc})", None
        if not ok:
            reject(row, d_note)
            continue

        try:
            if loci is not None:
                (a0, a1), (b0, b1) = _antares_baseline(loci[0]), _antares_baseline(loci[1])
                src = "ANTARES"
            else:
                (a0, a1), (b0, b1) = _dp2_baseline(service, dia_ids[0]), _dp2_baseline(service, dia_ids[1])
                src = "DP2"
            ok, t_note = _check_time_overlap(a0, a1, b0, b1, float(row["lag_days"]))
            t_note = f"{src} {t_note}"
        except Exception as exc:
            ok, t_note = False, f"baseline_err({exc})"
        if not ok:
            reject(row, t_note)
            continue

        survivors.append({
            "anchor": row["anchor"],
            "pair_id": row["pair_id"],
            "ra_a": round(pos_a[0], 6), "dec_a": round(pos_a[1], 6),
            "ra_b": round(pos_b[0], 6), "dec_b": round(pos_b[1], 6),
            "sep": round(sep, 2),
            "lag_days": round(float(row["lag_days"]), 1),
            "score": round(float(row["score"]), 3),
            "rungs": int(row["rungs"]),
            "notes": f"{t_note}; {d_note}",
        })

    _log(f"  Vetting: {len(df)} pairs -> {len(survivors)} survivor(s). "
         f"Rejections: {dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}")

    if survivors:
        pd.DataFrame(survivors).to_csv(VETTED_CSV, index=False)
    elif VETTED_CSV.exists():
        VETTED_CSV.unlink()
    return survivors


def main() -> int:
    parser = argparse.ArgumentParser(description="Weekly Rubin/LSST automated sweep & vetting.")
    parser.add_argument("--vet-only", action="store_true", help="Only run the vetting rules (geometry, variability, distinct sources, time overlap, lag precision) on survey_results.db")
    args = parser.parse_args()

    _log("=== Weekly Rubin/LSST Sweep Started ===")
    before_count = _count_candidates()
    failed_steps = []

    if not args.vet_only:
        try:
            n_seeds = refresh_antares_seeds()
            _log(f"ANTARES seeds refreshed: {n_seeds} loci")
        except Exception as exc:
            _log(f"ANTARES seed refresh failed (continuing with existing seeds): {exc}")

        py = str(PYTHON_EXE if PYTHON_EXE.exists() else Path(sys.executable))
        # Under Task Scheduler stdout is a pipe, so Python defaults to cp1252 and the
        # box-drawing characters in the banners crash the child scripts. Force UTF-8
        # (inherited by run_pipeline.py's own child scripts too).
        child_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

        for cmd in (
            [py, "rubin_survey_v3.py", "--seeds", "seeds/antares_lsst_seeds.csv", "--settings", "rubin", "--workers", "4"],
            [py, "run_pipeline.py", "--mode", "rubin", "--analysis-only"],
        ):
            _log(f"Running: {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", env=child_env)
            if proc.returncode != 0:
                _log(f"Command failed ({proc.returncode}): {proc.stderr[-500:]}")
                failed_steps.append(cmd[1])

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
    if failed_steps:
        summary = f"FAILED: {', '.join(failed_steps)} (see outputs/weekly_sweep.log). " + summary
    _log(f"Sweep complete: {summary}")

    if survivors or has_euclid or failed_steps:
        send_windows_notification("Rubin LSST Candidate Alert", summary)
    else:
        _log("0 vetted survivors and 0 Euclid DR1 matches — desktop notification suppressed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
