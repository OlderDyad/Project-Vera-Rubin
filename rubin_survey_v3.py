"""
rubin_survey_v3.py  — Professional Survey Engine v3.3
──────────────────────────────────────────────────────
Changes in v3.3:
  1. 5-day ZDCF bins (zdcf_bin: 5.0) — diagnostic validated
  2. Noise-peak guard (min 8 pairs per bin)
  3. Cluster-adaptive Rung 6 scaling (sep > 10")
  4. Anisotropy monitor hook — one DB connection per worker process

Usage:
    python rubin_survey_v3.py
    python rubin_survey_v3.py --seeds seeds/castles_wide_seeds.csv
    python rubin_survey_v3.py --workers 4 --resume
"""

import argparse
import json
import math
import sqlite3
import time
import concurrent.futures
import multiprocessing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats
from scipy.ndimage import uniform_filter1d

from lc_utils import quality_check, zdcf, best_lag_from_zdcf, prep_lc, measure_lag
from rubin_settings_patch import SETTINGS_ZTF, SETTINGS_RUBIN

try:
    from rubin_tap_adapter import fetch_objects_tap, fetch_lc_tap
    HAS_RUBIN_TAP = True
except Exception:
    HAS_RUBIN_TAP = False

try:
    from astropy.coordinates import Angle, SkyCoord
    from antares_client.search import cone_search as antares_cone_search, get_by_id as antares_get_by_id
    HAS_ANTARES = True
except Exception:
    HAS_ANTARES = False

# ZTF seeing is ~2", so two ZTF objects closer than ~3" are one blended source.
# Rubin ~0.7" median PSF rejects sub-PSF split-nucleus pairs below 0.7".
ZTF_MIN_SEP_ARCSEC = 3.0
RUBIN_MIN_SEP_ARCSEC = 0.7
SETTINGS_NAME = "default"   # set from --settings; passed to each worker

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

SETTINGS = {
    "min_score":   0.28,
    "min_rungs":   2,
    "radius":      60.0,
    "min_sep":     0.7,
    "pair_sep":    50.0,
    "min_det":     20,
    "lag_range":   (-1500, 1500),
    "zdcf_bin":     2.0,          # 5-day bins: diagnostic validated
    "timeout":     20,
    "max_obj":     8,
}

THRESHOLDS = {
    "lag_min_r":       0.12,
    "flux_cv_max":     0.35,
    "ls_power_max":    0.45,
    "frac_var_min_r":  0.50,
    "micro_long_min":  0.45,
    "micro_short_max": 0.50,
}

OUT_DIR = Path("outputs/survey_v3")
DB_PATH = OUT_DIR / "survey_results.db"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# BUILT-IN SEED FALLBACK
# ══════════════════════════════════════════════════════════════════════════════

BUILTIN_SEEDS = [
    {"name":"Q 0957+561",     "ra":150.3425, "dec": 55.8978, "note":"1st known lens"},
    {"name":"PG 1115+080",    "ra":169.5717, "dec":  7.7658, "note":"quad lens"},
    {"name":"HE 0435-1223",   "ra": 69.5621, "dec":-12.2873, "note":"quad lens"},
    {"name":"SDSS J1004+4112","ra":151.1558, "dec": 41.2019, "note":"quad lens"},
    {"name":"SDSS J1029+2623","ra":157.3967, "dec": 26.3892, "note":"double lens"},
    {"name":"Q 0911+0551",    "ra":137.8950, "dec":  5.8558, "note":"quad lens"},
    {"name":"H 1413+117",     "ra":213.9408, "dec": 11.4958, "note":"cloverleaf"},
    {"name":"B 1422+231",     "ra":216.1575, "dec": 22.9314, "note":"quad lens"},
    {"name":"HS 0810+2554",   "ra":123.2600, "dec": 25.7458, "note":"double lens"},
    {"name":"SBS 1520+530",   "ra":230.5725, "dec": 52.9142, "note":"double lens"},
    {"name":"B 1600+434",     "ra":240.5788, "dec": 43.3344, "note":"double lens"},
    {"name":"SDSS J2222+2745","ra":335.6104, "dec": 27.7511, "note":"5-image lens"},
    {"name":"J1420+6019",     "ra":215.0742, "dec": 60.3236, "note":"double lens"},
    {"name":"J1650+4251",     "ra":252.6933, "dec": 42.8603, "note":"double lens"},
    {"name":"3C 273",         "ra":187.2779, "dec":  2.0524, "note":"brightest QSO"},
    {"name":"Mrk 335",        "ra":  1.5817, "dec": 20.2031, "note":"Seyfert 1"},
    {"name":"Mrk 509",        "ra":311.0404, "dec":-10.7233, "note":"Seyfert 1"},
    {"name":"Mrk 817",        "ra":217.1375, "dec": 58.7944, "note":"Seyfert 1"},
    {"name":"NGC 4151",       "ra":182.6358, "dec": 39.4057, "note":"Seyfert 1"},
    {"name":"NGC 5548",       "ra":214.4979, "dec": 25.1369, "note":"Seyfert 1"},
]


def load_seeds(path=None):
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Seed file '{path}' not found.")
        df = pd.read_csv(p)
        df.columns = [c.lower().strip() for c in df.columns]
        for alias in [("longitude","ra"),("latitude","dec"),("anchor","name"),
                      ("object","name"),("id","name")]:
            if alias[0] in df.columns and alias[1] not in df.columns:
                df = df.rename(columns={alias[0]: alias[1]})
        if "ra" not in df.columns or "dec" not in df.columns:
            raise ValueError(f"Seed CSV must have 'ra' and 'dec' columns.")
        if "name" not in df.columns:
            df["name"] = df["ra"].apply(lambda r: f"seed_{r:.3f}")
        print(f"Loaded {len(df)} seeds from {path}")
        return df.to_dict("records")
    else:
        print(f"No seed file — using built-in list ({len(BUILTIN_SEEDS)} seeds)")
        return BUILTIN_SEEDS


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════════

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS progress (
    idx          INTEGER PRIMARY KEY,
    name         TEXT,
    status       TEXT,
    n_pairs      INTEGER DEFAULT 0,
    started_at   TEXT,
    finished_at  TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    pair_id   TEXT PRIMARY KEY,
    anchor    TEXT,
    ra        REAL,
    dec       REAL,
    ra_b      REAL,
    dec_b     REAL,
    data_source TEXT,
    sep       REAL,
    lag_days  REAL,
    lag_unc   REAL,
    score     REAL,
    rungs     INTEGER,
    r1_score  REAL, r2_score REAL, r3_score REAL,
    r4_score  REAL, r5_score REAL, r6_score REAL,
    r1_pass   INTEGER, r2_pass INTEGER, r3_pass INTEGER,
    r4_pass   INTEGER, r5_pass INTEGER, r6_pass INTEGER,
    delay_uncertain  INTEGER,
    possibly_blended INTEGER DEFAULT 0,
    logged_at TEXT
);
"""


def open_db(path=DB_PATH):
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(DB_SCHEMA)
    for col, typ in (("ra_b", "REAL"), ("dec_b", "REAL"), ("data_source", "TEXT")):
        try:
            conn.execute(f"ALTER TABLE candidates ADD COLUMN {col} {typ}")
        except Exception:
            pass
    conn.commit()
    return conn


def get_processed_ids(db_path=DB_PATH):
    conn = open_db(db_path)
    rows = conn.execute("SELECT idx FROM progress").fetchall()
    conn.close()
    return {r[0] for r in rows}


# ══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ══════════════════════════════════════════════════════════════════════════════

LSST_BAND_TO_FID = {"u": 0, "g": 1, "r": 2, "i": 3, "z": 4, "y": 5}


def fetch_objects_alerce(ra, dec, radius):
    try:
        r = requests.get(
            "https://api.alerce.online/ztf/v1/objects",
            params={
                "ra": ra, "dec": dec, "radius": radius,
                "page_size": SETTINGS["max_obj"],
                "order_by": "ndet",
                "order_mode": "DESC",
            },
            timeout=SETTINGS["timeout"])
        r.raise_for_status()
        return [o for o in r.json().get("items", [])
                if o.get("ndet", 0) >= SETTINGS["min_det"]]
    except Exception:
        return []


def fetch_lc_alerce(oid):
    try:
        r = requests.get(
            f"https://api.alerce.online/ztf/v1/objects/{oid}/lightcurve",
            timeout=SETTINGS["timeout"])
        r.raise_for_status()
        dets = r.json().get("detections", [])
        if len(dets) < SETTINGS["min_det"]:
            return None
        df = pd.DataFrame(dets)
        if not all(c in df.columns for c in ["mjd", "magpsf", "sigmapsf"]):
            return None
        df = df[["mjd","magpsf","sigmapsf","fid"]].rename(
            columns={"magpsf":"mag","sigmapsf":"mag_err","fid":"band"})
        df["flux"]     = 10**(-0.4*(df["mag"]-25.0))
        df["flux_err"] = df["flux"]*df["mag_err"]*0.4*np.log(10)
        return df.sort_values("mjd").reset_index(drop=True)
    except Exception:
        return None


def _locus_to_lc(locus, lsst_only=True):
    """Convert an ANTARES locus timeseries into the pipeline light-curve DataFrame."""
    try:
        ts = locus.timeseries.to_pandas()
        if ts.empty:
            return None
        if lsst_only and "ant_survey" in ts.columns:
            ts = ts[ts["ant_survey"] == 4]
        if len(ts) < SETTINGS["min_det"]:
            return None
        if not all(c in ts.columns for c in ["ant_mjd", "ant_mag", "ant_magerr"]):
            return None
        df = ts[["ant_mjd", "ant_mag", "ant_magerr"]].copy()
        df.columns = ["mjd", "mag", "mag_err"]
        if "ant_passband" in ts.columns:
            df["band"] = ts["ant_passband"].map(LSST_BAND_TO_FID).fillna(-1).astype(int)
        else:
            df["band"] = 2
        df = df.dropna(subset=["mjd", "mag", "mag_err"])
        if len(df) < SETTINGS["min_det"]:
            return None
        df["flux"]     = 10**(-0.4*(df["mag"]-25.0))
        df["flux_err"] = df["flux"]*df["mag_err"]*0.4*np.log(10)
        return df.sort_values("mjd").reset_index(drop=True)
    except Exception:
        return None


def fetch_objects_antares(ra, dec, radius, lsst_only=True):
    """Query ANTARES cone_search and return (objects, preloaded_lcs)."""
    if not HAS_ANTARES:
        return [], {}
    try:
        center = SkyCoord(ra=ra, dec=dec, unit="deg")
        loci = list(antares_cone_search(center, Angle(radius / 3600.0, unit="deg")))
        objs, lcs = [], {}
        for locus in loci:
            lc = _locus_to_lc(locus, lsst_only=lsst_only)
            if lc is None:
                continue
            objs.append({
                "oid":     locus.locus_id,
                "meanra":  float(locus.ra),
                "meandec": float(locus.dec),
                "ndet":    len(lc),
            })
            lcs[locus.locus_id] = lc
        objs.sort(key=lambda o: o["ndet"], reverse=True)
        objs = objs[:SETTINGS["max_obj"]]
        lcs = {o["oid"]: lcs[o["oid"]] for o in objs}
        return objs, lcs
    except Exception:
        return [], {}


def fetch_objects(ra, dec, radius):
    return fetch_objects_alerce(ra, dec, radius)


def fetch_lc(oid):
    return fetch_lc_alerce(oid)


def ang_sep(ra1, dec1, ra2, dec2):
    cos_dec = math.cos(math.radians((dec1+dec2)/2))
    return math.sqrt(((ra1-ra2)*cos_dec*3600)**2 + ((dec1-dec2)*3600)**2)


# ══════════════════════════════════════════════════════════════════════════════
# FULL 6-RUNG SCORING LADDER
# ══════════════════════════════════════════════════════════════════════════════

def _nearest_dist(grid: np.ndarray, t_sorted: np.ndarray) -> np.ndarray:
    """Distance from each grid point to the nearest sample in sorted array t_sorted."""
    idx = np.searchsorted(t_sorted, grid)
    d = np.full(len(grid), np.inf)
    has_right = idx < len(t_sorted)
    d[has_right] = np.minimum(d[has_right], np.abs(t_sorted[idx[has_right]] - grid[has_right]))
    has_left = idx > 0
    d[has_left] = np.minimum(d[has_left], np.abs(grid[has_left] - t_sorted[idx[has_left] - 1]))
    return d


def _gap_safe_interp(t_a: np.ndarray, y_a: np.ndarray,
                     t_b: np.ndarray, y_b: np.ndarray,
                     lag_shift: float, step_days: float,
                     max_half_gap: float = 15.0):
    """Interpolate two light curves onto a shared grid without bridging >2*max_half_gap gaps."""
    if t_a is None or t_b is None or len(t_a) < 5 or len(t_b) < 5:
        return None
    oa = np.argsort(t_a)
    ob = np.argsort(t_b)
    ta_s, ya_s = t_a[oa], y_a[oa]
    tb_s, yb_s = t_b[ob] + lag_shift, y_b[ob]

    tmin = max(ta_s[0], tb_s[0])
    tmax = min(ta_s[-1], tb_s[-1])
    if tmax - tmin < 45.0:
        return None

    tg = np.arange(tmin, tmax, step_days)
    if len(tg) < 15:
        return None

    mask = (_nearest_dist(tg, ta_s) <= max_half_gap) & (_nearest_dist(tg, tb_s) <= max_half_gap)
    tg_valid = tg[mask]
    if len(tg_valid) < 15 or (tg_valid[-1] - tg_valid[0]) < 45.0:
        return None

    return tg_valid, np.interp(tg_valid, ta_s, ya_s), np.interp(tg_valid, tb_s, yb_s)


def score_pair(lc_A, lc_B, oid_A, oid_B, sep_arcsec=None, delay_uncertain=False):
    res = {
        "oid_A": oid_A, "oid_B": oid_B,
        "sep_arcsec": sep_arcsec,
        "delay_uncertain": delay_uncertain,
        "rungs": {},
        "total_score": 0.0,
        "rungs_passed": 0,
        "best_lag": None,
        "lag_uncertainty": None,
    }
    best_lag = 0.0
    lag_shift = 0.0
    tA = fA = tB = fB = None

    # ── Rung 1: ZDCF lag detection ─────────────────────────────────────────
    try:
        tA, fA = prep_lc(lc_A); tB, fB = prep_lc(lc_B)
        lag_rng = SETTINGS["lag_range"]
        _bw     = SETTINGS.get("zdcf_bin", 5.0)
        _smooth = max(8.0, 4.0 * _bw)
        # Per-bin Pearson ZDCF, positive-peak centroid, RSS bootstrap error.
        # Rubin mode uses 2d bins + 8d smoothing; ZTF mode uses 5d bins + 20d smoothing.
        _m = measure_lag(tA, fA, tB, fB, lag_range=lag_rng, bin_days=_bw,
                         min_bin_days=_bw, smooth_days=_smooth, n_boot=50, seed=0)
        cs, zv, np_ = _m["centers"], _m["zdcf"], _m["n_pairs"]
        best_lag, lag_unc = _m["lag_abs"], _m["lag_unc"]
        lag_shift = _m["lag"]          # signed: shift B by this to align with A

        if np.all(np.isnan(zv)):
            res["rungs"]["rung1"] = {"passed": False, "score": 0.0,
                                     "error": "all-NaN ZDCF"}
            return res
        pr     = float(_m["peak_r"])
        passed = pr > THRESHOLDS["lag_min_r"]
        res["best_lag"] = best_lag; res["lag_uncertainty"] = lag_unc
        res["rungs"]["rung1"] = {
            "passed": passed, "score": pr,
            "lag_days": best_lag, "lag_unc": lag_unc,
            "note": "delay_uncertain" if delay_uncertain else ""
        }
    except Exception as e:
        res["rungs"]["rung1"] = {"passed": False, "score": 0.0, "error": str(e)}

    # ── Rung 2: Flux ratio stability (per-band, gap-safe) ───────────────────
    try:
        cvs = []
        if "band" in lc_A.columns and "band" in lc_B.columns:
            shared_bands = sorted(set(lc_A["band"].unique()) & set(lc_B["band"].unique()))
            for b in shared_bands:
                a_b = lc_A[lc_A["band"] == b]
                b_b = lc_B[lc_B["band"] == b]
                if len(a_b) < 10 or len(b_b) < 10:
                    continue
                gi = _gap_safe_interp(a_b["mjd"].values, a_b["flux"].values,
                                      b_b["mjd"].values, b_b["flux"].values,
                                      lag_shift, step_days=2.0)
                if gi is None:
                    continue
                _, fA_, fB_ = gi
                ratio = fA_ / (fB_ + 1e-9)
                cvs.append(float(ratio.std() / (abs(ratio.mean()) + 1e-9)))
        else:
            gi = _gap_safe_interp(lc_A["mjd"].values, lc_A["flux"].values,
                                  lc_B["mjd"].values, lc_B["flux"].values,
                                  lag_shift, step_days=2.0)
            if gi is not None:
                _, fA_, fB_ = gi
                ratio = fA_ / (fB_ + 1e-9)
                cvs.append(float(ratio.std() / (abs(ratio.mean()) + 1e-9)))

        if cvs:
            cv     = float(np.median(cvs))
            passed = cv < THRESHOLDS["flux_cv_max"]
            score  = max(0.0, 1.0 - cv / THRESHOLDS["flux_cv_max"])
        else:
            passed, score, cv = False, 0.0, 1.0
        res["rungs"]["rung2"] = {"passed": passed, "score": score, "cv": float(cv)}
    except Exception as e:
        res["rungs"]["rung2"] = {"passed": False, "score": 0.0, "error": str(e)}

    # ── Rung 3: Stochasticity (Lomb-Scargle) ────────────────────────────────
    try:
        from astropy.timeseries import LombScargle
        powers = []
        for lc in [lc_A, lc_B]:
            t   = lc["mjd"].values
            f   = lc["flux"].values
            err = lc["flux_err"].values if "flux_err" in lc.columns \
                  else np.full(len(t), 0.05)
            _, pw = LombScargle(t, f, err).autopower(
                minimum_frequency=1/300, maximum_frequency=1/3)
            powers.append(float(pw.max()))
        avg    = float(np.mean(powers))
        passed = avg < THRESHOLDS["ls_power_max"]
        score  = max(0.0, 1.0 - avg / THRESHOLDS["ls_power_max"])
        res["rungs"]["rung3"] = {"passed": passed, "score": score,
                                  "ls_A": powers[0], "ls_B": powers[1]}
    except Exception as e:
        res["rungs"]["rung3"] = {"passed": False, "score": 0.0, "error": str(e)}

    # ── Rung 4: Fractional variability match (band-normalized, gap-safe) ────
    try:
        gi = _gap_safe_interp(tA, fA, tB, fB, lag_shift, step_days=2.0)
        if gi is not None:
            _, fA_, fB_ = gi
            if fA_.std() > 1e-9 and fB_.std() > 1e-9:
                corr, pval = stats.pearsonr(fA_, fB_)
                passed = corr > THRESHOLDS["frac_var_min_r"] and pval < 0.01
                score  = max(0.0, float(corr))
            else:
                passed, score, corr, pval = False, 0.0, 0.0, 1.0
        else:
            passed, score, corr, pval = False, 0.0, 0.0, 1.0
        res["rungs"]["rung4"] = {"passed": passed, "score": score,
                                  "r": float(corr), "p": float(pval)}
    except Exception as e:
        res["rungs"]["rung4"] = {"passed": False, "score": 0.0, "error": str(e)}

    # ── Rung 5: Long-term shared variability (+ microlensing hint) ─────────
    try:
        gi = _gap_safe_interp(tA, fA, tB, fB, lag_shift, step_days=3.0)
        if gi is not None:
            _, fA_, fB_ = gi
            win    = max(3, int(30/3))
            fAs    = uniform_filter1d(fA_, win)
            fBs    = uniform_filter1d(fB_, win)
            long_r = 0.0
            if fAs.std() > 1e-9 and fBs.std() > 1e-9:
                long_r, _ = stats.pearsonr(fAs, fBs)
            fAr    = fA_ - fAs; fBr = fB_ - fBs
            short_r = 0.0
            if fAr.std() > 1e-9 and fBr.std() > 1e-9:
                short_r, _ = stats.pearsonr(fAr, fBr)
            # Pass on shared long-term variability. Microlensing (weak
            # short-timescale correlation) is recorded as a hint but NOT
            # required: synthetic tests (test_dp2_controls.py C2/C3) showed the
            # old "short_r < micro_short_max" requirement failed 9/10 genuine
            # lagged pairs while passing many unrelated ones.
            passed = long_r > THRESHOLDS["micro_long_min"]
            score  = max(0.0, float(long_r)) if passed else 0.0
            micro_hint = bool(passed and short_r < THRESHOLDS["micro_short_max"])
        else:
            passed, score, long_r, short_r, micro_hint = False, 0.0, 0.0, 0.0, False
        res["rungs"]["rung5"] = {"passed": passed, "score": score,
                                  "long_r": float(long_r),
                                  "short_r": float(short_r),
                                  "microlensing_hint": micro_hint}
    except Exception as e:
        res["rungs"]["rung5"] = {"passed": False, "score": 0.0, "error": str(e)}

    # ── Rung 6: Mass-delay consistency (cluster-adaptive) ───────────────────
    try:
        if sep_arcsec and best_lag and abs(best_lag) > 0:
            # Cluster-adaptive scaling: different physics for wide-sep lenses
            is_cluster = sep_arcsec > 10.0
            if is_cluster:
                # Empirical power law for cluster lenses (sep > 10")
                dt_pred = 15.0 * (sep_arcsec ** 1.5)
            else:
                # SIS galaxy lens formula
                from astropy.cosmology import FlatLambdaCDM
                import astropy.units as u
                cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
                Dl    = cosmo.angular_diameter_distance(0.5).to(u.m).value
                Ds    = cosmo.angular_diameter_distance(1.5).to(u.m).value
                Dls   = cosmo.angular_diameter_distance_z1z2(0.5, 1.5).to(u.m).value
                theta = np.deg2rad(sep_arcsec / 3600)
                dt_pred = (1.5 * (theta**2/2) * (Dl*Ds) /
                           (Dls * 3e8) / 86400)
            dt_min  = dt_pred * 0.1
            dt_max  = dt_pred * 10.0
            passed  = dt_min <= abs(best_lag) <= dt_max
            score   = 1.0 if passed else max(
                0.0, 1.0 - abs(np.log10(
                    max(abs(best_lag), 1) / dt_pred)) / 2.0)
            note    = f"pred:{dt_pred:.0f}d ({'cluster' if is_cluster else 'galaxy'})"
        else:
            passed, score, note = False, 0.0, "no sep/lag"
        res["rungs"]["rung6"] = {"passed": passed, "score": float(score),
                                  "note": note}
    except Exception as e:
        res["rungs"]["rung6"] = {"passed": False, "score": 0.0, "error": str(e)}

    sc = [r.get("score", 0.0) for r in res["rungs"].values()]
    pa = [r.get("passed", False) for r in res["rungs"].values()]
    res["total_score"]  = float(np.mean(sc))
    res["rungs_passed"] = int(sum(pa))
    return res


# ══════════════════════════════════════════════════════════════════════════════
# WORKER
# ══════════════════════════════════════════════════════════════════════════════

def process_seed(task):
    """
    Runs in a worker subprocess. Opens its own DB connections.
    Anisotropy monitor connection is opened ONCE per worker task
    (not once per match) for performance at scale.
    """
    idx, ra, dec, name, db_path = task[:5]
    # Workers are spawned: they re-import this module and never run the
    # __main__ block, so the --settings choice must travel in the task.
    global SETTINGS, SETTINGS_NAME
    if len(task) > 5 and task[5] in ("ztf", "rubin"):
        SETTINGS_NAME = task[5]
        SETTINGS = SETTINGS_RUBIN if task[5] == "rubin" else SETTINGS_ZTF
    else:
        SETTINGS_NAME = "ztf"
    started = datetime.now(timezone.utc).isoformat()
    report  = {
        "idx": idx, "name": name,
        "status": "processed", "matches": [],
        "started_at": started, "finished_at": None,
    }

    # ── Open anisotropy connection once for this worker's entire task ────────
    try:
        from anisotropy_monitor import tag_and_store_detection, get_conn as _ac
        _aconn = _ac()
    except Exception:
        _aconn = None
    # ─────────────────────────────────────────────────────────────────────────

    try:
        objs, lcs, data_source = [], {}, "alerce_ztf"

        if SETTINGS_NAME == "rubin":
            # 1. Try Rubin Science Platform TAP first
            if HAS_RUBIN_TAP:
                try:
                    tap_objs = fetch_objects_tap(
                        ra=ra, dec=dec,
                        radius_arcsec=SETTINGS["radius"],
                        min_nobs=SETTINGS["min_det"],
                        max_results=SETTINGS["max_obj"],
                        timeout=SETTINGS["timeout"],
                    )
                    if len(tap_objs) >= 2:
                        tap_lcs = {}
                        for obj in tap_objs[:SETTINGS["max_obj"]]:
                            lc = fetch_lc_tap(int(obj["oid"]), timeout=SETTINGS["timeout"])
                            if lc is not None and len(lc) >= SETTINGS["min_det"]:
                                tap_lcs[obj["oid"]] = lc
                        if len(tap_lcs) >= 2:
                            objs, lcs, data_source = tap_objs, tap_lcs, "rubin_tap"
                except Exception:
                    pass

            # 2. Fall back to ANTARES live LSST alert stream (ant_survey == 4)
            if len(lcs) < 2 and HAS_ANTARES:
                ant_objs, ant_lcs = fetch_objects_antares(
                    ra, dec, SETTINGS["radius"], lsst_only=True
                )
                if len(ant_lcs) >= 2:
                    objs, lcs, data_source = ant_objs, ant_lcs, "antares_lsst"

        # 3. ZTF mode (or fallback if no Rubin/LSST coverage yet at this sky pos)
        if len(lcs) < 2:
            objs = fetch_objects_alerce(ra, dec, SETTINGS["radius"])
            if len(objs) < 2:
                report["status"] = "skipped_low_density"
                report["finished_at"] = datetime.now(timezone.utc).isoformat()
                if _aconn:
                    _aconn.close()
                return report

            lcs = {}
            for obj in objs[:SETTINGS["max_obj"]]:
                lc = fetch_lc_alerce(obj["oid"])
                if lc is not None:
                    lcs[obj["oid"]] = lc
            data_source = "alerce_ztf"

        if len(lcs) < 2:
            report["status"] = "skipped_no_lcs"
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            if _aconn:
                _aconn.close()
            return report

        is_rubin_source = data_source in ("rubin_tap", "antares_lsst")
        effective_min_sep = (
            max(SETTINGS["min_sep"], RUBIN_MIN_SEP_ARCSEC) if is_rubin_source
            else max(SETTINGS["min_sep"], ZTF_MIN_SEP_ARCSEC)
        )

        objs_dict = {o["oid"]: o for o in objs}
        oids      = list(lcs.keys())

        for i in range(len(oids)):
            for j in range(i+1, len(oids)):
                oid_A, oid_B = oids[i], oids[j]
                oA = objs_dict.get(oid_A, {})
                oB = objs_dict.get(oid_B, {})
                sep = ang_sep(oA.get("meanra", 0), oA.get("meandec", 0),
                              oB.get("meanra", 0), oB.get("meandec", 0))

                if sep < effective_min_sep or sep > SETTINGS["pair_sep"]:
                    continue

                lc_A, lc_B     = lcs[oid_A], lcs[oid_B]
                qr             = quality_check(lc_A, lc_B, f"{oid_A}x{oid_B}")
                delay_uncertain = not qr.passes_all

                result = score_pair(
                    lc_A, lc_B, oid_A, oid_B,
                    sep_arcsec=sep,
                    delay_uncertain=delay_uncertain)

                # Flag delays whose ZDCF peak is too broad to constrain the lag
                _lu, _bl = result.get("lag_uncertainty"), result.get("best_lag")
                if _lu is not None and _bl and _lu / abs(_bl) > 0.30:
                    delay_uncertain = True

                if (result["total_score"] >= SETTINGS["min_score"] and
                        result["rungs_passed"] >= SETTINGS["min_rungs"]):

                    match = {
                        "possibly_blended": 0,
                        "pair_id":         f"{oid_A}x{oid_B}",
                        "anchor":          name,
                        "ra":              oA.get("meanra", ra),
                        "dec":             oA.get("meandec", dec),
                        "ra_b":            oB.get("meanra"),
                        "dec_b":           oB.get("meandec"),
                        "data_source":     data_source,
                        "sep":             sep,
                        "lag_days":        result.get("best_lag"),
                        "lag_unc":         result.get("lag_uncertainty"),
                        "score":           result["total_score"],
                        "rungs":           result["rungs_passed"],
                        "delay_uncertain": int(delay_uncertain),
                        **{f"r{k}_score": result["rungs"].get(
                               f"rung{k}", {}).get("score", 0)
                           for k in range(1, 7)},
                        **{f"r{k}_pass": int(result["rungs"].get(
                               f"rung{k}", {}).get("passed", False))
                           for k in range(1, 7)},
                    }
                    report["matches"].append(match)

                    # ── ANISOTROPY MONITOR HOOK ──────────────────────
                    # Only tag well-constrained >= 4-rung detections
                    if _aconn and (not delay_uncertain) and result["rungs_passed"] >= 4:
                        try:
                            tag_and_store_detection(
                                _aconn,
                                lens_name  = f"{name}_{oid_A}",
                                ra         = oA.get("meanra", ra),
                                dec        = oA.get("meandec", dec),
                                z_L        = 0.5,
                                z_S        = 2.0,
                                sep_arcsec = sep,
                                measured_delay_d  = abs(result["best_lag"] or 0),
                                published_delay_d = None,
                                lens_type  = "cluster_quad" if sep > 10
                                             else "galaxy_double",
                                survey     = "Rubin" if is_rubin_source else "ZTF"
                            )
                        except Exception:
                            pass  # non-critical
                    # ─────────────────────────────────────────────────

        report["status"]      = "processed"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        if _aconn:
            _aconn.close()
        return report

    except Exception as e:
        report["status"]      = f"error: {type(e).__name__}: {str(e)[:80]}"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        if _aconn:
            _aconn.close()
        return report


# ══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def run(seeds, workers, resume):
    conn = open_db()

    if resume:
        done  = get_processed_ids()
        seeds = [s for i, s in enumerate(seeds) if i not in done]
        print(f"Resuming: {len(done)} done, {len(seeds)} remaining")
    else:
        print(f"Starting fresh: {len(seeds)} seeds")

    if not seeds:
        print("Nothing to do.")
        conn.close()
        return

    tasks = [(i, s["ra"], s["dec"], s.get("name", f"seed_{i}"), str(DB_PATH),
              SETTINGS_NAME)
             for i, s in enumerate(seeds)]

    print(f"Workers: {workers}  DB: {DB_PATH}")
    print("─" * 60)

    ctx           = multiprocessing.get_context("spawn")
    total_matches = conn.execute(
        "SELECT COUNT(*) FROM candidates").fetchone()[0]

    with concurrent.futures.ProcessPoolExecutor(
            mp_context=ctx, max_workers=workers) as executor:

        futures = {executor.submit(process_seed, t): t for t in tasks}

        for done_count, future in enumerate(
                concurrent.futures.as_completed(futures), start=1):
            try:
                res = future.result()
            except Exception as e:
                print(f"  Future exception: {e}")
                continue

            conn.execute(
                "INSERT OR REPLACE INTO progress "
                "(idx, name, status, n_pairs, started_at, finished_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (res["idx"], res["name"], res["status"],
                 len(res["matches"]),
                 res.get("started_at"), res.get("finished_at")))

            for m in res["matches"]:
                conn.execute("""
                    INSERT OR REPLACE INTO candidates (
                        pair_id, anchor, ra, dec, ra_b, dec_b, data_source,
                        sep, lag_days, lag_unc,
                        score, rungs,
                        r1_score, r2_score, r3_score,
                        r4_score, r5_score, r6_score,
                        r1_pass,  r2_pass,  r3_pass,
                        r4_pass,  r5_pass,  r6_pass,
                        delay_uncertain, possibly_blended, logged_at
                    ) VALUES (
                        ?,?,?,?,?,?,?,?,?,?,
                        ?,?,?,?,?,?,
                        ?,?,?,?,?,?,
                        ?,?,?,?,?
                    )
                """, (
                    m["pair_id"], m["anchor"], m["ra"], m["dec"],
                    m.get("ra_b"), m.get("dec_b"), m.get("data_source"),
                    m["sep"], m["lag_days"], m["lag_unc"],
                    m["score"], m["rungs"],
                    m["r1_score"], m["r2_score"], m["r3_score"],
                    m["r4_score"], m["r5_score"], m["r6_score"],
                    m["r1_pass"],  m["r2_pass"],  m["r3_pass"],
                    m["r4_pass"],  m["r5_pass"],  m["r6_pass"],
                    m["delay_uncertain"], m.get("possibly_blended", 0),
                    datetime.now(timezone.utc).isoformat()
                ))
                total_matches += 1

            # Commit every result: workers write anisotropy tags to the
            # same DB and time out if this transaction stays open.
            conn.commit()

            n_matches = len(res["matches"])
            star      = " ★" if n_matches > 0 else ""
            print(f"  [{done_count:>5}/{len(tasks)}] "
                  f"{res['name'][:30]:<30}  "
                  f"{res['status'][:25]:<25}  "
                  f"matches={n_matches}{star}  total={total_matches}")

    conn.commit()
    conn.close()

    print(f"\n{'═'*60}")
    print(f"  Run complete.  Total candidates in DB: {total_matches}")
    print(f"  DB: {DB_PATH}")
    print(f"\nQuery results:")
    print(f"  python -c \"import sqlite3,pandas as pd; "
          f"conn=sqlite3.connect('{DB_PATH}'); "
          f"print(pd.read_sql('SELECT * FROM candidates "
          f"ORDER BY score DESC LIMIT 20', conn))\"")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        description="Rubin/ZTF gravitational lens survey engine v3.3")
    parser.add_argument("--seeds",   type=str, default=None)
    parser.add_argument("--workers", type=int,
                        default=min(4, multiprocessing.cpu_count()))
    parser.add_argument("--resume",  action="store_true")
    parser.add_argument(
        "--settings",
        default="ztf",
        choices=["ztf", "rubin"],
        help="Settings profile: ztf or rubin"
    )
    args = parser.parse_args()

    SETTINGS = SETTINGS_RUBIN if args.settings == "rubin" else SETTINGS_ZTF
    SETTINGS_NAME = args.settings
    min_sep_desc = (f"{max(SETTINGS['min_sep'], RUBIN_MIN_SEP_ARCSEC)}\" (Rubin TAP/ANTARES LSST; "
                    f"{ZTF_MIN_SEP_ARCSEC}\" ZTF fallback)"
                    if args.settings == "rubin"
                    else f"{max(SETTINGS['min_sep'], ZTF_MIN_SEP_ARCSEC)}\" (ZTF floor)")
    print(f"Settings: {args.settings.upper()}  "
          f"min_sep={min_sep_desc}  "
          f"zdcf_bin={SETTINGS['zdcf_bin']}d")

    seeds = load_seeds(args.seeds)
    run(seeds, workers=args.workers, resume=args.resume)