"""
test_dp2_controls.py
────────────────────
Negative, real-footprint, and synthetic positive/negative controls for
dp2_compact_lens_finder.py and rubin_survey_v3.py (SETTINGS_RUBIN 2-day ZDCF).

Controls:
  A. Negative control: 15 LaStBeRu multi-match systems from Lasair watchlist 1053
     (galaxy-galaxy lenses / subtraction artifacts) must be rejected by DP2 finder rules.
  B. Real positive-control hunt: query SIMBAD for known southern lensed quasars
     (LeQ / LeQ?) and check which fall inside DP2 or match Lasair 1053.
  C. Synthetic controls (offline, deterministic):
     - C1: check_dp2_object_pair() positive & negative unit checks
     - C2: 18-day lagged Rubin-cadence DRW quasar under SETTINGS_RUBIN (2d bins)
     - C3: Uncorrelated Season-1-burst + 240d-gap + Season-2 pair (must fail Rungs 2/4/5)

Usage:
    python test_dp2_controls.py
"""

import argparse
import math
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

import rubin_survey_v3
from dp2_compact_lens_finder import (
    MIN_NDIA_SOURCES,
    SIMBAD_TAP_URL,
    _ang_sep_arcsec,
    _check_gaia_star,
    _fetch_nearest_dp2_object,
    check_dp2_object_pair,
)
from rubin_settings_patch import SETTINGS_RUBIN
from rubin_tap_adapter import get_tap_service

LASAIR_1053_URL = "https://lasair.lsst.ac.uk/watchlists/1053/"


def _fetch_lasair_1053_rows() -> list[dict]:
    r = requests.get(LASAIR_1053_URL, timeout=25)
    r.raise_for_status()
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", r.text, re.S):
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        ]
        if len(cells) >= 6:
            try:
                rows.append({
                    "cat_id": cells[0],
                    "sep_cat": float(cells[1]),
                    "dia_id": cells[3],
                    "ra": float(cells[4]),
                    "dec": float(cells[5]),
                })
            except ValueError:
                continue
    return rows


def run_control_a_lasair_negative(service, lasair_rows: list[dict]) -> bool:
    print("\n" + "=" * 72)
    print("CONTROL A — NEGATIVE CONTROL: LaStBeRu Multi-Match Systems (Lasair 1053)")
    print("=" * 72)

    by_cat: dict[str, list[dict]] = defaultdict(list)
    anon_groups: list[list[dict]] = []
    for row in lasair_rows:
        cid = row["cat_id"].strip()
        if not cid or cid == "-":
            placed = False
            for grp in anon_groups:
                if _ang_sep_arcsec(row["ra"], row["dec"], grp[0]["ra"], grp[0]["dec"]) < 5.0:
                    grp.append(row)
                    placed = True
                    break
            if not placed:
                anon_groups.append([row])
        else:
            by_cat[cid].append(row)

    systems = [(cid, rows) for cid, rows in by_cat.items() if len(rows) >= 2]
    for idx, grp in enumerate(anon_groups, start=1):
        if len(grp) >= 2:
            systems.append((f"anon_{idx}", grp))
    systems.sort(key=lambda x: len(x[1]), reverse=True)

    print(f"Found {len(systems)} multi-match systems (>=2 LSST alert associations).\n")
    rejected = 0
    survived = []

    for name, matches in systems:
        ra_c = float(np.mean([m["ra"] for m in matches]))
        dec_c = float(np.mean([m["dec"] for m in matches]))
        q = f"""
            SELECT diaObjectId, ra, dec, nDiaSources
            FROM dp2.DiaObject
            WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_c}, {dec_c}, {10.0/3600.0})) = 1
              AND nDiaSources >= {MIN_NDIA_SOURCES}
        """.strip()
        dias = list(service.search(q, maxrec=20))

        if len(dias) < 2:
            rejected += 1
            print(f"  REJECTED  {name:<24} (n_lasair={len(matches)}) -> <2_dp2_DiaObjects(n={len(dias)})")
            continue

        # Test every 0.7"-5.0" pair through production dp2.Object + Gaia DR3 filters
        pair_reasons = []
        system_passed = False
        for i in range(len(dias)):
            for j in range(i + 1, len(dias)):
                ra_a, dec_a = float(dias[i]["ra"]), float(dias[i]["dec"])
                ra_b, dec_b = float(dias[j]["ra"]), float(dias[j]["dec"])
                sep = _ang_sep_arcsec(ra_a, dec_a, ra_b, dec_b)
                obj_a = _fetch_nearest_dp2_object(service, ra_a, dec_a, radius_arcsec=1.5)
                obj_b = _fetch_nearest_dp2_object(service, ra_b, dec_b, radius_arcsec=1.5)
                ok, reason, _ = check_dp2_object_pair(obj_a, obj_b, sep)
                if not ok:
                    pair_reasons.append(reason)
                    continue
                star_a, _ = _check_gaia_star(ra_a, dec_a)
                star_b, _ = _check_gaia_star(ra_b, dec_b)
                if star_a or star_b:
                    pair_reasons.append("gaia_star")
                    continue
                system_passed = True
                survived.append((name, ra_c, dec_c, sep, dias[i]["diaObjectId"], dias[j]["diaObjectId"]))

        if system_passed:
            print(f"  SURVIVED! {name:<24} ({ra_c:.5f}, {dec_c:.5f}) -> passed DP2+Gaia filters!")
        else:
            rejected += 1
            reason_str = ", ".join(sorted(set(pair_reasons))) if pair_reasons else "no_valid_pairs"
            print(f"  REJECTED  {name:<24} (dp2_DiaObj={len(dias)}) -> {reason_str}")

    print(f"\nControl A Summary: {rejected}/{len(systems)} multi-match systems rejected.")
    if survived:
        print("  ⚠ Unexpected survivors (inspect whether any is actually a lensed quasar):")
        for s in survived:
            print("   ", s)
    return len(survived) == 0


def run_control_b_simbad_leq(service, lasair_rows: list[dict]) -> int:
    print("\n" + "=" * 72)
    print("CONTROL B — REAL POSITIVE-CONTROL HUNT (SIMBAD Southern LeQ / LeQ?)")
    print("=" * 72)

    q = "SELECT TOP 500 main_id, otype, ra, dec FROM basic WHERE otype IN ('LeQ', 'LeQ?') AND dec BETWEEN -53 AND 16"
    r = requests.post(
        SIMBAD_TAP_URL,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q},
        timeout=25,
    )
    r.raise_for_status()
    raw = r.json().get("data", [])

    # Cluster images belonging to the same lens system within 15"
    unique_leq = []
    for main_id, otype, ra, dec in raw:
        ra, dec = float(ra), float(dec)
        if not any(_ang_sep_arcsec(ra, dec, u["ra"], u["dec"]) < 15.0 for u in unique_leq):
            unique_leq.append({"id": main_id, "otype": otype, "ra": ra, "dec": dec})

    print(f"SIMBAD returned {len(raw)} LeQ/LeQ? entries -> {len(unique_leq)} unique systems (Dec [-53, +16]).")

    # Cross-check against Lasair 1053 matches
    lasair_hits = []
    for u in unique_leq:
        for lr in lasair_rows:
            if _ang_sep_arcsec(u["ra"], u["dec"], lr["ra"], lr["dec"]) < 10.0:
                lasair_hits.append((u["id"], lr["cat_id"], lr["ra"], lr["dec"]))
    print(f"Overlap between SIMBAD LeQ/LeQ? and Lasair 1053 (10\" cone): {len(lasair_hits)}")
    for hit in lasair_hits:
        print("  Lasair LeQ match:", hit)

    in_dp2 = []
    for u in unique_leq:
        ra, dec = u["ra"], u["dec"]
        qd = f"SELECT diaObjectId, ra, dec, nDiaSources FROM dp2.DiaObject WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {10.0/3600.0})) = 1"
        qo = f"SELECT objectId, coord_ra, coord_dec, g_psfFlux, r_psfFlux, i_psfFlux, refExtendedness, r_extendedness FROM dp2.Object WHERE CONTAINS(POINT('ICRS', coord_ra, coord_dec), CIRCLE('ICRS', {ra}, {dec}, {5.0/3600.0})) = 1 AND r_psfFlux > 0"
        dias = list(service.search(qd, maxrec=10))
        objs = list(service.search(qo, maxrec=10))
        if dias or objs:
            in_dp2.append((u, dias, objs))

    print(f"Known southern LeQ/LeQ? inside DP2 footprint: {len(in_dp2)}/{len(unique_leq)}")
    for u, dias, objs in in_dp2:
        print(f"  HIT {u['id']} ({u['otype']}) at ({u['ra']:.4f}, {u['dec']:.4f}): dp2.DiaObj={len(dias)}, dp2.Obj={len(objs)}")
        if len(dias) >= 2:
            for i in range(len(dias)):
                for j in range(i + 1, len(dias)):
                    ra_a, dec_a = float(dias[i]["ra"]), float(dias[i]["dec"])
                    ra_b, dec_b = float(dias[j]["ra"]), float(dias[j]["dec"])
                    sep = _ang_sep_arcsec(ra_a, dec_a, ra_b, dec_b)
                    oa = _fetch_nearest_dp2_object(service, ra_a, dec_a, radius_arcsec=1.5)
                    ob = _fetch_nearest_dp2_object(service, ra_b, dec_b, radius_arcsec=1.5)
                    ok, reason, _ = check_dp2_object_pair(oa, ob, sep)
                    print(f"    pair sep={sep:.2f}\" -> check_dp2_object_pair: ok={ok} ({reason})")
    return len(in_dp2)


def _simulate_drw(mjd: np.ndarray, tau_d: float, sigma_mag: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Ornstein-Uhlenbeck (DRW) simulation on sorted MJD timestamps."""
    y = np.zeros(len(mjd))
    y[0] = rng.normal(0.0, sigma_mag)
    for k in range(1, len(mjd)):
        dt = max(0.0, float(mjd[k] - mjd[k - 1]))
        a = math.exp(-dt / tau_d)
        y[k] = a * y[k - 1] + rng.normal(0.0, sigma_mag * math.sqrt(max(0.0, 1.0 - a * a)))
    return y


def _drw_to_rubin_df(mjd: np.ndarray, base_mag: float, drw: np.ndarray, rng: np.random.Generator, flux_scale: float = 1.0) -> pd.DataFrame:
    # Cycle through LSST bands g(1), r(2), i(3) with realistic quasar color offsets
    bands = np.array([1, 2, 3] * (len(mjd) // 3 + 1))[:len(mjd)]
    band_offset = np.where(bands == 1, 0.25, np.where(bands == 2, 0.0, -0.15))
    mag = base_mag + band_offset + drw + rng.normal(0.0, 0.02, len(mjd))
    flux = (10.0 ** (-0.4 * (mag - 25.0))) * flux_scale
    flux_err = flux * 0.02 * 0.4 * math.log(10.0)
    return pd.DataFrame({
        "mjd": mjd,
        "mag": mag,
        "mag_err": np.full(len(mjd), 0.02),
        "flux": flux,
        "flux_err": flux_err,
        "band": bands,
    })


def run_control_c_synthetic() -> None:
    print("\n" + "=" * 72)
    print("CONTROL C — SYNTHETIC POSITIVE & NEGATIVE CONTROLS (OFFLINE)")
    print("=" * 72)

    # ── C1: DP2 Object pair filter unit checks ───────────────────────────────
    qso_a = {"objectId": 1001, "g_mag": 20.30, "r_mag": 20.10, "i_mag": 19.95, "ext": 0.0}
    qso_b = {"objectId": 1002, "g_mag": 21.15, "r_mag": 20.90, "i_mag": 20.65, "ext": 0.0}
    ok, reason, meta = check_dp2_object_pair(qso_a, qso_b, 1.60)
    assert ok and reason == "OK" and meta["both_point"], f"C1a failed: {ok}, {reason}"
    print("  [PASS] C1a: Synthetic compact lensed quasar (1.6\") -> PASS")

    gal_a = {**qso_a, "ext": 1.0}
    gal_b = {**qso_b, "ext": 1.0}
    ok, reason, _ = check_dp2_object_pair(gal_a, gal_b, 1.20)
    assert (not ok) and reason == "both_extended_galaxies", f"C1b failed: {ok}, {reason}"
    print("  [PASS] C1b: Synthetic galaxy-galaxy artifact (ext=1.0, 1.0) -> FAIL (both_extended_galaxies)")

    ok, reason, _ = check_dp2_object_pair(qso_a, qso_a, 0.90)
    assert (not ok) and reason == "same_dp2_object", f"C1c failed: {ok}, {reason}"
    print("  [PASS] C1c: Synthetic split nucleus (same objectId) -> FAIL (same_dp2_object)")

    ok, reason, _ = check_dp2_object_pair(qso_a, qso_b, 0.40)
    assert (not ok) and reason == "sep_outside_window", f"C1d failed: {ok}, {reason}"
    print("  [PASS] C1d: Synthetic sub-PSF pair (0.4\") -> FAIL (sep_outside_window)")

    # ── C2: 18-day Rubin-cadence DRW quasar under SETTINGS_RUBIN (2d bins) ──
    old_settings = rubin_survey_v3.SETTINGS
    try:
        rubin_survey_v3.SETTINGS = SETTINGS_RUBIN

        rng = np.random.default_rng(42)
        t_a = np.sort(np.arange(61000.0, 61300.0, 2.5) + rng.uniform(-0.3, 0.3, 120))
        t_b = np.sort(np.arange(61000.0, 61300.0, 2.5) + rng.uniform(-0.3, 0.3, 120))
        true_lag = 18.0
        # Generate one continuous DRW realization over both shifted & unshifted epochs
        t_all = np.concatenate([t_a, t_b + true_lag])
        order = np.argsort(t_all)
        drw_all = _simulate_drw(t_all[order], tau_d=40.0, sigma_mag=0.25, rng=rng)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        drw_a = drw_all[inv[:len(t_a)]]
        drw_b = drw_all[inv[len(t_a):]]

        lc_a = _drw_to_rubin_df(t_a, 20.0, drw_a, rng, flux_scale=1.0)
        lc_b = _drw_to_rubin_df(t_b, 20.0, drw_b, rng, flux_scale=0.65)
        res = rubin_survey_v3.score_pair(lc_a, lc_b, "SYN_QSO_A", "SYN_QSO_B", sep_arcsec=1.6)
        lag = res["best_lag"]
        rungs = res["rungs"]
        passed_rungs = [k for k in ("rung1", "rung2", "rung4", "rung5") if rungs.get(k, {}).get("passed")]
        print(f"  C2 (18.0d DRW Rubin 2d-bin): best_lag={lag:.1f}d, rungs_passed={res['rungs_passed']}/6, R1/2/4/5={passed_rungs}")
        assert lag is not None and 14.0 <= lag <= 22.0, f"C2 lag out of range: {lag}"
        assert res["rungs_passed"] >= 4, f"C2 rungs_passed too low: {res['rungs_passed']}"
        for rk in ("rung1", "rung2", "rung4"):
            assert rungs.get(rk, {}).get("passed"), f"C2 {rk} failed: {rungs.get(rk)}"
        # An un-microlensed 0.02-mag-noise twin naturally has short_r > 0.50, so Rung 5's
        # microlensing decorrelation cut (short_r < 0.50) isn't expected to trigger without microlensing.
        assert rungs.get("rung5", {}).get("long_r", 0.0) > 0.45, f"C2 rung5 long_r too low: {rungs.get('rung5')}"
        print("  [PASS] C2: 18-day Rubin 2d-bin ZDCF recovered cleanly (R1/R2/R4 PASS, R5 long_r > 0.45)")

        # ── C3: Seasonal-gap negative control (Season 1 burst + 240d gap + Season 2) ──
        rng1 = np.random.default_rng(101)
        rng2 = np.random.default_rng(202)
        s1_a = np.sort(rng1.uniform(61090.0, 61100.0, 100))
        s2_a = np.sort(rng1.uniform(61343.0, 61375.0, 20))
        mjd_a = np.concatenate([s1_a, s2_a])
        s1_b = np.sort(rng2.uniform(61090.0, 61100.0, 100))
        s2_b = np.sort(rng2.uniform(61343.0, 61375.0, 20))
        mjd_b = np.concatenate([s1_b, s2_b])

        drw1 = _simulate_drw(mjd_a, tau_d=40.0, sigma_mag=0.25, rng=rng1)
        drw2 = _simulate_drw(mjd_b, tau_d=40.0, sigma_mag=0.25, rng=rng2)
        lc_gap_a = _drw_to_rubin_df(mjd_a, 20.0, drw1, rng1)
        lc_gap_b = _drw_to_rubin_df(mjd_b, 20.5, drw2, rng2)

        res_gap = rubin_survey_v3.score_pair(lc_gap_a, lc_gap_b, "GAP_A", "GAP_B", sep_arcsec=2.5)
        r_gap = res_gap["rungs"]
        print(f"  C3 (uncorrelated seasonal-gap burst): R2={r_gap.get('rung2',{}).get('passed')}, R4={r_gap.get('rung4',{}).get('passed')}, R5={r_gap.get('rung5',{}).get('passed')}")
        for rk in ("rung2", "rung4", "rung5"):
            assert not r_gap.get(rk, {}).get("passed"), f"C3 {rk} unexpectedly passed on seasonal gap: {r_gap.get(rk)}"
        print("  [PASS] C3: Seasonal-gap interpolation guard rejected Rungs 2, 4, and 5")
    finally:
        rubin_survey_v3.SETTINGS = old_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="DP2 negative, footprint, and synthetic controls.")
    parser.add_argument("--offline-only", action="store_true", help="Run only offline Control C synthetic tests")
    args = parser.parse_args()

    if args.offline_only:
        run_control_c_synthetic()
        print("\n" + "=" * 72)
        print("✓ All offline synthetic controls (C1/C2/C3) passed.")
        return 0

    service = get_tap_service()
    lasair_rows = _fetch_lasair_1053_rows()
    print(f"Fetched {len(lasair_rows)} associations from Lasair watchlist 1053 (LaStBeRu).")

    ctrl_a_ok = run_control_a_lasair_negative(service, lasair_rows)
    run_control_b_simbad_leq(service, lasair_rows)
    run_control_c_synthetic()

    print("\n" + "=" * 72)
    if not ctrl_a_ok:
        print("WARNING: Control A had >=1 unexpected survivor(s) — review output above.")
        return 1
    print("✓ All DP2 negative, footprint, and synthetic positive controls passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
