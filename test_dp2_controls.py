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
     - C3: Realistic Rubin seasons (~150 d + 240 d gap + ~150 d), statistical:
           20 unrelated DRW pairs (negatives) and 10 lagged pairs (positives)
           through the same chain weekly_sweep.py applies (rungs >= 4,
           lag_unc/|lag| <= 0.30, |lag| <= half baseline).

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
    check_blended_object,
    SIMBAD_TAP_URL,
    _ang_sep_arcsec,
    _check_gaia_star,
    _fetch_nearest_dp2_object,
    check_dp2_object_pair,
)
from rubin_settings_patch import SETTINGS_RUBIN
from rubin_tap_adapter import get_tap_service

LASAIR_1053_URL = "https://lasair.lsst.ac.uk/watchlists/1053/"

# Published geometry of known lensed quasars, used to tell whether a DP2 pair
# that passes the filters is the lensed images or a chance neighbour.
# key: substring of the SIMBAD main_id
KNOWN_LEQ_GEOMETRY = {
    "J1838-3427": {"sep": 1.0, "flux_ratio": 27.0, "ref": "Winn+2000 (astro-ph/0008036)"},
    "J0407-5006": {"sep": 1.68, "flux_ratio": 3.2, "ref": "Anguita+2018 (MNRAS 480, 5017)"},
}
SEP_MATCH_TOL_AS = 0.5
MAX_DMAG_RULE = 3.0


def _known_geometry(main_id: str):
    for key, geo in KNOWN_LEQ_GEOMETRY.items():
        if key in main_id:
            return geo
    return None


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
    real_positive = []
    blended_recovered = []
    for u, dias, objs in in_dp2:
        print(f"  HIT {u['id']} ({u['otype']}) at ({u['ra']:.4f}, {u['dec']:.4f}): dp2.DiaObj={len(dias)}, dp2.Obj={len(objs)}")
        geo = _known_geometry(u["id"])
        if geo:
            dmag_pub = 2.5 * math.log10(geo["flux_ratio"])
            print(f"    published: image sep {geo['sep']:.1f}\", flux ratio {geo['flux_ratio']:.0f}:1 "
                  f"(dmag {dmag_pub:.1f}) [{geo['ref']}]")
            if dmag_pub > MAX_DMAG_RULE:
                print(f"    -> NOT RECOVERABLE by current rules: dmag {dmag_pub:.1f} > {MAX_DMAG_RULE}")
        else:
            print("    published geometry unknown - add it to KNOWN_LEQ_GEOMETRY to verify any passing pair")
        if dias:
            best_dia = max(dias, key=lambda d: int(d["nDiaSources"]))
            bobj = _fetch_nearest_dp2_object(service, float(best_dia["ra"]), float(best_dia["dec"]), radius_arcsec=1.5)
            bdist = (_ang_sep_arcsec(float(best_dia["ra"]), float(best_dia["dec"]), bobj["ra"], bobj["dec"])
                     if bobj else 99.0)
            bok, bwhy = check_blended_object(bobj, int(best_dia["nDiaSources"]), bdist)
            tag = "  ==> RECOVERED by blended pre-selection (pixel fit decides)" if bok else ""
            if bok:
                blended_recovered.append(u["id"])
            print(f"    blended mode: nDIA={int(best_dia['nDiaSources'])} -> {bok} ({bwhy}){tag}")
        if len(dias) >= 2:
            for i in range(len(dias)):
                for j in range(i + 1, len(dias)):
                    ra_a, dec_a = float(dias[i]["ra"]), float(dias[i]["dec"])
                    ra_b, dec_b = float(dias[j]["ra"]), float(dias[j]["dec"])
                    sep = _ang_sep_arcsec(ra_a, dec_a, ra_b, dec_b)
                    oa = _fetch_nearest_dp2_object(service, ra_a, dec_a, radius_arcsec=1.5)
                    ob = _fetch_nearest_dp2_object(service, ra_b, dec_b, radius_arcsec=1.5)
                    ok, reason, _ = check_dp2_object_pair(oa, ob, sep)
                    verdict = ""
                    if ok and geo:
                        if abs(sep - geo["sep"]) <= SEP_MATCH_TOL_AS:
                            verdict = "  ==> REAL POSITIVE (matches published image separation)"
                            real_positive.append(u["id"])
                        else:
                            verdict = (f"  ==> CHANCE PAIR (published image sep {geo['sep']:.1f}\"; "
                                       "this pair is not the lensed images)")
                    elif ok:
                        verdict = "  ==> UNVERIFIED (no published geometry)"
                    print(f"    pair sep={sep:.2f}\" -> check_dp2_object_pair: ok={ok} ({reason}){verdict}")
    summary = ", ".join(real_positive) if real_positive else "NONE available yet"
    print(f"\nReal-data positive controls in DP2 (passing pair matches published geometry): "
          f"{len(real_positive)} - {summary}")
    bsum = ", ".join(blended_recovered) if blended_recovered else "none"
    print(f"Known lenses recovered by blended pre-selection: {len(blended_recovered)} - {bsum}")
    if not any("J0407-5006" in b for b in blended_recovered):
        print("  WARNING: DES J0407-5006 (visible double in DP2 coadds) NOT recovered by blended mode")
    return len(real_positive)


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

    # Blended mode, using the real DP2 values seen on 2026-12-01
    j0407 = {"objectId": 4807, "g_mag": 18.46, "r_mag": 18.10, "i_mag": 17.81, "ext": 1.0}
    ok, why = check_blended_object(j0407, 30, 0.1)
    assert ok, f"C1e failed: {why}"
    print("  [PASS] C1e: DES J0407-5006 DP2 values (ext=1, nDIA=30) -> blended pre-selection PASS")
    ok, why = check_blended_object({**j0407, "ext": 0.0}, 30, 0.1)
    assert not ok and why == "point_like", f"C1f failed: {why}"
    print("  [PASS] C1f: lone point-like quasar -> FAIL (point_like)")
    ok, why = check_blended_object({**j0407, "g_mag": 19.6}, 30, 0.1)
    assert not ok and why.startswith("red_g-r"), f"C1g failed: {why}"
    print("  [PASS] C1g: red galaxy colours (g-r 1.5) -> FAIL (red_g-r)")
    ok, why = check_blended_object(j0407, 2, 0.1)
    assert not ok and why.startswith("few_DIA"), f"C1h failed: {why}"
    print("  [PASS] C1h: weakly variable (nDIA=2) -> FAIL (few_DIA)")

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
        # Rung 5 now passes on shared long-term variability; microlensing is only a hint.
        assert rungs.get("rung5", {}).get("passed"), f"C2 rung5 failed on an ideal lensed pair: {rungs.get('rung5')}"
        print("  [PASS] C2: 18-day Rubin 2d-bin ZDCF recovered cleanly (R1/R2/R4/R5 PASS)")

        # ── C3: Realistic-season statistical control ─────────────────────────
        # Two ~150-day seasons separated by a 240-day gap, ~3-day cadence.
        # Negatives: independent DRW quasars (unrelated pair).
        # Positives: one DRW realisation seen twice with lag 15/30/60 d.
        # Both go through the chain weekly_sweep.py applies.
        def _seasons(rng):
            t = np.concatenate([np.arange(60900.0, 61050.0, 3.0), np.arange(61290.0, 61440.0, 3.0)])
            return np.sort(t + rng.uniform(-0.4, 0.4, len(t)))

        def _chain(res, lc_a, lc_b):
            lag = abs(res["best_lag"] or 0.0)
            unc = res.get("lag_uncertainty") or 999.0
            span = min(np.ptp(lc_a["mjd"]), np.ptp(lc_b["mjd"]))
            rungs_ok = res["rungs_passed"] >= 4
            return rungs_ok, (rungs_ok and lag > 0 and unc / lag <= 0.30 and lag <= 0.5 * span)

        n_neg, n_pos = 20, 10
        neg_rungs = neg_chain = 0
        for k in range(n_neg):
            r1, r2 = np.random.default_rng(500 + k), np.random.default_rng(1500 + k)
            ta, tb = _seasons(r1), _seasons(r2)
            a = _drw_to_rubin_df(ta, 20.0, _simulate_drw(ta, 60.0, 0.25, r1), r1)
            b = _drw_to_rubin_df(tb, 20.4, _simulate_drw(tb, 60.0, 0.25, r2), r2)
            ro, co = _chain(rubin_survey_v3.score_pair(a, b, "NEG_A", "NEG_B", sep_arcsec=2.0), a, b)
            neg_rungs += ro
            neg_chain += co

        pos_chain, pos_lag_ok = 0, 0
        for k in range(n_pos):
            lag_true = (15.0, 30.0, 60.0)[k % 3]
            rng = np.random.default_rng(2500 + k)
            ta, tb = _seasons(rng), _seasons(rng)
            t_all = np.concatenate([ta, tb + lag_true])
            o = np.argsort(t_all)
            d = _simulate_drw(t_all[o], 60.0, 0.25, rng)
            inv = np.empty_like(o)
            inv[o] = np.arange(len(o))
            a = _drw_to_rubin_df(ta, 20.0, d[inv[:len(ta)]], rng)
            b = _drw_to_rubin_df(tb, 20.0, d[inv[len(ta):]], rng, flux_scale=0.6)
            res = rubin_survey_v3.score_pair(a, b, "POS_A", "POS_B", sep_arcsec=2.0)
            _, co = _chain(res, a, b)
            pos_chain += co
            pos_lag_ok += abs(abs(res["best_lag"] or 0) - lag_true) <= max(3.0, 0.15 * lag_true)

        print(f"  C3 negatives (unrelated): rungs>=4 alone {neg_rungs}/{n_neg}; full chain {neg_chain}/{n_neg}")
        print(f"  C3 positives (lag 15/30/60 d): full chain {pos_chain}/{n_pos}; lag within 15% {pos_lag_ok}/{n_pos}")
        if neg_rungs > n_neg // 2:
            print("  NOTE: the rung count alone does not separate unrelated pairs on Rubin seasons;")
            print("        lag precision and lag <= half baseline do the work.")
        assert neg_chain <= 3, f"C3 false-pass rate too high: {neg_chain}/{n_neg}"
        assert pos_chain >= 8, f"C3 true-pass rate too low: {pos_chain}/{n_pos}"
        assert pos_lag_ok >= 8, f"C3 lag recovery too poor: {pos_lag_ok}/{n_pos}"
        print(f"  [PASS] C3: realistic seasons — false pass {neg_chain}/{n_neg}, true pass {pos_chain}/{n_pos}")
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
