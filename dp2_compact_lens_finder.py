"""
dp2_compact_lens_finder.py
──────────────────────────
Phase 1 inverted-funnel finder: searches Rubin DP2 directly for compact
(0.7"-5.0") variable point-source pairs across the 6 Deep Drilling Fields
(ECDFS, COSMOS, XMM-LSS, ELAIS-S1, EDFS-a, EDFS-b), vets them against
dp2.Object morphology/magnitudes/colors, rejects Gaia DR3 foreground stars,
and cross-checks SIMBAD.

Modes (--mode):
  pairs    two separate variable point sources 0.7"-5" apart (original)
  blended  one bright EXTENDED, quasar-coloured, strongly variable object:
           compact lenses DP2 merged into one catalog entry (e.g. DES J0407-5006)
  both

Outputs:
  outputs/dp2_compact_candidates.csv   (pairs)
  outputs/dp2_blended_candidates.csv   (blended)
  Console shortlist + copy-pasteable `targets = [...]` for RSP cutouts
"""

import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from rubin_tap_adapter import get_tap_service

OUT_CSV = Path("outputs/dp2_compact_candidates.csv")

DDF_FIELDS = [
    ("ECDFS",    53.125, -28.10),
    ("COSMOS",  150.100,   2.20),
    ("XMM-LSS",  35.700,  -4.75),
    ("ELAIS-S1",  9.450, -44.00),
    ("EDFS-a",   58.900, -49.30),
    ("EDFS-b",   63.600, -47.60),
]

SEARCH_RADIUS_DEG = 0.8
MIN_NDIA_SOURCES = 15
MIN_SEP_ARCSEC = 0.7
MAX_SEP_ARCSEC = 5.0
LSST_ZP_NJY = 31.4
SIMBAD_TAP_URL = "https://simbad.harvard.edu/simbad/sim-tap/sync"
VIZIER_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    cos_d = np.cos(dec)
    return np.column_stack([cos_d * np.cos(ra), cos_d * np.sin(ra), np.sin(dec)])


def _ang_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    cos_d = math.cos(math.radians(0.5 * (dec1 + dec2)))
    return math.hypot((ra1 - ra2) * cos_d * 3600.0, (dec1 - dec2) * 3600.0)


def _njy_to_mag(flux_val) -> float:
    if flux_val is None:
        return float("nan")
    try:
        f = float(flux_val)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(f) or f <= 0.0:
        return float("nan")
    return LSST_ZP_NJY - 2.5 * math.log10(f)


def _fetch_nearest_dp2_object(service, ra: float, dec: float, radius_arcsec: float = 1.5) -> Optional[dict]:
    r_deg = radius_arcsec / 3600.0
    adql = f"""
        SELECT TOP 5
            objectId, coord_ra, coord_dec,
            g_psfFlux, r_psfFlux, i_psfFlux,
            refExtendedness, r_extendedness
        FROM dp2.Object
        WHERE CONTAINS(
            POINT('ICRS', coord_ra, coord_dec),
            CIRCLE('ICRS', {ra}, {dec}, {r_deg})
        ) = 1
          AND r_psfFlux > 0
    """.strip()
    rows = list(service.search(adql, maxrec=10))
    if not rows:
        return None
    best = None
    best_dist = 1e9
    for row in rows:
        d = _ang_sep_arcsec(ra, dec, float(row["coord_ra"]), float(row["coord_dec"]))
        if d < best_dist:
            best_dist = d
            best = row
    if best is None:
        return None

    ext_val = best["refExtendedness"]
    if ext_val is None or (isinstance(ext_val, float) and math.isnan(ext_val)):
        ext_val = best["r_extendedness"]
    try:
        ext = float(ext_val) if ext_val is not None else float("nan")
    except (TypeError, ValueError):
        ext = float("nan")

    return {
        "objectId": int(best["objectId"]),
        "ra": float(best["coord_ra"]),
        "dec": float(best["coord_dec"]),
        "g_mag": _njy_to_mag(best["g_psfFlux"]),
        "r_mag": _njy_to_mag(best["r_psfFlux"]),
        "i_mag": _njy_to_mag(best["i_psfFlux"]),
        "ext": ext,
    }


def _check_gaia_star(ra: float, dec: float, radius_arcsec: float = 3.0) -> tuple[bool, str]:
    """Query Gaia DR3 via VizieR; return (is_foreground_star, info_str)."""
    params = {
        "-source": "I/355/gaiadr3",
        "-c": f"{ra} {dec}",
        "-c.rs": str(radius_arcsec),
        "-out": "Source,Gmag,Plx,e_Plx,PM,pmRA,e_pmRA,pmDE,e_pmDE,RUWE",
        "-out.max": "3",
    }
    try:
        r = requests.get(VIZIER_URL, params=params, timeout=15)
        r.raise_for_status()
        lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
        # VizieR TSV has header (0), units (1), dashes (2), then data rows (3+)
        if len(lines) < 4:
            return False, "none"
        hdr = lines[0].split("\t")
        for data_line in lines[3:]:
            vals = data_line.split("\t")
            d = dict(zip(hdr, vals))

            def _f(key: str) -> float:
                v = d.get(key, "").strip()
                return float(v) if v else float("nan")

            plx, e_plx = _f("Plx"), _f("e_Plx")
            pm, e_pmra, e_pmde = _f("PM"), _f("e_pmRA"), _f("e_pmDE")
            gmag, ruwe = _f("Gmag"), _f("RUWE")

            plx_snr = abs(plx) / e_plx if (math.isfinite(plx) and math.isfinite(e_plx) and e_plx > 0) else 0.0
            e_pm = math.hypot(e_pmra, e_pmde) if (math.isfinite(e_pmra) and math.isfinite(e_pmde)) else float("nan")
            pm_snr = abs(pm) / e_pm if (math.isfinite(pm) and math.isfinite(e_pm) and e_pm > 0) else 0.0

            is_star = (plx_snr > 3.0) or (pm_snr > 3.0)
            info = f"G={gmag:.2f},plxSNR={plx_snr:.1f},pmSNR={pm_snr:.1f},RUWE={ruwe:.2f}"
            if is_star:
                return True, info
            return False, info
        return False, "none"
    except Exception as exc:
        return False, f"err:{exc}"


def _query_simbad_midpoint(ra: float, dec: float, radius_arcsec: float = 5.0) -> tuple[str, str]:
    r_deg = radius_arcsec / 3600.0
    adql = f"""
        SELECT TOP 5 main_id, otype, ra, dec
        FROM basic
        WHERE CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {ra}, {dec}, {r_deg})
        ) = 1
    """.strip()
    try:
        r = requests.post(
            SIMBAD_TAP_URL,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        rows = data.get("data", [])
        if not rows:
            return "", "NONE"
        cols = [c["name"] for c in data.get("metadata", [])]
        parsed = [dict(zip(cols, row)) for row in rows]
        parsed.sort(key=lambda d: _ang_sep_arcsec(ra, dec, float(d["ra"]), float(d["dec"])) if d.get("ra") is not None else 1e9)
        d = parsed[0]
        return str(d.get("main_id", "")), str(d.get("otype", "NONE"))
    except Exception as exc:
        return "", f"ERR:{exc}"


def check_dp2_object_pair(
    obj_a: Optional[dict],
    obj_b: Optional[dict],
    sep_arcsec: float,
) -> tuple[bool, str, dict]:
    """Pure DP2 Object pair filter (separation, distinct ID, mag/contrast, morphology, g-i color)."""
    if not (MIN_SEP_ARCSEC <= sep_arcsec <= MAX_SEP_ARCSEC):
        return False, "sep_outside_window", {}
    if obj_a is None or obj_b is None:
        return False, "missing_dp2_object", {}
    if obj_a["objectId"] == obj_b["objectId"]:
        return False, "same_dp2_object", {}

    r_a, r_b = obj_a["r_mag"], obj_b["r_mag"]
    if not (math.isfinite(r_a) and math.isfinite(r_b)):
        return False, "mag_or_dr_fail", {}
    if r_a > 23.0 or r_b > 23.0:
        return False, "mag_or_dr_fail", {}
    dr = abs(r_a - r_b)
    if dr > 2.5:
        return False, "mag_or_dr_fail", {}

    ext_a, ext_b = obj_a["ext"], obj_b["ext"]
    pt_a = math.isfinite(ext_a) and ext_a < 0.5
    pt_b = math.isfinite(ext_b) and ext_b < 0.5
    if not (pt_a or pt_b):
        return False, "both_extended_galaxies", {}
    both_point = bool(pt_a and pt_b)

    gi_a = (
        obj_a["g_mag"] - obj_a["i_mag"]
        if (math.isfinite(obj_a["g_mag"]) and math.isfinite(obj_a["i_mag"]))
        else float("nan")
    )
    gi_b = (
        obj_b["g_mag"] - obj_b["i_mag"]
        if (math.isfinite(obj_b["g_mag"]) and math.isfinite(obj_b["i_mag"]))
        else float("nan")
    )
    d_gi = abs(gi_a - gi_b) if (math.isfinite(gi_a) and math.isfinite(gi_b)) else float("nan")
    if math.isfinite(d_gi) and d_gi > 0.6:
        return False, "color_mismatch", {}

    return True, "OK", {
        "r_a": r_a,
        "r_b": r_b,
        "delta_r": dr,
        "delta_gi": d_gi,
        "both_point": both_point,
    }


# ══════════════════════════════════════════════════════════════════════════════
# BLENDED MODE — compact lenses the DP2 catalog merged into one object
# ══════════════════════════════════════════════════════════════════════════════
#
# DES J0407-5006 (images 1.68" apart, 1.25 mag) is resolved by eye in DP2
# coadds, but DP2 catalogs it as ONE extended object, and the fainter image
# has only 2 DIA detections. The pair search above therefore can't find it.
#
# Signature used here: a bright DP2 Object flagged EXTENDED, with quasar-like
# colours, sitting on a strongly variable DiaObject. A lone quasar should be
# point-like; a variable "extended" quasar is either a blended lens (what we
# want) or an AGN in a visible host galaxy (the main contaminant). This step is
# only a pre-selection: the two-point-source pixel fit in the RSP notebook
# (rsp_two_psf_fit cell) separates the two.

OUT_BLENDED_CSV = Path("outputs/dp2_blended_candidates.csv")
RSP_TARGETS_CSV = Path("rsp_targets/blended_candidates_r175.csv")   # committed; read by rsp_two_psf_fit.py
RSP_CONTROL_ROW = ("CONTROL_DES_J0407-5006", 61.7926, -50.1003)   # must come back LENS-LIKE
BLEND_MIN_NDIA = 15          # strongly variable
BLEND_MATCH_AS = 1.0         # DiaObject within 1" of the Object centroid
BLEND_R_BRIGHT = 17.5        # brighter: near-saturated stars wrongly flagged extended
                             # (212 of 871 pre-selections piled up at r 16-17 on 2026-12-01)
BLEND_R_FAINT = 22.5         # fainter than this: morphology unreliable
BLEND_MAX_GR = 0.6           # quasar-like colours (psf mags)
BLEND_MAX_RI = 0.6
BLEND_MIN_EXT = 0.5
BLEND_GAIA_MATCH_AS = 2.0     # Gaia star (parallax or proper motion > 5 sigma) within 2" -> reject.
                              # Moving stars leave dipole residuals that DP2 counts as variability;
                              # on 2026-12-02 they were 10 of 36 two-PSF "LENS-LIKE" verdicts.


def check_blended_object(obj: Optional[dict], ndia: int, dist_arcsec: float) -> tuple[bool, str]:
    """Pure pre-selection for a blended compact lens (see block comment)."""
    if obj is None:
        return False, "no_dp2_object"
    if ndia < BLEND_MIN_NDIA:
        return False, f"few_DIA({ndia})"
    if dist_arcsec > BLEND_MATCH_AS:
        return False, f"DIA_offset({dist_arcsec:.2f}\")"
    ext = obj.get("ext", float("nan"))
    if not (math.isfinite(ext) and ext >= BLEND_MIN_EXT):
        return False, "point_like"
    r = obj.get("r_mag", float("nan"))
    if not (math.isfinite(r) and BLEND_R_BRIGHT <= r <= BLEND_R_FAINT):
        return False, "mag_range"
    g, i = obj.get("g_mag", float("nan")), obj.get("i_mag", float("nan"))
    if math.isfinite(g) and g - r > BLEND_MAX_GR:
        return False, f"red_g-r({g - r:.2f})"
    if math.isfinite(i) and r - i > BLEND_MAX_RI:
        return False, f"red_r-i({r - i:.2f})"
    return True, "OK"


def _tap_query(service, adql: str, maxrec: int, label: str = ""):
    """
    TAP query that survives a busy server: up to 2 sync retries, then the
    async endpoint (no sync time limit). Raises only if all attempts fail.
    """
    last = None
    for attempt in range(3):
        try:
            return service.search(adql, maxrec=maxrec)
        except Exception as exc:
            last = exc
            msg = str(exc).lower()
            if "timeout" not in msg and "timed out" not in msg and "503" not in msg:
                raise
            print(f"    {label}: sync query timed out (attempt {attempt + 1}/3)", flush=True)
            time.sleep(5 * (attempt + 1))
    print(f"    {label}: switching to async query...", flush=True)
    try:
        return service.run_async(adql, maxrec=maxrec)
    except Exception as exc:
        raise RuntimeError(f"{label}: TAP query failed after retries ({last}); async: {exc}")


def main_blended(fields=None, use_gaia: bool = True, top_n: int = 30) -> int:
    service = get_tap_service()
    OUT_BLENDED_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or DDF_FIELDS
    flux_faint = 10 ** (-0.4 * (BLEND_R_FAINT - LSST_ZP_NJY))
    flux_bright = 10 ** (-0.4 * (BLEND_R_BRIGHT - LSST_ZP_NJY))
    match_chord = 2.0 * math.sin(math.radians(BLEND_MATCH_AS / 3600.0) / 2.0)

    print("=" * 70)
    print("DP2 BLENDED-LENS PRE-SELECTION (variable + extended + quasar colours)")
    print("=" * 70)
    rows, skipped = [], []
    for field_name, f_ra, f_dec in fields:
        t0 = time.time()
        cone = f"CIRCLE('ICRS', {f_ra}, {f_dec}, {SEARCH_RADIUS_DEG})"
        try:
            dres = _tap_query(
                service,
                f"SELECT diaObjectId, ra, dec, nDiaSources FROM dp2.DiaObject "
                f"WHERE CONTAINS(POINT('ICRS', ra, dec), {cone}) = 1 AND nDiaSources >= {BLEND_MIN_NDIA}",
                50000, f"{field_name} DiaObject")
            ores = _tap_query(
                service,
                f"SELECT objectId, coord_ra, coord_dec, g_psfFlux, r_psfFlux, i_psfFlux, "
                f"refExtendedness, r_extendedness FROM dp2.Object "
                f"WHERE CONTAINS(POINT('ICRS', coord_ra, coord_dec), {cone}) = 1 "
                f"AND r_psfFlux >= {flux_faint:.1f} AND r_psfFlux <= {flux_bright:.1f} "
                f"AND refExtendedness >= {BLEND_MIN_EXT}",
                100000, f"{field_name} Object")
        except Exception as exc:
            print(f"  {field_name:<10}  SKIPPED: {str(exc)[:160]}")
            skipped.append(field_name)
            continue
        if len(dres) == 0 or len(ores) == 0:
            print(f"  {field_name:<10}  DIA={len(dres):>6}  ext.Objects={len(ores):>6}  -> 0 ({time.time() - t0:.1f}s)")
            continue
        dtab, otab = dres.to_table(), ores.to_table()
        d_ra = np.asarray(dtab["ra"], float)
        d_dec = np.asarray(dtab["dec"], float)
        dtree = cKDTree(_radec_to_xyz(d_ra, d_dec))
        o_ra = np.asarray(otab["coord_ra"], float)
        o_dec = np.asarray(otab["coord_dec"], float)
        hits = dtree.query_ball_point(_radec_to_xyz(o_ra, o_dec), r=match_chord)
        n_pass, reasons = 0, {}
        gaia_tree, gaia_note = None, "off"
        if use_gaia:
            try:
                from crossmatch_utils import gaia_star_positions
                g_ra, g_dec = gaia_star_positions(f_ra, f_dec, SEARCH_RADIUS_DEG + 0.01)
                gaia_tree = cKDTree(_radec_to_xyz(g_ra, g_dec)) if len(g_ra) else None
                gaia_note = f"{len(g_ra)} Gaia stars"
            except Exception as exc:
                gaia_note = f"Gaia FAILED ({str(exc)[:60]}) - field unchecked"
        gaia_chord = 2.0 * math.sin(math.radians(BLEND_GAIA_MATCH_AS / 3600.0) / 2.0)
        for k, idxs in enumerate(hits):
            if not idxs:
                continue
            j = max(idxs, key=lambda m: int(dtab["nDiaSources"][m]))
            row = otab[k]
            ext_val = row["refExtendedness"]
            if np.ma.is_masked(ext_val) or ext_val is None:
                ext_val = row["r_extendedness"]
            obj = {
                "objectId": int(row["objectId"]),
                "g_mag": _njy_to_mag(row["g_psfFlux"]),
                "r_mag": _njy_to_mag(row["r_psfFlux"]),
                "i_mag": _njy_to_mag(row["i_psfFlux"]),
                "ext": float(ext_val) if not np.ma.is_masked(ext_val) and ext_val is not None else float("nan"),
            }
            dist = _ang_sep_arcsec(o_ra[k], o_dec[k], d_ra[j], d_dec[j])
            ok, why = check_blended_object(obj, int(dtab["nDiaSources"][j]), dist)
            if not ok:
                key = why.split("(")[0]
                reasons[key] = reasons.get(key, 0) + 1
                continue
            if gaia_tree is not None and gaia_tree.query_ball_point(
                    _radec_to_xyz(np.array([o_ra[k]]), np.array([o_dec[k]]))[0], r=gaia_chord):
                reasons["gaia_star"] = reasons.get("gaia_star", 0) + 1
                continue
            n_pass += 1
            rows.append({
                "gaia_checked": gaia_tree is not None or gaia_note.endswith("0 Gaia stars"),
                "field": field_name, "objectId": obj["objectId"],
                "diaObjectId": int(dtab["diaObjectId"][j]),
                "ra": round(float(o_ra[k]), 6), "dec": round(float(o_dec[k]), 6),
                "ndia": int(dtab["nDiaSources"][j]), "dia_offset_as": round(dist, 2),
                "r_mag": round(obj["r_mag"], 2),
                "g_r": round(obj["g_mag"] - obj["r_mag"], 2) if math.isfinite(obj["g_mag"]) else None,
                "r_i": round(obj["r_mag"] - obj["i_mag"], 2) if math.isfinite(obj["i_mag"]) else None,
                "ext": round(obj["ext"], 2),
            })
        print(f"  {field_name:<10}  DIA={len(dres):>6}  ext.Objects={len(ores):>6}  -> {n_pass} pre-selected "
              f"({time.time() - t0:.1f}s, {gaia_note})  rejected: {reasons}")

    cols = ["gaia_checked", "field", "objectId", "diaObjectId", "ra", "dec", "ndia",
            "dia_offset_as", "r_mag", "g_r", "r_i", "ext"]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.sort_values(["ndia", "r_mag"], ascending=[False, True]).reset_index(drop=True)
    df.to_csv(OUT_BLENDED_CSV, index=False)
    RSP_TARGETS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RSP_TARGETS_CSV.open("w", encoding="utf-8") as fh:
        fh.write("name,ra,dec\n")
        fh.write("%s,%s,%s\n" % RSP_CONTROL_ROW)
        for idx, r in df.iterrows():
            fh.write(f"{r['field']}_{idx + 1}_r{r['r_mag']:.1f}_n{r['ndia']},{r['ra']},{r['dec']}\n")
    print(f"  RSP batch target list ({len(df) + 1} incl. DES J0407 control): {RSP_TARGETS_CSV}")
    print(f"\n✓ {len(df)} blended-lens pre-selections saved to {OUT_BLENDED_CSV}")
    if skipped:
        print(f"  ⚠ Skipped after query failures: {', '.join(skipped)} — rerun later to include them")
    print("  Most are expected to be AGN in host galaxies; the RSP two-point-source fit decides.")
    if len(df):
        print("\n# Paste into an RSP notebook cell, then: %run -i ~/Project-Vera-Rubin/rsp_two_psf_fit.py")
        print("fit_targets = [")
        for idx, r in df.head(top_n).iterrows():
            print(f'    ("{r["field"]}_{idx + 1}_r{r["r_mag"]:.1f}", {r["ra"]}, {r["dec"]}),')
        print("]")
    return 0


def main() -> int:
    service = get_tap_service()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    max_chord = 2.0 * math.sin(math.radians(MAX_SEP_ARCSEC / 3600.0) / 2.0)
    raw_pairs = []

    print("=" * 70)
    print("DP2 COMPACT LENS FINDER (6 Rubin Deep Drilling Fields)")
    print("=" * 70)

    for field_name, f_ra, f_dec in DDF_FIELDS:
        t0 = time.time()
        q = f"""
            SELECT diaObjectId, ra, dec, nDiaSources
            FROM dp2.DiaObject
            WHERE CONTAINS(
                POINT('ICRS', ra, dec),
                CIRCLE('ICRS', {f_ra}, {f_dec}, {SEARCH_RADIUS_DEG})
            ) = 1
              AND nDiaSources >= {MIN_NDIA_SOURCES}
        """.strip()
        res = service.search(q, maxrec=50000)
        n_rows = len(res)
        elapsed = time.time() - t0
        warn = " [WARNING: hit maxrec=50000!]" if n_rows >= 50000 else ""
        if n_rows < 2:
            print(f"  {field_name:<10}  {n_rows:>6} DiaObjects ({elapsed:.1f}s){warn} -> 0 pairs")
            continue

        tab = res.to_table()
        ras = np.asarray(tab["ra"], dtype=float)
        decs = np.asarray(tab["dec"], dtype=float)
        oids = np.asarray(tab["diaObjectId"], dtype=np.int64)
        ndias = np.asarray(tab["nDiaSources"], dtype=int)

        xyz = _radec_to_xyz(ras, decs)
        tree = cKDTree(xyz)
        pairs_idx = tree.query_pairs(r=max_chord)

        field_pairs = 0
        for i, j in pairs_idx:
            sep = _ang_sep_arcsec(ras[i], decs[i], ras[j], decs[j])
            if MIN_SEP_ARCSEC <= sep <= MAX_SEP_ARCSEC:
                field_pairs += 1
                raw_pairs.append({
                    "field": field_name,
                    "dia_a": int(oids[i]),
                    "ra_a": float(ras[i]),
                    "dec_a": float(decs[i]),
                    "ndia_a": int(ndias[i]),
                    "dia_b": int(oids[j]),
                    "ra_b": float(ras[j]),
                    "dec_b": float(decs[j]),
                    "ndia_b": int(ndias[j]),
                    "sep_arcsec": sep,
                })
        print(f"  {field_name:<10}  {n_rows:>6} DiaObjects ({elapsed:.1f}s){warn} -> {field_pairs} pairs in {MIN_SEP_ARCSEC}\"–{MAX_SEP_ARCSEC}\"")

    print(f"\nTotal compact DiaObject pairs found: {len(raw_pairs)}")
    print("Bulk-fetching dp2.Object (r <= 23.0) per field for fast matching...\n")

    obj_lookup_by_field = {}
    obj_chord = 2.0 * math.sin(math.radians(1.5 / 3600.0) / 2.0)
    for field_name, f_ra, f_dec in DDF_FIELDS:
        if not any(p["field"] == field_name for p in raw_pairs):
            continue
        t0 = time.time()
        qo = f"""
            SELECT objectId, coord_ra, coord_dec,
                   g_psfFlux, r_psfFlux, i_psfFlux,
                   refExtendedness, r_extendedness
            FROM dp2.Object
            WHERE CONTAINS(
                POINT('ICRS', coord_ra, coord_dec),
                CIRCLE('ICRS', {f_ra}, {f_dec}, {SEARCH_RADIUS_DEG})
            ) = 1
              AND r_psfFlux >= 2290.867
        """.strip()
        ores = service.search(qo, maxrec=100000)
        n_obj = len(ores)
        print(f"  {field_name:<10}  {n_obj:>6} Objects r<=23 ({time.time() - t0:.1f}s)")
        if n_obj >= 100000 or n_obj == 0:
            obj_lookup_by_field[field_name] = None
            continue
        otab = ores.to_table()
        o_ras = np.asarray(otab["coord_ra"], dtype=float)
        o_decs = np.asarray(otab["coord_dec"], dtype=float)
        otree = cKDTree(_radec_to_xyz(o_ras, o_decs))
        obj_lookup_by_field[field_name] = (otab, o_ras, o_decs, otree)

    def _fast_nearest_obj(field_name: str, ra: float, dec: float) -> Optional[dict]:
        packed = obj_lookup_by_field.get(field_name)
        if packed is None:
            return _fetch_nearest_dp2_object(service, ra, dec)
        otab, o_ras, o_decs, otree = packed
        q_xyz = _radec_to_xyz(np.array([ra]), np.array([dec]))[0]
        idxs = otree.query_ball_point(q_xyz, r=obj_chord)
        if not idxs:
            return None
        best_idx = min(idxs, key=lambda k: _ang_sep_arcsec(ra, dec, float(o_ras[k]), float(o_decs[k])))
        row = otab[best_idx]
        ext_val = row["refExtendedness"]
        if ext_val is None or (isinstance(ext_val, float) and math.isnan(ext_val)):
            ext_val = row["r_extendedness"]
        try:
            ext = float(ext_val) if ext_val is not None and not np.ma.is_masked(ext_val) else float("nan")
        except (TypeError, ValueError):
            ext = float("nan")
        return {
            "objectId": int(row["objectId"]),
            "ra": float(row["coord_ra"]),
            "dec": float(row["coord_dec"]),
            "g_mag": _njy_to_mag(row["g_psfFlux"]),
            "r_mag": _njy_to_mag(row["r_psfFlux"]),
            "i_mag": _njy_to_mag(row["i_psfFlux"]),
            "ext": ext,
        }

    print("\nApplying dp2.Object morphology/magnitude/color cuts...")
    pre_vetted = []
    for p in raw_pairs:
        obj_a = _fast_nearest_obj(p["field"], p["ra_a"], p["dec_a"])
        obj_b = _fast_nearest_obj(p["field"], p["ra_b"], p["dec_b"])
        ok, _, meta = check_dp2_object_pair(obj_a, obj_b, p["sep_arcsec"])
        if not ok:
            continue
        pre_vetted.append((
            p, obj_a, obj_b,
            meta["r_a"], meta["r_b"], meta["delta_r"],
            obj_a["ext"], obj_b["ext"],
            meta["both_point"], meta["delta_gi"],
        ))

    # Deduplicate by canonical (min(obj_a, obj_b), max(obj_a, obj_b)), keeping highest min_ndia
    dedup_map = {}
    for item in pre_vetted:
        p, obj_a, obj_b = item[0], item[1], item[2]
        key = (min(obj_a["objectId"], obj_b["objectId"]), max(obj_a["objectId"], obj_b["objectId"]))
        min_ndia = min(p["ndia_a"], p["ndia_b"])
        if key not in dedup_map or min_ndia > min(dedup_map[key][0]["ndia_a"], dedup_map[key][0]["ndia_b"]):
            dedup_map[key] = item
    pre_vetted_unique = list(dedup_map.values())

    print(f"Pairs passing dp2.Object cuts: {len(pre_vetted)} ({len(pre_vetted_unique)} unique object pairs; checking Gaia DR3 + SIMBAD)...\n")
    candidates = []
    n_gaia_rejected = 0
    n_gaia_errors = 0
    for p, obj_a, obj_b, r_a, r_b, dr, ext_a, ext_b, both_point, d_gi in pre_vetted_unique:

        # Gaia DR3 foreground-star rejection
        star_a, gaia_a = _check_gaia_star(p["ra_a"], p["dec_a"])
        star_b, gaia_b = _check_gaia_star(p["ra_b"], p["dec_b"])
        if gaia_a.startswith("err:") or gaia_b.startswith("err:"):
            n_gaia_errors += 1
        if star_a or star_b:
            n_gaia_rejected += 1
            continue

        mid_ra = 0.5 * (p["ra_a"] + p["ra_b"])
        mid_dec = 0.5 * (p["dec_a"] + p["dec_b"])
        sim_id, sim_otype = _query_simbad_midpoint(mid_ra, mid_dec)
        time.sleep(0.15)

        candidates.append({
            "field": p["field"],
            "dia_a": p["dia_a"],
            "dia_b": p["dia_b"],
            "obj_a": obj_a["objectId"],
            "obj_b": obj_b["objectId"],
            "ra_a": round(p["ra_a"], 6),
            "dec_a": round(p["dec_a"], 6),
            "ra_b": round(p["ra_b"], 6),
            "dec_b": round(p["dec_b"], 6),
            "mid_ra": round(mid_ra, 6),
            "mid_dec": round(mid_dec, 6),
            "sep_arcsec": round(p["sep_arcsec"], 3),
            "ndia_a": p["ndia_a"],
            "ndia_b": p["ndia_b"],
            "min_ndia": min(p["ndia_a"], p["ndia_b"]),
            "r_a": round(r_a, 2),
            "r_b": round(r_b, 2),
            "delta_r": round(dr, 2),
            "delta_gi": round(d_gi, 2) if math.isfinite(d_gi) else None,
            "ext_a": round(ext_a, 2) if math.isfinite(ext_a) else None,
            "ext_b": round(ext_b, 2) if math.isfinite(ext_b) else None,
            "both_point": both_point,
            "gaia_a": gaia_a,
            "gaia_b": gaia_b,
            "simbad_id": sim_id,
            "simbad_otype": sim_otype,
        })

    if not candidates:
        pd.DataFrame(columns=[
            "field", "dia_a", "dia_b", "obj_a", "obj_b", "ra_a", "dec_a",
            "ra_b", "dec_b", "mid_ra", "mid_dec", "sep_arcsec", "ndia_a",
            "ndia_b", "min_ndia", "r_a", "r_b", "delta_r", "delta_gi",
            "ext_a", "ext_b", "both_point", "gaia_a", "gaia_b",
            "simbad_id", "simbad_otype",
        ]).to_csv(OUT_CSV, index=False)
        print(f"Gaia DR3 rejected {n_gaia_rejected} foreground star pair(s) (errors={n_gaia_errors}).")
        print("0 candidates survived all DP2 + Gaia filters.")
        print(f"Saved empty table to {OUT_CSV}")
        return 0

    df = pd.DataFrame(candidates)
    df["_unlisted"] = df["simbad_id"].fillna("").eq("")
    df = df.sort_values(
        by=["both_point", "_unlisted", "min_ndia"],
        ascending=[False, False, False],
    ).drop(columns=["_unlisted"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"Gaia DR3 rejected {n_gaia_rejected} foreground star pair(s) (errors={n_gaia_errors}).")
    print(f"✓ Surviving candidates: {len(df)} (saved to {OUT_CSV})\n")
    show_cols = [
        "field", "mid_ra", "mid_dec", "sep_arcsec", "ndia_a", "ndia_b",
        "r_a", "r_b", "delta_gi", "both_point", "simbad_id", "simbad_otype",
    ]
    print(df[show_cols].head(15).to_string(index=False))

    print("\n# Copy-paste into your RSP DP2 12\"x12\" cutout notebook:")
    print("targets = [")
    for idx, row in df.head(10).iterrows():
        label = f"{row['field']}_{idx+1}_sep{row['sep_arcsec']:.2f}"
        print(f'    ("{label}", {row["mid_ra"]}, {row["mid_dec"]}),')
    print("]")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="DP2 compact lens finder")
    ap.add_argument("--mode", choices=["pairs", "blended", "both"], default="pairs",
                    help="pairs: two separate variable point sources (original); "
                         "blended: variable + extended + quasar-coloured single objects; both")
    ap.add_argument("--no-gaia", action="store_true",
                    help="blended mode: skip the Gaia DR3 star check (not recommended: moving stars "
                         "were the largest false-positive class)")
    ap.add_argument("--top", type=int, default=30, help="blended mode: targets to print for RSP")
    a = ap.parse_args()
    rc = 0
    if a.mode in ("pairs", "both"):
        rc |= main()
    if a.mode in ("blended", "both"):
        rc |= main_blended(use_gaia=not a.no_gaia, top_n=a.top)
    raise SystemExit(rc)
