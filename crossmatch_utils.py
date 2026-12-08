"""
crossmatch_utils.py
───────────────────
Fast external cross-matches shared by dp2_compact_lens_finder.py and
vet_lens_candidates.py. All services are public and need no account.

  Gaia DR4   via TAP at ARI Heidelberg, then the ESA archive (DR4 released
             2026-12-02; VizieR has no DR4 yet). If both fail, gaia_cone()
             falls back to Gaia DR3 on the Harvard VizieR mirror, as before.
             Each row says which release and service answered. Set
             GAIA_RELEASE=dr3 in the environment to force the old behaviour.
             DR4 positions are at epoch J2017.5 (DR3: J2016.0).
  GravLens   Gaia DR4 lensed-quasar catalogue (gaiadr4.grav_lens_*), see
             gravlens_cone(). Added 2026-12-07.
  SIMBAD     via the Harvard TAP mirror (the CDS host returned 404 / timed
             out from the RSP on 2026-12-02).

Why Gaia matters here: a star with measurable proper motion leaves dipole
residuals in difference images, which DP2 records as "variability". On
2026-12-02 every bright sub-arcsecond "double" from the two-PSF fit turned
out to be moving stars (10 of 36 LENS-LIKE verdicts).
"""
import csv
import io
import math
import os
import time
import urllib.parse
import urllib.request

import numpy as np

GAIA_ASU = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"          # DR3 fallback only
GAIA_TAP = [("ARI", "https://gaia.ari.uni-heidelberg.de/tap/sync"),     # tried in order
            ("ESA", "https://gea.esac.esa.int/tap-server/tap/sync")]
GAIA_RELEASE = os.environ.get("GAIA_RELEASE", "dr4").lower()
SIMBAD_TAP = "https://simbad.harvard.edu/simbad/sim-tap/sync"
STAR_SNR = 5.0           # parallax or proper motion detected at > 5 sigma -> star

GALAXY_OTYPES = {"G", "GiG", "GiC", "BiC", "GiP", "IG", "PaG", "SBG", "LSB", "EmG",
                 "H2G", "bCG", "rG", "GrG", "ClG", "CGG", "SyG", "LeG"}
LENS_OTYPES = {"LeQ", "LeI", "LeG", "gLS", "gLe", "Lev", "LensedQ"}


def _get(url, timeout=60, tries=3):
    last = None
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8", "replace")
        except Exception as exc:       # transient network errors: back off and retry
            last = exc
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"request failed after {tries} tries: {last}")


def _f(s):
    s = (s or "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _tap_csv(query, timeout=120):
    """Run ADQL on the first Gaia TAP service that answers: (rows as dicts, service name)."""
    body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                   "MAXREC": "500000", "QUERY": query}).encode()
    last = None
    for name, url in GAIA_TAP:
        try:
            txt = urllib.request.urlopen(urllib.request.Request(url, data=body),
                                         timeout=timeout).read().decode("utf-8", "replace")
            if "QUERY_STATUS" in txt[:3000] and "ERROR" in txt[:3000]:
                raise RuntimeError(txt[:300])
            return list(csv.DictReader(io.StringIO(txt))), name
        except Exception as exc:       # try the next service
            last = f"{name}: {exc}"
            time.sleep(2)
    raise RuntimeError(f"all Gaia TAP services failed ({last})")


def _star_row(ra, dec, sra, sdec, g, plx, eplx, pmra, epmra, pmde, epmde):
    plx_snr = abs(plx) / eplx if eplx > 0 else 0.0
    pm = math.hypot(pmra, pmde)
    epm = math.hypot(epmra, epmde)
    pm_snr = pm / epm if epm > 0 and math.isfinite(pm) else 0.0
    d = 3600 * math.hypot((sra - ra) * math.cos(math.radians(dec)), sdec - dec)
    return {"ra": sra, "dec": sdec, "gmag": g, "plx_snr": plx_snr,
            "pm": pm, "pm_snr": pm_snr,
            "is_star": bool(plx_snr > STAR_SNR or pm_snr > STAR_SNR),
            "dist_arcsec": d}


def _gaia_cone_dr4(ra, dec, radius_deg, timeout):
    q = (f"SELECT ra, dec, phot_g_mean_mag, parallax, parallax_error, "
         f"pmra, pmra_error, pmdec, pmdec_error FROM gaiadr4.gaia_source "
         f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_deg}))")
    rows, service = _tap_csv(q, timeout=timeout)
    out = []
    for r in rows:
        v = [_f(r.get(k)) for k in ("ra", "dec", "phot_g_mean_mag", "parallax", "parallax_error",
                                    "pmra", "pmra_error", "pmdec", "pmdec_error")]
        row = _star_row(ra, dec, *v)
        row.update(release="DR4", service=service)
        out.append(row)
    return out


def _gaia_cone_dr3(ra, dec, radius_deg, timeout):
    """The original DR3 query on the Harvard VizieR mirror (unchanged)."""
    url = (f"{GAIA_ASU}?-source=I/355/gaiadr3&-c={ra}%20{dec}&-c.rd={radius_deg}"
           "&-out=RA_ICRS,DE_ICRS,Gmag,Plx,e_Plx,pmRA,e_pmRA,pmDE,e_pmDE&-out.max=unlimited")
    lines = [l for l in _get(url, timeout=timeout).splitlines() if l and not l.startswith("#")]
    out = []
    for l in lines[3:]:                        # header, units, dashes
        c = l.split("\t")
        if len(c) < 9:
            continue
        row = _star_row(ra, dec, *map(_f, c[:9]))
        row.update(release="DR3", service="VizieR-Harvard")
        out.append(row)
    return out


def gaia_cone(ra, dec, radius_arcsec=None, radius_deg=None, timeout=120, release=None):
    """
    Gaia sources in a cone (DR4 by default, DR3 fallback). Returns list of dicts with
    ra, dec, gmag, plx_snr, pm, pm_snr, is_star, dist_arcsec (from cone centre),
    plus release ("DR4"/"DR3") and service.
    """
    radius_deg = radius_arcsec / 3600.0 if radius_arcsec is not None else radius_deg
    rel = (release or GAIA_RELEASE).lower()
    if rel == "dr4":
        try:
            return _gaia_cone_dr4(ra, dec, radius_deg, timeout)
        except Exception as exc:
            print(f"[crossmatch_utils] Gaia DR4 unavailable ({exc}); falling back to DR3")
    return _gaia_cone_dr3(ra, dec, radius_deg, timeout)


def gravlens_cone(ra, dec, radius_arcsec=5.0, timeout=120):
    """
    Gaia DR4 GravLens components in a cone, nearest first. Dicts: lens_source_id,
    gravlens_name, component_id, n_components, ra, dec, gmag, n_obs, is_quasar,
    z_qsoc (+ _lo/_hi), dist_arcsec. A second component a few tenths of an arcsec
    away with only 3-4 observations is usually noise: check n_obs.
    """
    q = (f"SELECT c.lens_source_id, c.name, c.component_id, c.n_components, c.ra, c.dec, "
         f"c.g_mag, c.n_obs, c.is_quasar, z.redshift_qsoc, z.redshift_qsoc_lower, "
         f"z.redshift_qsoc_upper, "
         f"DISTANCE(POINT('ICRS', c.ra, c.dec), POINT('ICRS', {ra}, {dec})) * 3600 AS d "
         f"FROM gaiadr4.grav_lens_component AS c "
         f"LEFT JOIN gaiadr4.grav_lens_redshift AS z ON z.source_id = c.lens_source_id "
         f"WHERE 1 = CONTAINS(POINT('ICRS', c.ra, c.dec), "
         f"CIRCLE('ICRS', {ra}, {dec}, {radius_arcsec / 3600}))")
    rows, _ = _tap_csv(q, timeout=timeout)
    out = [{"lens_source_id": r["lens_source_id"], "gravlens_name": r["name"],
            "component_id": int(_f(r["component_id"])), "n_components": int(_f(r["n_components"])),
            "ra": _f(r["ra"]), "dec": _f(r["dec"]), "gmag": _f(r["g_mag"]),
            "n_obs": int(_f(r["n_obs"])), "is_quasar": r["is_quasar"].strip() in ("1", "true", "True"),
            "z_qsoc": _f(r["redshift_qsoc"]), "z_qsoc_lo": _f(r["redshift_qsoc_lower"]),
            "z_qsoc_hi": _f(r["redshift_qsoc_upper"]), "dist_arcsec": _f(r["d"])} for r in rows]
    return sorted(out, key=lambda r: r["dist_arcsec"])


def gaia_star_positions(ra, dec, radius_deg):
    """(ra, dec) arrays of Gaia sources with significant parallax or proper motion."""
    stars = [s for s in gaia_cone(ra, dec, radius_deg=radius_deg) if s["is_star"]]
    return (np.array([s["ra"] for s in stars], float),
            np.array([s["dec"] for s in stars], float))


def simbad_cone(ra, dec, radius_arcsec=5.0, top=10, timeout=60):
    """SIMBAD objects in a cone: list of dicts main_id, otype, ra, dec, dist_arcsec."""
    q = (f"SELECT TOP {top} main_id, otype, ra, dec, "
         f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) * 3600 AS d FROM basic "
         f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_arcsec / 3600})) = 1")
    url = SIMBAD_TAP + "?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q})
    rows = list(csv.reader(io.StringIO(_get(url, timeout=timeout))))[1:]
    out = [{"main_id": r[0], "otype": r[1].strip(), "ra": _f(r[2]), "dec": _f(r[3]), "dist_arcsec": _f(r[4])}
           for r in rows if len(r) >= 5]
    return sorted(out, key=lambda r: r["dist_arcsec"])


def is_star_otype(otype):
    o = otype.strip()
    return o.endswith("*") or o in {"WD*", "PM*", "HPM", "EB*", "RR*", "LP*", "V*", "BD*", "**"}
