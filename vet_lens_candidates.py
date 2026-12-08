"""
vet_lens_candidates.py
──────────────────────
Vets LENS-LIKE verdicts from rsp_two_psf_fit.py (the overnight batch run).
Runs on your PC (needs internet; no accounts).

  1. Colour grade   both images of a lensed quasar have the same colour, so the
                    brightness difference must agree across g, r, i
                    (A: spread <= 0.4 mag, 3 bands, sep 0.9-3.0"; B: looser; C: rest)
  2. Gaia DR3       a star (parallax or proper motion > 5 sigma) at either
                    component -> REJECT (moving stars fake DIA variability)
  3. SIMBAD         known lens -> KNOWN_LENS; star -> REJECT;
                    catalogued galaxy at the companion's position -> REJECT
                    (a lensed image is never catalogued as a galaxy)
  4. Euclid Q1      nearest published Euclid Q1 strong-lens candidate (<= 10")
  5. Euclid images  cutout figure for every surviving candidate inside Euclid Q1
  6. Euclid measure for survivors inside Euclid coverage:
                    - two-point-source fit in VIS, Y, J, H (separation, angle, brightness
                      ratio, VIS sharpness: real quasar images are point-like, ~0.18")
                    - Euclid DR1 catalogue: point-like probability, slitless-spectroscopy
                      class, redshift and emission lines of each component
                    -> EUCLID verdict: STRONG / GOOD / WEAK / REJECT
     Calibrated on DES J0407-5006: Euclid gives z = 1.519/1.520 for its images
     (published 1.515), Halpha + Hbeta in both, point-like VIS images.
     Rubin's colour grade is unreliable below ~1" (EDFS-b_321, the best candidate
     of 2026-12-02, was grade C), so all grades are vetted by default.

Get the results file from the RSP: in the file browser open two_psf_results,
right-click results.csv -> Download, and save it in this project's outputs folder.

Usage:
  python vet_lens_candidates.py                                  # outputs/results.csv
  python vet_lens_candidates.py --results path/to/results.csv --grades A B C
Outputs:
  outputs/vetted_lens_candidates.csv
  outputs/euclid_vetted_candidates.png   (if any survivor is in Euclid Q1)
"""
import argparse
import math
import os
import re
import time
import urllib.request

import numpy as np
import pandas as pd

from crossmatch_utils import (GALAXY_OTYPES, LENS_OTYPES, gaia_cone, is_star_otype,
                              simbad_cone)

Q1_LENS_CAT_URL = ("https://zenodo.org/records/15025832/files/"
                   "q1_discovery_engine_lens_catalog.csv?download=1")
Q1_LENS_CAT = os.path.join("outputs", "cache", "euclid_q1_lens_catalog.csv")
COMP_MATCH_AS = 1.0      # star/galaxy counts as "at a component" within this radius
NEIGHBOUR_TOL_AS = 0.4   # catalogued galaxy this close to the companion's position = neighbour
BETWEEN_FRAC = 0.85      # ...but a galaxy nearer the target than 0.85 x sep lies BETWEEN the
                         # images: that is where a lens galaxy sits (DES J0407-5006's lens
                         # galaxy is catalogued 1.1" from the target, sep 1.71"), so keep it


def parse_band(cell):
    m = re.match(r"(\S+) sep=([\d.]+) dmag=([\d.]+) snr=([\d.]+)", str(cell))
    return (m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))) if m else (None,) + (np.nan,) * 3


def grade_rows(df):
    rows = []
    for _, r in df[df["verdict"].astype(str).str.startswith("LENS-LIKE")].iterrows():
        b = {band: parse_band(r.get(band)) for band in "gri"}
        dbl = [x for x in "gri" if b[x][0] == "DOUBLE"]
        seps = [b[x][1] for x in dbl]
        dmags = [b[x][2] for x in dbl]
        spread = round(max(dmags) - min(dmags), 2) if len(dmags) >= 2 else np.nan
        sep = round(float(np.mean(seps)), 2) if seps else np.nan
        if spread <= 0.4 and 0.9 <= sep <= 3.0 and len(dbl) == 3:
            grade = "A"
        elif spread <= 0.6 and 0.8 <= sep <= 3.2:
            grade = "B"
        else:
            grade = "C"
        comps = None
        if all(c in r and pd.notna(r.get(c)) for c in ("ra_a", "dec_a", "ra_b", "dec_b")):
            comps = [(float(r.ra_a), float(r.dec_a)), (float(r.ra_b), float(r.dec_b))]
        rows.append({"name": r["name"], "ra": float(r.ra), "dec": float(r.dec), "grade": grade,
                     "n_bands": len(dbl), "sep": sep, "colour_spread": spread,
                     "dmag": "/".join(f"{d:.1f}" for d in dmags), "comps": comps})
    return pd.DataFrame(rows)


def load_q1_lens_catalog():
    if not os.path.exists(Q1_LENS_CAT):
        os.makedirs(os.path.dirname(Q1_LENS_CAT), exist_ok=True)
        print("Downloading Euclid Q1 strong-lens candidate catalogue (Zenodo, ~0.4 MB)...")
        with urllib.request.urlopen(Q1_LENS_CAT_URL, timeout=120) as resp, open(Q1_LENS_CAT, "wb") as fh:
            fh.write(resp.read())
    return pd.read_csv(Q1_LENS_CAT)


def _dist(ra1, dec1, ra2, dec2):
    return 3600 * math.hypot((ra1 - ra2) * math.cos(math.radians(dec2)), dec1 - dec2)


def vet_one(c, q1cat):
    """Returns (status, reasons list, notes list)."""
    reasons, notes = [], []
    sep = c["sep"] if np.isfinite(c["sep"]) else 2.0
    comps = c["comps"]
    # ── Gaia ────────────────────────────────────────────────────────────
    try:
        gs = gaia_cone(c["ra"], c["dec"], radius_arcsec=round(sep + 2.0, 1))
        for s in gs:
            if comps:
                near = min(_dist(s["ra"], s["dec"], *p) for p in comps) <= COMP_MATCH_AS
            else:
                near = s["dist_arcsec"] <= sep + 1.2
            if near and s["is_star"]:
                reasons.append(f"Gaia star G={s['gmag']:.1f} pm={s['pm']:.1f}mas/yr ({s['pm_snr']:.0f}sig)")
            elif near:
                notes.append(f"Gaia src G={s['gmag']:.1f} consistent w/ extragalactic")
    except Exception as exc:
        notes.append(f"Gaia unavailable ({str(exc)[:50]})")
    # ── SIMBAD ──────────────────────────────────────────────────────────
    known = False
    try:
        for o in simbad_cone(c["ra"], c["dec"], radius_arcsec=max(5.0, sep + 2.0)):
            d, ot = o["dist_arcsec"], o["otype"]
            if ot in LENS_OTYPES and d <= sep + 1.5:
                known = True
                notes.append(f"SIMBAD lens: {o['main_id']} ({ot})")
                continue
            if comps:
                d_a = _dist(o["ra"], o["dec"], *comps[0])
                d_b = _dist(o["ra"], o["dec"], *comps[1])
                at_star = min(d_a, d_b) <= COMP_MATCH_AS
                at_companion = d_b <= NEIGHBOUR_TOL_AS and d_a >= BETWEEN_FRAC * sep
            else:
                at_star = d <= sep + 1.0
                at_companion = d >= BETWEEN_FRAC * sep and abs(d - sep) <= NEIGHBOUR_TOL_AS
            if is_star_otype(ot) and at_star:
                reasons.append(f"SIMBAD star {o['main_id']} ({ot}, {d:.1f}\")")
            elif ot in GALAXY_OTYPES and at_companion:
                reasons.append(f"catalogued galaxy at companion position: {o['main_id']} ({ot}, {d:.1f}\")")
            elif ot in GALAXY_OTYPES and d < BETWEEN_FRAC * sep:
                notes.append(f"galaxy BETWEEN the images (possible lens galaxy): {o['main_id']} ({ot}, {d:.1f}\")")
            elif d <= 1.0:
                notes.append(f"SIMBAD: {o['main_id']} ({ot})")
    except Exception as exc:
        notes.append(f"SIMBAD unavailable ({str(exc)[:50]})")
    # ── Euclid Q1 published lens candidates ─────────────────────────────
    if q1cat is not None and len(q1cat):
        dq = 3600 * np.hypot((q1cat.right_ascension - c["ra"]) * math.cos(math.radians(c["dec"])),
                             q1cat.declination - c["dec"])
        j = int(np.argmin(dq.values))
        if dq.iloc[j] <= 10.0:
            notes.append(f"Euclid Q1 lens candidate {q1cat.id_str.iloc[j]} grade {q1cat.grade.iloc[j]} ({dq.iloc[j]:.1f}\")")
    status = "KNOWN_LENS" if known else ("REJECT" if reasons else "CANDIDATE")
    return status, reasons, notes


def euclid_assess(c):
    """Euclid multi-band fit + DR1 catalogue/spectroscopy for one survivor (None if not covered)."""
    from euclid_check import euclid_dr1_components, euclid_measure, shared_lines
    meas = euclid_measure(c["ra"], c["dec"])
    if meas is None:
        return None
    sm = meas["summary"]
    res = {"euclid_sep": round(sm.get("sep_mean", np.nan), 2), "euclid_pa_spread": round(sm.get("pa_spread", np.nan), 1),
           "euclid_dmag_range": round(sm.get("dmag_range", np.nan), 2), "euclid_vis_fwhm": round(sm.get("vis_fwhm", np.nan), 2)}
    evid, against = [], []
    if sm.get("consistent_geometry"):
        evid.append(f"same separation/angle in {len(meas['bands'])} Euclid bands")
    else:
        against.append("separation/angle differ between Euclid bands")
    if sm.get("point_like_vis"):
        evid.append(f"point-like in VIS (FWHM {sm['vis_fwhm']:.2f}\")")
    elif np.isfinite(sm.get("vis_fwhm", np.nan)):
        against.append(f"components resolved in VIS (FWHM {sm['vis_fwhm']:.2f}\") -> galaxies")
    comps = [x for x in euclid_dr1_components(c["ra"], c["dec"], radius_arcsec=max(2.5, (c["sep"] or 2) + 1.0))
             if x["dist_arcsec"] <= (c["sep"] if np.isfinite(c["sep"]) else 2.0) + 1.0]
    comps = sorted(comps, key=lambda x: x["vis_mag"])[:2]
    if len(comps) == 2:
        a, b = comps
        res.update({"euclid_z_a": a["z"], "euclid_z_b": b["z"], "euclid_class": f"{a['spe_class']}/{b['spe_class']}"})
        sh = shared_lines(a, b)
        res["euclid_shared_lines"] = "; ".join(f"{w}A ({n1}/{n2})" for w, n1, n2 in sh)
        both_z = np.isfinite(a["z"]) and np.isfinite(b["z"])
        any_qso = "qso" in (a["spe_class"], b["spe_class"])
        sep_e = sm.get("sep_mean", np.nan)
        if sh or (both_z and abs(a["z"] - b["z"]) <= 0.01):
            ztxt = (f"z={a['z']:.3f}/{b['z']:.3f}" + (f"; shared line at {sh[0][0]} A" if sh else ""))
            # Below ~1" the two slitless spectra overlap, so a galaxy with two clumps also gives
            # "the same redshift". Count it only when Euclid sees a quasar spectrum.
            if np.isfinite(sep_e) and sep_e < 1.0 and not any_qso:
                res["euclid_note"] = f"same redshift ({ztxt}) but spectra overlap at {sep_e:.2f}\" and no QSO class"
            else:
                evid.append(f"same redshift ({ztxt})")
        elif both_z and abs(a["z"] - b["z"]) > 0.05:
            if min(a["z_rel"], b["z_rel"]) > 0.2:
                against.append(f"different redshifts z={a['z']:.3f}/{b['z']:.3f} -> chance pair")
            else:
                against.append(f"redshifts differ (z={a['z']:.3f}/{b['z']:.3f}, low reliability)")
        if a["spe_class"] == "qso" and b["spe_class"] == "qso":
            evid.append("both classified QSO by Euclid spectroscopy")
        if max(a["point_like_prob"], b["point_like_prob"]) < 0.5:
            against.append("DR1 catalogue: both components extended")
    else:
        res["euclid_class"] = f"{len(comps)} DR1 component(s)"
    if any("galaxies" in x or "chance pair" in x for x in against):
        verdict = "REJECT"
    elif len(evid) >= 3 and not against:
        verdict = "STRONG"
    elif len(evid) >= 2 and not against:
        verdict = "GOOD"
    else:
        verdict = "WEAK"
    res["euclid_verdict"] = verdict
    res["euclid_evidence"] = " | ".join(evid)
    res["euclid_against"] = " | ".join(against)
    return res


def main():
    ap = argparse.ArgumentParser(description="Vet two-PSF LENS-LIKE verdicts")
    ap.add_argument("--results", default=os.path.join("outputs", "results.csv"))
    ap.add_argument("--grades", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--no-euclid", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(a.results)
    print(f"{len(df)} fitted targets; verdicts: "
          f"{df['verdict'].astype(str).str.split(':').str[0].value_counts().to_dict()}")
    g = grade_rows(df)
    if g.empty:
        print("No LENS-LIKE verdicts.")
        return 0
    print(f"LENS-LIKE: {len(g)}  grades {g.grade.value_counts().to_dict()}  -> vetting {a.grades}")
    try:
        q1 = load_q1_lens_catalog()
    except Exception as exc:
        print(f"  (Euclid Q1 lens catalogue unavailable: {exc})")
        q1 = None
    out = []
    for _, c in g[g.grade.isin(a.grades)].sort_values(["grade", "colour_spread"]).iterrows():
        status, reasons, notes = vet_one(c, q1)
        out.append({**{k: c[k] for k in ("name", "ra", "dec", "grade", "n_bands", "sep", "colour_spread", "dmag")},
                    "status": status, "reasons": " | ".join(reasons), "notes": " | ".join(notes),
                    "comps": c["comps"]})
        mark = {"CANDIDATE": "**", "KNOWN_LENS": "KL", "REJECT": "  "}[status]
        print(f"{mark} {c['grade']} {c['name']:28s} sep={c['sep']:<5} spread={c['colour_spread']:<4} {status}")
        for x in reasons:
            print(f"        x {x}")
        for x in notes:
            print(f"        - {x}")
        time.sleep(0.2)
    res = pd.DataFrame(out)
    os.makedirs("outputs", exist_ok=True)
    res.drop(columns=["comps"]).to_csv(os.path.join("outputs", "vetted_lens_candidates.csv"), index=False)
    keep = res[res.status.isin(["CANDIDATE", "KNOWN_LENS"])]
    print(f"\n{len(keep)} survive ({(res.status == 'CANDIDATE').sum()} new candidates, "
          f"{(res.status == 'KNOWN_LENS').sum()} known lenses); "
          f"{(res.status == 'REJECT').sum()} rejected. Saved outputs/vetted_lens_candidates.csv")
    if len(keep) and not a.no_euclid:
        print("\nEuclid measurements for survivors (multi-band fit + DR1 catalogue/spectra):")
        for i, r in keep.iterrows():
            try:
                e = euclid_assess(r)
            except Exception as exc:
                e = {"euclid_verdict": f"error: {str(exc)[:60]}"}
            if e is None:
                continue
            for k, v in e.items():
                res.loc[i, k] = v
            print(f"  {e.get('euclid_verdict', '?'):7s} {r['name']:28s} sep={e.get('euclid_sep')}\" "
                  f"z={e.get('euclid_z_a', float('nan')):.3f}/{e.get('euclid_z_b', float('nan')):.3f} "
                  f"class={e.get('euclid_class', '-')}")
            if e.get("euclid_evidence"):
                print(f"          + {e['euclid_evidence']}")
            if e.get("euclid_against"):
                print(f"          - {e['euclid_against']}")
            if e.get("euclid_note"):
                print(f"          ~ {e['euclid_note']}")
        res.drop(columns=["comps"]).to_csv(os.path.join("outputs", "vetted_lens_candidates.csv"), index=False)
        from euclid_check import euclid_figure
        items = [{"name": r["name"], "ra": r.ra, "dec": r.dec, "comps": r.comps} for _, r in keep.iterrows()]
        png = os.path.join("outputs", "euclid_vetted_candidates.png")
        covered = euclid_figure(items, png)
        if covered:
            print(f"Euclid Q1 images for {len(covered)} survivor(s): {png}")
            print("  Real lensed-quasar images are sharp points; resolved/fuzzy components mean galaxies.")
        else:
            print("No survivors inside Euclid Q1 coverage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
