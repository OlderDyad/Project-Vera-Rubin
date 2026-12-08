"""
euclid_check.py
───────────────
High-resolution check of lens candidates with public Euclid Q1 images
(IRSA, no account). Euclid VIS has ~0.16" resolution, about 7x sharper than
Rubin: real lensed-quasar images look like sharp points (DES J0407-5006),
while AGN-in-host galaxies, compact galaxy pairs and nucleus+disk systems are
visibly resolved.

Euclid Q1 covers ~63 deg2 including the Euclid Deep Field South (the Rubin
EDFS fields), so EDFS candidates can be checked now; most others cannot yet.

Usage:
  python euclid_check.py --ra 58.82659 --dec -49.79607 --name EDFS-a_501
  python euclid_check.py --ra .. --dec .. --ra-b .. --dec-b ..    # mark both components

Library:
  from euclid_check import in_euclid_q1, euclid_figure
"""
import argparse
import gzip
import io
import urllib.request

import numpy as np

SIA_URL = ("https://irsa.ipac.caltech.edu/SIA?COLLECTION={coll}"
           "&POS=circle+{ra}+{dec}+0.0005&RESPONSEFORMAT=CSV")
# Q1 first (deep fields), then DR1 deep and wide mosaics (DR1 wide covers far more sky)
SIA_COLLECTIONS = ("euclid_DpdMerBksMosaic", "euclid_dr1_deep_DpdMerBksMosaic", "euclid_dr1_wide_DpdMerBksMosaic")
BANDS = (("VIS", "BGSUB-MOSAIC-VIS"), ("H", "BGSUB-MOSAIC-NIR-H"))          # figure
MEASURE_BANDS = (("VIS", "BGSUB-MOSAIC-VIS"), ("Y", "BGSUB-MOSAIC-NIR-Y"),
                 ("J", "BGSUB-MOSAIC-NIR-J"), ("H", "BGSUB-MOSAIC-NIR-H"))
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"


def euclid_tiles(ra, dec, timeout=60, bands=None):
    """{'VIS': url, 'H': url} for the Euclid Q1/DR1 mosaics covering (ra, dec); {} if not covered."""
    import pandas as pd
    import warnings
    for coll in SIA_COLLECTIONS:
        raw = urllib.request.urlopen(SIA_URL.format(coll=coll, ra=ra, dec=dec), timeout=timeout).read()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                     # header has one more name than data
            d = pd.read_csv(io.BytesIO(raw), index_col=False)
        if d.empty or "access_url" not in d:
            continue
        urls = d["access_url"].astype(str)
        out = {}
        for band, pat in (bands or BANDS):
            sel = urls[urls.str.contains(pat) & ~urls.str.contains("RMS|FLAG|PSF|WGT|CATALOG")]
            if len(sel):
                out[band] = sel.iloc[0]
        if out:
            return out
    return {}


def in_euclid_q1(ra, dec):
    try:
        return bool(euclid_tiles(ra, dec))
    except Exception:
        return False


def euclid_cutout(url, ra, dec, size_arcsec=10, timeout=120):
    """(image, WCS) cutout from a Q1 mosaic via IRSA's cutout service."""
    from astropy.io import fits
    from astropy.wcs import WCS
    if "/euclid/dr1/" in url:                 # IRSA serves no DR1 cutouts (HTTP 400): read from S3
        return _s3_cutout(url, ra, dec, size_arcsec, timeout)
    url = url.replace("irsacloud.ipac", "irsa.ipac") + f"?center={ra},{dec}&size={size_arcsec}arcsec"
    raw = urllib.request.urlopen(url, timeout=timeout).read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    h = fits.open(io.BytesIO(raw))[0]
    return h.data.astype(float), WCS(h.header)


S3_DR1 = "https://nasa-irsa-euclid-dr1.s3.amazonaws.com/"


def _range(url, start, stop, timeout):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def _s3_cutout(url, ra, dec, size_arcsec, timeout=120):
    """
    Cutout from a Euclid DR1 mosaic in the public AWS bucket (nasa-irsa-euclid-dr1),
    reading only the FITS header and the rows that contain the cutout.
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    s3 = S3_DR1 + url.split("/ibe/data/euclid/")[1]
    head = b""
    while b"END" + b" " * 77 not in [head[i:i + 80] for i in range(0, len(head), 80)]:
        head += _range(s3, len(head), len(head) + 2880 * 4, timeout)
    cards = [head[i:i + 80] for i in range(0, len(head), 80)]
    n_cards = [c[:8].strip() for c in cards].index(b"END") + 1
    hdr = fits.Header.fromstring(b"".join(cards[:n_cards]).decode("ascii"))
    data_start = -(-n_cards * 80 // 2880) * 2880
    w = WCS(hdr)
    nx, ny, bp = hdr["NAXIS1"], hdr["NAXIS2"], abs(hdr["BITPIX"]) // 8
    x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
    half = int(np.ceil(size_arcsec / 2 / (abs(w.proj_plane_pixel_scales()[0].value) * 3600)))
    x0, x1 = max(int(round(x)) - half, 0), min(int(round(x)) + half + 1, nx)
    y0, y1 = max(int(round(y)) - half, 0), min(int(round(y)) + half + 1, ny)
    raw = _range(s3, data_start + y0 * nx * bp, data_start + y1 * nx * bp, timeout)
    dt = {-32: ">f4", -64: ">f8", 16: ">i2", 32: ">i4"}[hdr["BITPIX"]]
    img = np.frombuffer(raw, dtype=dt).reshape(y1 - y0, nx)[:, x0:x1].astype(float)
    if "BSCALE" in hdr or "BZERO" in hdr:
        img = img * hdr.get("BSCALE", 1.0) + hdr.get("BZERO", 0.0)
    return img, w[y0:y1, x0:x1]


def euclid_figure(items, out_png, size_arcsec=10):
    """
    items: list of dicts {name, ra, dec, comps: [(ra, dec), ...] (optional)}.
    Writes one row per item (VIS, H). Returns list of names actually covered.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    covered = []
    rows = []
    for it in items:
        try:
            tiles = euclid_tiles(it["ra"], it["dec"])
        except Exception as exc:
            print(f"  Euclid: {it['name']}: SIA error {str(exc)[:80]}")
            continue
        if tiles:
            rows.append((it, tiles))
    if not rows:
        return covered
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.2, 3.5 * len(rows)), squeeze=False)
    for r, (it, tiles) in enumerate(rows):
        for c, (band, _) in enumerate(BANDS):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            if band not in tiles:
                ax.text(0.5, 0.5, f"no {band}", ha="center", transform=ax.transAxes)
                continue
            try:
                img, w = euclid_cutout(tiles[band], it["ra"], it["dec"], size_arcsec)
            except Exception as exc:
                ax.text(0.5, 0.5, f"cutout error\n{str(exc)[:40]}", ha="center", transform=ax.transAxes, fontsize=7)
                continue
            ax.imshow(img, origin="lower", cmap="gray", norm=simple_norm(img, "asinh", percent=99.7))
            for lab, (cra, cdec), col in zip("AB", it.get("comps") or [], ("cyan", "orange")):
                x, y = w.world_to_pixel_values(cra, cdec)
                ax.plot(x, y, "o", mfc="none", mec=col, ms=16, mew=1.2)
                ax.text(x + 6, y + 6, lab, color=col, fontsize=9)
            ax.set_title(f"{it['name']}  Euclid {band}", fontsize=8)
        covered.append(it["name"])
    fig.suptitle(f"Euclid {size_arcsec}\" cutouts (real lensed-quasar images are sharp points)", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close(fig)
    return covered


def euclid_measure(ra, dec, size_arcsec=6):
    """
    Two-point-source fit in Euclid VIS, Y, J, H (free PSF width). Returns
    {"bands": {band: {sep, dmag, pa, fwhm}}, "summary": {...}} or None if not covered.
    Calibration (2026-12-02): DES J0407-5006 gives sep 1.63-1.72", PA 54-60 deg,
    dmag spread 0.9 (its lens galaxy adds NIR light) and VIS FWHM 0.18" (point-like).
    """
    import two_psf_core as T
    tiles = euclid_tiles(ra, dec, bands=MEASURE_BANDS)
    if not tiles:
        return None
    out = {}
    for band, _ in MEASURE_BANDS:
        if band not in tiles:
            continue
        try:
            img, _w = euclid_cutout(tiles[band], ra, dec, size_arcsec)
            r = T.fit_stamp(img, None, 0.1)
            _c, a, beta, _b = T._split(r["params"]["M2"], None)
            out[band] = {"sep": r["sep_as"], "dmag": r["dmag"], "pa": r["pa_deg"],
                         "fwhm": float(2 * a * np.sqrt(2 ** (1 / beta) - 1) * 0.1)}
        except Exception as exc:
            out[band] = {"error": str(exc)[:60]}
    ok = {b: v for b, v in out.items() if "sep" in v}
    summ = {}
    if ok:
        seps = np.array([v["sep"] for v in ok.values()])
        pas = np.array([v["pa"] for v in ok.values()])
        dm = np.array([v["dmag"] for v in ok.values()])
        dpa = float(np.max(np.abs(((pas[:, None] - pas[None, :]) + 90) % 180 - 90)))
        vis_fwhm = ok.get("VIS", {}).get("fwhm", float("nan"))
        summ = {"sep_mean": float(seps.mean()), "sep_range": float(np.ptp(seps)), "pa_spread": dpa,
                "dmag_range": float(np.ptp(dm)), "vis_fwhm": vis_fwhm,
                "point_like_vis": bool(vis_fwhm < 0.25),
                "consistent_geometry": bool(np.ptp(seps) < 0.15 and dpa < 10)}
    return {"bands": out, "summary": summ}


def _irsa(q, timeout=180):
    import urllib.parse
    import pandas as pd
    u = IRSA_TAP + "?" + urllib.parse.urlencode({"QUERY": q, "FORMAT": "csv"})
    return pd.read_csv(io.BytesIO(urllib.request.urlopen(u, timeout=timeout).read()))


def euclid_dr1_components(ra, dec, radius_arcsec=2.5):
    """
    Euclid DR1 catalogue entries near (ra, dec), with point-like probability,
    VIS PSF magnitude, slitless-spectroscopy class, best redshift and detected
    emission lines (SNR > 3). Returns list of dicts (nearest first) or [] if none.

    Calibration (2026-12-02): DES J0407-5006 (z_s = 1.515) gives z = 1.519 / 1.520
    for its two images with Halpha + Hbeta in both, although its class is "galaxy".
    Caveat: slitless spectra of sources < ~1" apart overlap, so components are not
    fully independent.
    """
    tabs = [("deep_survey", "deep_survey", "deep"), ("wide_survey", "wide", "wide_survey")]
    for mer, phz, spe in tabs:
        try:
            m = _irsa(f"SELECT object_id, ra, dec, point_like_prob, flux_vis_psf "
                      f"FROM euclid_dr1_mer_catalogue_{mer} "
                      f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_arcsec / 3600})) = 1")
        except Exception:
            continue
        if not len(m):
            continue
        ids = ",".join(str(int(x)) for x in m.object_id)
        info = {}
        for tbl, cols in ((f"euclid_dr1_spectro_z_spe_classification_{spe}", "object_id, spe_class, spe_qso_prob"),
                          (f"euclid_dr1_spectro_z_spe_galaxy_candidates_{spe}",
                           "object_id, spe_z, spe_z_rel, spe_rank"),
                          (f"euclid_dr1_spectro_line_features_spe_line_features_{spe}",
                           "object_id, spe_rank, spe_line_name, spe_line_central_wl_gf, spe_line_snr_gf")):
            try:
                info[tbl.split("_spe_")[-1].split("_")[0]] = _irsa(f"SELECT {cols} FROM {tbl} WHERE object_id IN ({ids})")
            except Exception:
                pass
        comps = []
        for r in m.itertuples(index=False):          # itertuples keeps int64 IDs exact
            oid = int(r.object_id)                       # (iterrows casts to float and corrupts 19-digit IDs)
            c = {"object_id": oid,
                 "dist_arcsec": float(3600 * np.hypot((r.ra - ra) * np.cos(np.radians(dec)), r.dec - dec)),
                 "ra": float(r.ra), "dec": float(r.dec),
                 "point_like_prob": float(r.point_like_prob) if r.point_like_prob == r.point_like_prob else float("nan"),
                 "vis_mag": float(-2.5 * np.log10(max(r.flux_vis_psf, 1e-6)) + 23.9),
                 "spe_class": None, "spe_qso_prob": float("nan"), "z": float("nan"), "z_rel": float("nan"),
                 "lines": []}
            cl = info.get("classification")
            if cl is not None and len(cl[cl.object_id == oid]):
                x = cl[cl.object_id == oid].iloc[0]
                c["spe_class"], c["spe_qso_prob"] = str(x.spe_class), float(x.spe_qso_prob)
            gz = info.get("galaxy")
            if gz is not None and len(gz[(gz.object_id == oid) & (gz.spe_rank == 0)]):
                x = gz[(gz.object_id == oid) & (gz.spe_rank == 0)].iloc[0]
                c["z"], c["z_rel"] = float(x.spe_z), float(x.spe_z_rel)
            ln = info.get("line")
            if ln is not None:
                x = ln[(ln.object_id == oid) & (ln.spe_rank == 0) & (ln.spe_line_snr_gf > 3)]
                c["lines"] = [(str(a), float(b), float(s_)) for a, b, s_ in
                              zip(x.spe_line_name, x.spe_line_central_wl_gf, x.spe_line_snr_gf)]
            comps.append(c)
        return sorted(comps, key=lambda c: c["dist_arcsec"])
    return []


def shared_lines(c1, c2, tol_angstrom=25.0):
    """Emission lines at the same observed wavelength in both components (names may differ:
    the pipeline sometimes mislabels the same line, e.g. EDFS-a_239 [OII] vs Halpha)."""
    out = []
    for n1, w1, _ in c1["lines"]:
        for n2, w2, _ in c2["lines"]:
            if abs(w1 - w2) <= tol_angstrom:
                out.append((round((w1 + w2) / 2), n1, n2))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser(description="Euclid Q1 cutouts for a candidate")
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--ra-b", type=float)
    ap.add_argument("--dec-b", type=float)
    ap.add_argument("--name", default="candidate")
    ap.add_argument("--size", type=float, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    comps = [(a.ra, a.dec)] + ([(a.ra_b, a.dec_b)] if a.ra_b is not None else [])
    out = a.out or f"outputs/euclid_{a.name}.png"
    import os
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cx = np.mean([c[0] for c in comps]); cy = np.mean([c[1] for c in comps])
    got = euclid_figure([{"name": a.name, "ra": cx, "dec": cy, "comps": comps}], out, a.size)
    print(f"Saved {out}" if got else f"{a.name}: not covered by Euclid Q1")


if __name__ == "__main__":
    main()
