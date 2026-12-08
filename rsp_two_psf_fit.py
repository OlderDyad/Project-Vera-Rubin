"""
rsp_two_psf_fit.py
──────────────────
Run INSIDE the Rubin Science Platform notebook (needs lsst.rsp + DP2 access).

For each target, fetches 10"x10" DP2 deep-coadd cutouts in g, r, i and fits
three models to the pixels: one point source, two point sources, or a point
source plus a host galaxy. A compact lens that the DP2 catalog merged into one
object (e.g. DES J0407-5006) should come out as a consistent DOUBLE; an AGN
in a host galaxy as PS+HOST.

Usage in a notebook cell:
    fit_targets = [("name", ra, dec), ...]  # optional; defaults below
    %run -i ~/Project-Vera-Rubin/rsp_two_psf_fit.py

The PSF for each target and band is measured from the nearest clean
point-like DP2 object (r 17.5-20.5, 6"-120" away) and held fixed.

Overnight / long lists, from the RSP TERMINAL (survives closing the browser;
rerun the same command to resume):
    cd ~/Project-Vera-Rubin
    nohup python rsp_two_psf_fit.py --csv rsp_targets/blended_candidates_r175.csv \
          --out ~/two_psf_results > ~/two_psf_results.log 2>&1 &
    tail -f ~/two_psf_results.log          # watch progress (Ctrl+C stops watching only)
Results: ~/two_psf_results/results.csv (with both component positions, A = brighter),
plus a PNG for every LENS-LIKE target. Then on your PC:  python vet_lens_candidates.py

Targets come from:  python dp2_compact_lens_finder.py --mode blended

Validated offline (python test_two_psf.py --full, 240 simulated targets):
doubles recovered 48/48; lone quasars, concentric hosts, off-centre hosts
and faint irregular galaxies never called LENS-LIKE (0/192), including with
a deliberately non-Moffat true PSF.
"""
import os
import sys
import numpy as np
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
import importlib
import two_psf_core
importlib.reload(two_psf_core)   # pick up a fresh `git pull` without restarting the kernel
from two_psf_core import fit_stamp, fit_psf, combine_bands, _model


# ── RSP part ────────────────────────────────────────────────────────────────
import sys as _sys
_BATCH = "--csv" in _sys.argv          # headless terminal run (see run_batch)
if _BATCH:
    import matplotlib
    matplotlib.use("Agg")
import io
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.visualization import simple_norm
from lsst.rsp import get_tap_service
from lsst.rsp.utils import get_pyvo_auth
from pyvo.dal.adhoc import DatalinkResults, SodaQuery

DEFAULT_TARGETS = [
    ("DES J0407-5006 (known lens)", 61.7926, -50.1003),
    ("ANT2026u0nc5nt0pbtr (AGN in host)", 54.64648, -27.71208),
    ("ANT2026us2iq6z7mt45 (single QSO)", 65.33464, -48.03401),
]
STAMP_RADIUS_AS = 5.0
STAR_RADIUS_AS = 3.0
STAR_SEARCH_AS = 120.0
STAR_R_RANGE = (17.5, 20.5)      # bright enough for a clean PSF, not saturated
BANDS = ("g", "r", "i")

_service = get_tap_service("tap")
_auth = get_pyvo_auth()


def fetch_stamp(ra, dec, band, radius_as=STAMP_RADIUS_AS):
    q = (f"SELECT access_url FROM ivoa.ObsCore WHERE obs_collection = 'LSST.DP2' "
         f"AND dataproduct_subtype = 'lsst.deep_coadd' AND lsst_band = '{band}' "
         f"AND CONTAINS(POINT('ICRS', {ra}, {dec}), s_region) = 1")
    rows = _service.search(q).to_table()
    if len(rows) == 0:
        return None, None, None, None
    dl = DatalinkResults.from_result_url(rows["access_url"][0], session=_auth)
    sq = SodaQuery.from_resource(dl, dl.get_adhocservice_by_id("cutout-sync"), session=_auth)
    sq.circle = (ra * u.deg, dec * u.deg, (radius_as / 3600) * u.deg)
    hdul = fits.open(io.BytesIO(sq.execute_stream().read()))
    named = {(h.header.get("EXTNAME") or "").upper(): h for h in hdul}
    img_h = named.get("IMAGE") or next(h for h in hdul if h.data is not None and h.data.ndim == 2)
    var_h = named.get("VARIANCE")
    pixscale = float(np.mean(proj_plane_pixel_scales(WCS(img_h.header).celestial)) * 3600.0)
    var = var_h.data if var_h is not None and var_h.data is not None else None
    wcs = WCS(img_h.header).celestial
    return np.asarray(img_h.data, float), (np.asarray(var, float) if var is not None else None), pixscale, wcs


def find_reference_stars(ra, dec, n=3):
    """Nearest point-like DP2 objects in a clean magnitude range (excluding the target)."""
    f_faint = 10 ** (-0.4 * (STAR_R_RANGE[1] - 31.4))
    f_bright = 10 ** (-0.4 * (STAR_R_RANGE[0] - 31.4))
    q = (f"SELECT coord_ra, coord_dec, r_psfFlux FROM dp2.Object "
         f"WHERE CONTAINS(POINT('ICRS', coord_ra, coord_dec), "
         f"CIRCLE('ICRS', {ra}, {dec}, {STAR_SEARCH_AS / 3600})) = 1 "
         f"AND refExtendedness = 0 AND r_psfFlux BETWEEN {f_faint:.1f} AND {f_bright:.1f}")
    rows = list(_service.search(q, maxrec=200))
    stars = []
    for r in rows:
        d = 3600 * np.hypot((float(r["coord_ra"]) - ra) * np.cos(np.radians(dec)), float(r["coord_dec"]) - dec)
        if d > 6.0:
            stars.append((d, float(r["coord_ra"]), float(r["coord_dec"])))
    return [s[1:] for s in sorted(stars)[:n]]


def measure_psf(stars, band):
    """Fit the first reference star that gives a clean Moffat; None if none do."""
    for sra, sdec in stars:
        try:
            img, var, pix, _ = fetch_stamp(sra, sdec, band, STAR_RADIUS_AS)
            if img is None:
                continue
            p = fit_psf(img, var, pix)
            if 0.4 < p["fwhm_as"] < 2.0 and p["redchi2"] < 20:
                return p
        except Exception:
            continue
    return None


def fit_target(name, ra, dec):
    """Fit one target in g, r, i. Returns (per_band, verdict, psf_txt, r_img, r_fit, comps).
    comps = [(ra_A, dec_A), (ra_B, dec_B)] from the r-band two-PS fit (A = brighter), or None."""
    per, psf_note = {}, []
    stars = find_reference_stars(ra, dec)
    r_img = r_fit = r_wcs = None
    for band in BANDS:
        try:
            img, var, pix, wcs = fetch_stamp(ra, dec, band)
            if img is None:
                per[band] = None
                continue
            p = measure_psf(stars, band)
            psf = (p["alpha"], p["beta"]) if p else None
            psf_note.append(f"{band}:{p['fwhm_as']:.2f}\"" if p else f"{band}:free")
            per[band] = fit_stamp(img, var, pix, psf=psf)
            if band == "r":
                r_img, r_fit, r_wcs = img, per[band], wcs
        except Exception as exc:
            print(f"    {name} {band}: error {str(exc)[:120]}", flush=True)
            per[band] = None
    verdict = combine_bands(per)
    psf_txt = f"PSF FWHM from {len(stars)} ref star(s): " + " ".join(psf_note)
    comps = None
    if r_fit is not None and r_wcs is not None:
        c, _, _, _ = two_psf_core._split(r_fit["params"]["M2"], r_fit["psf"])
        pa = [float(v) for v in r_wcs.pixel_to_world_values(c[0], c[1])]
        pb = [float(v) for v in r_wcs.pixel_to_world_values(c[3], c[4])]
        comps = [tuple(pa), tuple(pb)] if c[2] >= c[5] else [tuple(pb), tuple(pa)]
    return per, verdict, psf_txt, r_img, r_fit, comps


def bands_text(per):
    return "  ".join(
        f"{b}:{r['verdict']}({r['sep_as']:.2f}\",{r['dmag']:.1f}mag,S/N{r['snr_faint']:.0f})" if r else f"{b}:--"
        for b, r in per.items())


def plot_row(axes_row, name, verdict, r_img, r_fit, first_row=False):
    ax0, ax1, ax2 = axes_row
    for ax in (ax0, ax1, ax2):
        ax.set_xticks([]); ax.set_yticks([])
    if r_img is not None:
        ny, nx = r_img.shape
        yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
        p, psf = r_fit["params"], r_fit["psf"]
        c2 = p["M2"]
        ax0.imshow(r_img, origin="lower", cmap="gray", norm=simple_norm(r_img, "asinh", percent=99.5))
        for (x, y) in ((c2[0], c2[1]), (c2[3], c2[4])):
            ax0.plot(x, y, "+", color="red", ms=12, mew=1.5)
        res2 = r_img - _model("M2", p["M2"], xx, yy, psf)
        res3 = r_img - _model("M3", p["M3"], xx, yy, psf)
        lim = np.nanpercentile(np.abs(res2), 99)
        ax1.imshow(res2, origin="lower", cmap="RdBu", vmin=-lim, vmax=lim)
        ax2.imshow(res3, origin="lower", cmap="RdBu", vmin=-lim, vmax=lim)
    ax0.set_ylabel(name[:30], fontsize=8)
    ax1.set_xlabel(verdict[:40], fontsize=8)
    if first_row:
        ax0.set_title("r data (+ = two-PS fit)", fontsize=9)
        ax1.set_title("residual: two point sources", fontsize=9)
        ax2.set_title("residual: PS + host galaxy (blue = unmodelled light)", fontsize=8)


def _is_interesting(verdict):
    return verdict.startswith("LENS-LIKE") or verdict.startswith("INCONSISTENT")


def run_batch(csv_path, out_dir):
    """
    Headless, resumable run for the RSP terminal:
      python rsp_two_psf_fit.py --csv rsp_targets/blended_candidates_r175.csv --out ~/two_psf_results
    Appends one row per target to <out>/results.csv as it goes (rerun to resume),
    and saves a PNG for every LENS-LIKE / INCONSISTENT target.
    """
    import csv
    import os
    import time
    out_dir = os.path.expanduser(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    res_csv = os.path.join(out_dir, "results.csv")
    with open(os.path.expanduser(csv_path), newline="") as fh:
        targets = [(r["name"], float(r["ra"]), float(r["dec"])) for r in csv.DictReader(fh)]
    done = set()
    if os.path.exists(res_csv):
        with open(res_csv, newline="") as fh:
            done = {r["name"] for r in csv.DictReader(fh)}
    todo = [t for t in targets if t[0] not in done]
    print(f"{len(targets)} targets, {len(done)} already done, {len(todo)} to fit -> {res_csv}", flush=True)
    fields = ["name", "ra", "dec", "verdict", "g", "r", "i", "psf", "utc", "ra_a", "dec_a", "ra_b", "dec_b"]
    new_file = not os.path.exists(res_csv)
    if not new_file:                     # resume: keep the existing file's columns
        with open(res_csv, newline="") as fh:
            fields = next(csv.reader(fh))
    t_start = time.time()
    with open(res_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for k, (name, ra, dec) in enumerate(todo, 1):
            try:
                per, verdict, psf_txt, r_img, r_fit, comps = fit_target(name, ra, dec)
            except Exception as exc:
                per, verdict, psf_txt, r_img, r_fit, comps = {}, f"error: {str(exc)[:100]}", "", None, None, None
            cells = {b: (f"{r['verdict']} sep={r['sep_as']:.2f} dmag={r['dmag']:.1f} snr={r['snr_faint']:.0f}"
                         if r else "--") for b, r in per.items()}
            w.writerow({"name": name, "ra": ra, "dec": dec, "verdict": verdict,
                        "g": cells.get("g", "--"), "r": cells.get("r", "--"), "i": cells.get("i", "--"),
                        "psf": psf_txt, "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                        "ra_a": f"{comps[0][0]:.6f}" if comps else "", "dec_a": f"{comps[0][1]:.6f}" if comps else "",
                        "ra_b": f"{comps[1][0]:.6f}" if comps else "", "dec_b": f"{comps[1][1]:.6f}" if comps else ""})
            fh.flush()
            flag = "  <== CHECK" if _is_interesting(verdict) else ""
            eta = (time.time() - t_start) / k * (len(todo) - k) / 60
            print(f"[{k}/{len(todo)}] {name}: {verdict}{flag}   (ETA {eta:.0f} min)", flush=True)
            if _is_interesting(verdict) and r_img is not None:
                f1, ax = plt.subplots(1, 3, figsize=(10, 3.4), squeeze=False)
                plot_row(ax[0], name, verdict, r_img, r_fit, first_row=True)
                f1.suptitle(f"{name}  ({ra:.5f}, {dec:.5f})  {bands_text(per)}", fontsize=7)
                f1.tight_layout()
                f1.savefig(os.path.join(out_dir, f"{name}.png"), dpi=110)
                plt.close(f1)
    # summary
    with open(res_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    from collections import Counter
    counts = Counter(r["verdict"].split(":")[0] for r in rows)
    print("\nSUMMARY:", dict(counts), flush=True)
    for r in rows:
        if _is_interesting(r["verdict"]):
            print(f"  CHECK  {r['name']}  ({r['ra']}, {r['dec']})  {r['verdict']}", flush=True)


def run_notebook(targets):
    summary = []
    fig, axes = plt.subplots(len(targets), 3, figsize=(10, 3.3 * len(targets)), squeeze=False)
    for row, (name, ra, dec) in enumerate(targets):
        per, verdict, psf_txt, r_img, r_fit, comps = fit_target(name, ra, dec)
        print(f"[{row + 1}/{len(targets)}] {name}: {verdict}", flush=True)
        summary.append((name, verdict, bands_text(per), psf_txt))
        plot_row(axes[row], name, verdict, r_img, r_fit, first_row=(row == 0))
    plt.tight_layout()
    plt.savefig("two_psf_fit.png", dpi=120)
    plt.show()
    print("\nVERDICTS")
    for name, verdict, btxt, ptxt in summary:
        print(f"  {name:38s} {verdict}")
        print(f"  {'':38s} {btxt}")
        print(f"  {'':38s} {ptxt}")


if _BATCH:
    _a = _sys.argv
    _out = _a[_a.index("--out") + 1] if "--out" in _a else "~/two_psf_results"
    run_batch(_a[_a.index("--csv") + 1], _out)
else:
    try:
        _targets = fit_targets        # noqa: F821  (set in the notebook to fit your own list)
        print(f"Using fit_targets from the notebook ({len(_targets)} targets)", flush=True)
    except NameError:
        _targets = DEFAULT_TARGETS
        print(f"Using the {len(_targets)} default calibration targets (set fit_targets to change)", flush=True)
    run_notebook(_targets)

# end of script
