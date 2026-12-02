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
    targets = [("name", ra, dec), ...]      # optional; defaults below
    %run -i ~/Project-Vera-Rubin/rsp_two_psf_fit.py

Targets can come from:  python dp2_compact_lens_finder.py --mode blended

Validated offline on 288 simulated stamps (test_two_psf.py): real doubles
recovered 48/48; lone quasars / host galaxies never called DOUBLE (0/144),
including with a deliberately wrong PSF shape.
"""
import os
import sys
import numpy as np
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
from two_psf_core import fit_stamp, combine_bands, _model


# ── RSP part ────────────────────────────────────────────────────────────────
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
BANDS = ("g", "r", "i")

_service = get_tap_service("tap")
_auth = get_pyvo_auth()


def fetch_stamp(ra, dec, band, radius_as=STAMP_RADIUS_AS):
    q = (f"SELECT access_url FROM ivoa.ObsCore WHERE obs_collection = 'LSST.DP2' "
         f"AND dataproduct_subtype = 'lsst.deep_coadd' AND lsst_band = '{band}' "
         f"AND CONTAINS(POINT('ICRS', {ra}, {dec}), s_region) = 1")
    rows = _service.search(q).to_table()
    if len(rows) == 0:
        return None, None, None
    dl = DatalinkResults.from_result_url(rows["access_url"][0], session=_auth)
    sq = SodaQuery.from_resource(dl, dl.get_adhocservice_by_id("cutout-sync"), session=_auth)
    sq.circle = (ra * u.deg, dec * u.deg, (radius_as / 3600) * u.deg)
    hdul = fits.open(io.BytesIO(sq.execute_stream().read()))
    named = {(h.header.get("EXTNAME") or "").upper(): h for h in hdul}
    img_h = named.get("IMAGE") or next(h for h in hdul if h.data is not None and h.data.ndim == 2)
    var_h = named.get("VARIANCE")
    pixscale = float(np.mean(proj_plane_pixel_scales(WCS(img_h.header).celestial)) * 3600.0)
    var = var_h.data if var_h is not None and var_h.data is not None else None
    return np.asarray(img_h.data, float), (np.asarray(var, float) if var is not None else None), pixscale


try:
    _targets = targets            # noqa: F821  (defined in the notebook)
except NameError:
    _targets = DEFAULT_TARGETS

summary = []
fig, axes = plt.subplots(len(_targets), 3, figsize=(10, 3.3 * len(_targets)), squeeze=False)
for row, (name, ra, dec) in enumerate(_targets):
    per = {}
    for band in BANDS:
        try:
            img, var, pix = fetch_stamp(ra, dec, band)
            per[band] = fit_stamp(img, var, pix) if img is not None else None
            if band == "r" and img is not None:
                r_img, r_fit, r_pix = img, per[band], pix
        except Exception as exc:
            print(f"  {name} {band}: error {str(exc)[:120]}")
            per[band] = None
    verdict = combine_bands(per)
    bands_txt = "  ".join(
        f"{b}:{r['verdict']}({r['sep_as']:.2f}\",{r['dmag']:.1f}mag)" if r else f"{b}:--"
        for b, r in per.items())
    summary.append((name, verdict, bands_txt))
    ax0, ax1, ax2 = axes[row]
    for ax in (ax0, ax1, ax2):
        ax.set_xticks([]); ax.set_yticks([])
    if per.get("r"):
        ny, nx = r_img.shape
        yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
        p = r_fit["params"]
        ax0.imshow(r_img, origin="lower", cmap="gray", norm=simple_norm(r_img, "asinh", percent=99.5))
        for (x, y) in ((p["M2"][0], p["M2"][1]), (p["M2"][3], p["M2"][4])):
            ax0.plot(x, y, "+", color="red", ms=12, mew=1.5)
        lim = np.nanpercentile(np.abs(r_img - _model("M2", p["M2"], xx, yy)), 99)
        ax1.imshow(r_img - _model("M2", p["M2"], xx, yy), origin="lower", cmap="RdBu", vmin=-lim, vmax=lim)
        ax2.imshow(r_img - _model("M3", p["M3"], xx, yy), origin="lower", cmap="RdBu", vmin=-lim, vmax=lim)
    ax0.set_ylabel(name[:28], fontsize=8)
    if row == 0:
        ax0.set_title("r data (+ = two-PS fit)", fontsize=9)
        ax1.set_title("residual: two point sources", fontsize=9)
        ax2.set_title("residual: PS + host galaxy", fontsize=9)
plt.tight_layout()
plt.savefig("two_psf_fit.png", dpi=120)
plt.show()

print("\nVERDICTS")
for name, verdict, bands_txt in summary:
    print(f"  {name:38s} {verdict}")
    print(f"  {'':38s} {bands_txt}")

# end of script
