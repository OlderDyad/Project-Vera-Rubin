"""two_psf_core.py — pixel-level model comparison used by rsp_two_psf_fit.py.

Tested offline by test_two_psf.py (no Rubin libraries needed).
"""
# ── Two-point-source fit: core (pure numpy/scipy, no RSP calls) ────────────
# Fits each stamp with three models and compares them with BIC:
#   M1 SINGLE  : one point source (Moffat PSF, free width) + background
#   M2 DOUBLE  : two point sources sharing the PSF width + background
#   M3 PS+HOST : point source + broader elliptical galaxy at the same centre
# A lens blended into one catalog object should prefer M2 in several bands
# with a consistent separation; an AGN in a host galaxy should prefer M3.
import numpy as np
from scipy.optimize import least_squares

BETA = 3.0            # Moffat PSF slope
BETA_HOST = 1.5       # broader wings for the host galaxy
DBIC_MIN = 25.0       # required BIC improvement to prefer a model
SEP_RANGE_AS = (0.6, 3.5)
MAX_FLUX_RATIO = 10.0  # 2.5 mag


def _moffat(xx, yy, x0, y0, flux, alpha, beta=BETA, q=1.0, theta=0.0):
    dx, dy = xx - x0, yy - y0
    c, s = np.cos(theta), np.sin(theta)
    u = c * dx + s * dy
    v = (-s * dx + c * dy) / q
    r2 = (u * u + v * v) / (alpha * alpha)
    norm = (beta - 1.0) / (np.pi * alpha * alpha * q)
    return flux * norm * (1.0 + r2) ** (-beta)


def _model(kind, p, xx, yy):
    if kind == "M1":
        x0, y0, f1, a, b = p
        return _moffat(xx, yy, x0, y0, f1, a) + b
    if kind == "M2":
        x1, y1, f1, x2, y2, f2, a, b = p
        return _moffat(xx, yy, x1, y1, f1, a) + _moffat(xx, yy, x2, y2, f2, a) + b
    x0, y0, f1, a, fg, s, q, th, b = p
    ag = np.sqrt(a * a + s * s)
    return _moffat(xx, yy, x0, y0, f1, a) + _moffat(xx, yy, x0, y0, fg, ag, BETA_HOST, q, th) + b


def _fit(kind, p0, lo, hi, img, sig, xx, yy):
    ok = np.isfinite(img) & np.isfinite(sig) & (sig > 0)
    p0 = np.clip(p0, np.asarray(lo) + 1e-6, np.asarray(hi) - 1e-6)
    res = least_squares(lambda p: ((img - _model(kind, p, xx, yy)) / sig)[ok],
                        p0, bounds=(lo, hi), max_nfev=4000)
    chi2 = float(np.sum(res.fun ** 2))
    return res.x, chi2, chi2 + len(p0) * np.log(ok.sum())


def fit_stamp(img, var, pixscale_as):
    """Returns dict with BICs, best model and DOUBLE geometry for one stamp."""
    img = np.asarray(img, float)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    if var is None or not np.isfinite(var).any():
        border = np.concatenate([img[:3].ravel(), img[-3:].ravel(), img[:, :3].ravel(), img[:, -3:].ravel()])
        sig = np.full_like(img, 1.4826 * np.nanmedian(np.abs(border - np.nanmedian(border))))
    else:
        sig = np.sqrt(np.clip(np.asarray(var, float), 1e-12, None))
    bkg0 = float(np.nanmedian(img))
    tot = float(np.nansum(img - bkg0))
    py, px = np.unravel_index(np.nanargmax(img), img.shape)
    a0 = 0.8 / pixscale_as / 2.0  # ~0.8" FWHM start
    big = 10 * abs(tot) + 1.0

    # M1
    p1, c1, b1 = _fit("M1", [px, py, tot, a0, bkg0],
                      [0, 0, 0, 0.5, -big], [nx, ny, big, nx / 2, big], img, sig, xx, yy)

    # M2: second source started at the peak of the M1 residual (outside the core)
    resid = img - _model("M1", p1, xx, yy)
    core = (xx - p1[0]) ** 2 + (yy - p1[1]) ** 2 < (0.4 / pixscale_as) ** 2
    rs = np.where(core, -np.inf, resid)
    qy, qx = np.unravel_index(np.nanargmax(rs), rs.shape)
    best2 = None
    for (sx, sy) in [(qx, qy), (2 * p1[0] - qx, 2 * p1[1] - qy)]:
        try:
            p2, c2, b2 = _fit("M2", [p1[0], p1[1], 0.7 * p1[2], sx, sy, 0.3 * p1[2], p1[3], p1[4]],
                              [0, 0, 0, 0, 0, 0, 0.5, -big], [nx, ny, big, nx, ny, big, nx / 2, big],
                              img, sig, xx, yy)
            if best2 is None or b2 < best2[2]:
                best2 = (p2, c2, b2)
        except Exception:
            pass
    p2, c2, b2 = best2

    # M3
    p3, c3, b3 = _fit("M3", [p1[0], p1[1], 0.7 * p1[2], p1[3], 0.3 * p1[2], 2 * p1[3], 0.7, 0.0, p1[4]],
                      [0, 0, 0, 0.5, 0, 0.5, 0.2, -np.pi, -big],
                      [nx, ny, big, nx / 2, big, nx, 1.0, np.pi, big], img, sig, xx, yy)

    sep_as = float(np.hypot(p2[3] - p2[0], p2[4] - p2[1]) * pixscale_as)
    f_hi, f_lo = max(p2[2], p2[5]), max(min(p2[2], p2[5]), 1e-9)
    ratio = float(f_hi / f_lo)
    pa = float(np.degrees(np.arctan2(p2[4] - p2[1], p2[3] - p2[0])) % 180.0)
    bics = {"M1": b1, "M2": b2, "M3": b3}
    if (b2 < min(b1, b3) - DBIC_MIN and SEP_RANGE_AS[0] <= sep_as <= SEP_RANGE_AS[1]
            and ratio <= MAX_FLUX_RATIO):
        verdict = "DOUBLE"
    elif b3 < min(b1, b2) - DBIC_MIN:
        verdict = "PS+HOST"
    elif b1 <= min(b2, b3) + DBIC_MIN:
        verdict = "SINGLE"
    else:
        verdict = "AMBIGUOUS"
    return {"verdict": verdict, "bic": bics, "sep_as": sep_as, "flux_ratio": ratio,
            "dmag": 2.5 * np.log10(ratio), "pa_deg": pa,
            "params": {"M1": p1, "M2": p2, "M3": p3}}


def combine_bands(per_band):
    """LENS-LIKE if >=2 bands say DOUBLE with consistent separation and angle."""
    d = {b: r for b, r in per_band.items() if r and r["verdict"] == "DOUBLE"}
    if len(d) >= 2:
        seps = np.array([r["sep_as"] for r in d.values()])
        pas = np.array([r["pa_deg"] for r in d.values()])
        dpa = np.max(np.abs(((pas[:, None] - pas[None, :]) + 90) % 180 - 90))
        if seps.std() < 0.25 and dpa < 20:
            return f"LENS-LIKE double: sep {seps.mean():.2f}\" in {len(d)} bands"
        return "INCONSISTENT doubles across bands"
    v = [r["verdict"] for r in per_band.values() if r]
    if v and v.count("PS+HOST") >= 2:
        return "AGN in host galaxy (point source + galaxy)"
    if v and v.count("SINGLE") >= 2:
        return "single point source"
    return "unclear"
