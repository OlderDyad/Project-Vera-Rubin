"""two_psf_core.py — pixel-level model comparison used by rsp_two_psf_fit.py.

Tested offline by test_two_psf.py (no Rubin libraries needed).

Each target stamp is fitted with three models and compared with BIC:
  M1 SINGLE  : one point source + background
  M2 DOUBLE  : two point sources + background
  M3 PS+HOST : point source + broader elliptical galaxy whose centre may sit
               up to HOST_OFFSET_AS away (off-centre hosts / companions)

Point sources use a Moffat PSF. When a reference star is available its PSF
(alpha, beta) is measured with fit_psf() and held FIXED, so a "point source"
must look like a star; that stops two point sources imitating a fuzzy galaxy
(the false double ANT2026iso5e2auyb2a on 2026-12-01). Without a star the PSF
width floats (less reliable; flagged psf="free").
"""
import numpy as np
from scipy.optimize import least_squares

BETA_FREE = 3.0        # Moffat slope used only when no reference star
BETA_HOST = 1.5        # broader wings for the host galaxy
DBIC_MIN = 25.0        # required BIC improvement to prefer a model
SEP_RANGE_AS = (0.6, 3.5)
MAX_FLUX_RATIO = 10.0  # 2.5 mag
MIN_SNR_FAINT = 8.0    # fainter image must be a significant point source
HOST_OFFSET_AS = 1.5


def _moffat(xx, yy, x0, y0, flux, alpha, beta, q=1.0, theta=0.0):
    dx, dy = xx - x0, yy - y0
    c, s = np.cos(theta), np.sin(theta)
    u = c * dx + s * dy
    v = (-s * dx + c * dy) / q
    r2 = (u * u + v * v) / (alpha * alpha)
    norm = (beta - 1.0) / (np.pi * alpha * alpha * q)
    return flux * norm * (1.0 + r2) ** (-beta)


def _split(p, psf):
    """Parameter vector = core params [+ alpha if PSF free] + background."""
    if psf is None:
        return p[:-2], p[-2], BETA_FREE, p[-1]
    return p[:-1], psf[0], psf[1], p[-1]


def _model(kind, p, xx, yy, psf=None):
    c, a, beta, b = _split(p, psf)
    if kind == "M1":
        return _moffat(xx, yy, c[0], c[1], c[2], a, beta) + b
    if kind == "M2":
        return _moffat(xx, yy, c[0], c[1], c[2], a, beta) + _moffat(xx, yy, c[3], c[4], c[5], a, beta) + b
    x0, y0, f1, hx, hy, fg, s, q, th = c
    ag = np.sqrt(a * a + s * s)
    return _moffat(xx, yy, x0, y0, f1, a, beta) + _moffat(xx, yy, hx, hy, fg, ag, BETA_HOST, q, th) + b


def _sigma(img, var):
    if var is None or not np.isfinite(var).any():
        border = np.concatenate([img[:3].ravel(), img[-3:].ravel(), img[:, :3].ravel(), img[:, -3:].ravel()])
        return np.full_like(img, 1.4826 * np.nanmedian(np.abs(border - np.nanmedian(border))))
    return np.sqrt(np.clip(np.asarray(var, float), 1e-12, None))


def _lsq(fun, p0, lo, hi, n_ok):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    p0 = np.clip(np.asarray(p0, float), lo + 1e-6, hi - 1e-6)
    res = least_squares(fun, p0, bounds=(lo, hi), max_nfev=4000)
    chi2 = float(np.sum(res.fun ** 2))
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac)
        perr = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        perr = np.full(len(p0), np.nan)
    return res.x, chi2, chi2 + len(p0) * np.log(n_ok), perr


def fit_psf(img, var, pixscale_as):
    """Fit a reference-star stamp with a free Moffat (alpha, beta)."""
    img = np.asarray(img, float)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    sig = _sigma(img, var)
    ok = np.isfinite(img) & np.isfinite(sig) & (sig > 0)
    b0 = float(np.nanmedian(img))
    py, px = np.unravel_index(np.nanargmax(img), img.shape)
    tot = float(np.nansum(img - b0))
    big = 10 * abs(tot) + 1.0
    fun = lambda p: ((img - _moffat(xx, yy, p[0], p[1], p[2], p[3], p[4]) - p[5]) / sig)[ok]
    p, chi2, _, _ = _lsq(fun, [px, py, tot, 0.4 / pixscale_as, 3.0, b0],
                         [0, 0, 0, 0.3, 1.3, -big], [nx, ny, big, nx / 2, 10.0, big], ok.sum())
    a, beta = float(p[3]), float(p[4])
    fwhm_as = 2 * a * np.sqrt(2 ** (1 / beta) - 1) * pixscale_as
    return {"alpha": a, "beta": beta, "fwhm_as": float(fwhm_as),
            "redchi2": chi2 / max(ok.sum() - 6, 1)}


def fit_stamp(img, var, pixscale_as, psf=None):
    """
    psf: None (free width) or (alpha_px, beta) from fit_psf on a nearby star.
    Returns dict with verdict, BICs, DOUBLE geometry and parameters.
    """
    img = np.asarray(img, float)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    sig = _sigma(img, var)
    ok = np.isfinite(img) & np.isfinite(sig) & (sig > 0)
    n_ok = ok.sum()
    b0 = float(np.nanmedian(img))
    tot = float(np.nansum(img - b0))
    big = 10 * abs(tot) + 1.0
    py, px = np.unravel_index(np.nanargmax(img), img.shape)
    a0 = 0.8 / pixscale_as / 2.0
    tail_p0 = ([a0] if psf is None else []) + [b0]
    tail_lo = ([0.5] if psf is None else []) + [-big]
    tail_hi = ([nx / 2] if psf is None else []) + [big]

    def run(kind, core_p0, core_lo, core_hi):
        fun = lambda p: ((img - _model(kind, p, xx, yy, psf)) / sig)[ok]
        return _lsq(fun, list(core_p0) + tail_p0, list(core_lo) + tail_lo, list(core_hi) + tail_hi, n_ok)

    # M1
    p1, _, b1, _ = run("M1", [px, py, tot], [0, 0, 0], [nx, ny, big])
    c1, a1, beta1, bg1 = _split(p1, psf)

    # M2: second source started at the M1 residual peak (outside the core) and its mirror
    resid = img - _model("M1", p1, xx, yy, psf)
    core = (xx - c1[0]) ** 2 + (yy - c1[1]) ** 2 < (0.4 / pixscale_as) ** 2
    rs = np.where(core | ~ok, -np.inf, resid)
    qy, qx = np.unravel_index(np.nanargmax(rs), rs.shape)
    best2 = None
    for (sx, sy) in [(qx, qy), (2 * c1[0] - qx, 2 * c1[1] - qy)]:
        try:
            r2 = run("M2", [c1[0], c1[1], 0.7 * c1[2], sx, sy, 0.3 * c1[2]],
                     [0, 0, 0, 0, 0, 0], [nx, ny, big, nx, ny, big])
            if best2 is None or r2[2] < best2[2]:
                best2 = r2
        except Exception:
            pass
    p2, _, b2, e2 = best2
    c2, _, _, _ = _split(p2, psf)

    # M3: point source + host galaxy (centre free within HOST_OFFSET_AS)
    off = HOST_OFFSET_AS / pixscale_as
    p3, _, b3, _ = run("M3",
                       [c1[0], c1[1], 0.7 * c1[2], c1[0], c1[1], 0.3 * c1[2], 2 * a1, 0.7, 0.0],
                       [0, 0, 0, c1[0] - off, c1[1] - off, 0, 0.5, 0.2, -np.pi],
                       [nx, ny, big, c1[0] + off, c1[1] + off, big, nx, 1.0, np.pi])

    sep_as = float(np.hypot(c2[3] - c2[0], c2[4] - c2[1]) * pixscale_as)
    fa, fb = float(c2[2]), float(c2[5])
    i_faint = 5 if fb <= fa else 2
    f_lo, f_hi = max(min(fa, fb), 1e-9), max(fa, fb)
    snr_faint = float(f_lo / e2[i_faint]) if np.isfinite(e2[i_faint]) and e2[i_faint] > 0 else 0.0
    ratio = float(f_hi / f_lo)
    pa = float(np.degrees(np.arctan2(c2[4] - c2[1], c2[3] - c2[0])) % 180.0)
    bics = {"M1": b1, "M2": b2, "M3": b3}
    if (b2 < min(b1, b3) - DBIC_MIN and SEP_RANGE_AS[0] <= sep_as <= SEP_RANGE_AS[1]
            and ratio <= MAX_FLUX_RATIO and snr_faint >= MIN_SNR_FAINT):
        verdict = "DOUBLE"
    elif b3 < min(b1, b2) - DBIC_MIN:
        verdict = "PS+HOST"
    elif b1 <= min(b2, b3) + DBIC_MIN:
        verdict = "SINGLE"
    else:
        verdict = "AMBIGUOUS"
    return {"verdict": verdict, "bic": bics, "sep_as": sep_as, "flux_ratio": ratio,
            "dmag": 2.5 * np.log10(ratio), "pa_deg": pa, "snr_faint": snr_faint,
            "psf": psf, "params": {"M1": p1, "M2": p2, "M3": p3}}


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
