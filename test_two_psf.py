"""test_two_psf.py — offline check of two_psf_core on simulated stamps.
Usage: python test_two_psf.py
"""
import sys, numpy as np, time
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
from two_psf_core import fit_stamp, combine_bands, _moffat
PIX = 0.2; N = 50
yy, xx = np.mgrid[0:N, 0:N].astype(float)
def true_psf(x0, y0, f, fwhm_as, shape):
    a = fwhm_as / PIX / (2 * np.sqrt(2 ** (1 / 3.0) - 1))
    if shape == "moffat":
        return _moffat(xx, yy, x0, y0, f, a)
    # mismatched PSF: Gaussian core (85%) + broad wings (15%) — not Moffat
    s = fwhm_as / PIX / 2.355
    g = f * 0.85 / (2 * np.pi * s * s) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))
    return g + _moffat(xx, yy, x0, y0, 0.15 * f, 3 * a, 2.0)
def scene(kind, rng, shape, fwhm):
    c = N / 2; F = 2e5
    if kind == "single":
        im = true_psf(c, c, F, fwhm, shape)
    elif kind == "double":     # like J0407: 1.68", 3.2:1, plus faint lens galaxy
        dx, dy = 1.68 / PIX * np.cos(0.9), 1.68 / PIX * np.sin(0.9)
        im = true_psf(c, c, F, fwhm, shape) + true_psf(c - dx, c - dy, F / 3.2, fwhm, shape)
        im += _moffat(xx, yy, c - 0.6 * dx, c - 0.6 * dy, F / 10, 3.0, 1.5, 0.7, 0.3)
    else:                      # AGN in host: PS + exponential-ish galaxy
        im = true_psf(c, c, 0.6 * F, fwhm, shape) + _moffat(xx, yy, c + 0.5, c - 0.3, 0.6 * F, 6.0, 1.5, 0.6, 0.8)
    var = np.full(im.shape, 400.0) + np.clip(im, 0, None) * 0.05
    return im + rng.normal(0, np.sqrt(var)), var
rng = np.random.default_rng(3)
t0 = time.time()
for shape in ("moffat", "mismatched"):
    for kind in ("double", "host", "single"):
        per = {}
        for band, fwhm in (("g", 0.95), ("r", 0.85), ("i", 0.8)):
            im, var = scene(kind, rng, shape, fwhm)
            per[band] = fit_stamp(im, var, PIX)
        vs = {b: (r["verdict"], round(r["sep_as"], 2)) for b, r in per.items()}
        print(f"{shape:10s} {kind:7s} -> {combine_bands(per):45s} {vs}")
print(f"{time.time() - t0:.1f}s total")
