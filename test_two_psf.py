"""
test_two_psf.py — offline check of two_psf_core on simulated stamps.
Usage:  python test_two_psf.py            (quick: 1 realisation per case)
        python test_two_psf.py --full     (12 realisations x 2 brightness levels)

Scenes (all at 0.2"/px, g/r/i with slightly different seeing):
  double         J0407-like: 1.68", 3.2:1, plus a faint lens galaxy  -> must be LENS-LIKE
  host           point source + concentric host galaxy               -> must NOT be LENS-LIKE
  offset_host    point source + host centred 1.2" away, elongated    -> must NOT be LENS-LIKE
  faint_irregular faint nucleus + clumpy galaxy (two diffuse blobs)  -> must NOT be LENS-LIKE
  single         lone point source                                   -> must NOT be LENS-LIKE
The true PSF is either a Moffat or a deliberately non-Moffat shape
("mismatched"); the PSF used for fitting is measured from a simulated
reference star with the same true PSF, as the RSP script does.
"""
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
from two_psf_core import _moffat, combine_bands, fit_psf, fit_stamp  # noqa: E402

PIX, N = 0.2, 50
yy, xx = np.mgrid[0:N, 0:N].astype(float)
SEEING = {"g": 0.95, "r": 0.85, "i": 0.80}


def true_psf(x0, y0, f, fwhm_as, shape):
    a = fwhm_as / PIX / (2 * np.sqrt(2 ** (1 / 3.0) - 1))
    if shape == "moffat":
        return _moffat(xx, yy, x0, y0, f, a, 3.0)
    s = fwhm_as / PIX / 2.355           # non-Moffat: Gaussian core + broad wings
    g = f * 0.85 / (2 * np.pi * s * s) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))
    return g + _moffat(xx, yy, x0, y0, 0.15 * f, 3 * a, 2.0)


def galaxy(x0, y0, f, size_px, q, th):
    return _moffat(xx, yy, x0, y0, f, size_px, 1.5, q, th)


def scene(kind, rng, shape, fwhm, F=2e5):
    c = N / 2
    if kind == "star":
        im = true_psf(c, c, F, fwhm, shape)
    elif kind == "single":
        im = true_psf(c, c, F, fwhm, shape)
    elif kind == "double":
        dx, dy = 1.68 / PIX * np.cos(0.9), 1.68 / PIX * np.sin(0.9)
        im = true_psf(c, c, F, fwhm, shape) + true_psf(c - dx, c - dy, F / 3.2, fwhm, shape)
        im += galaxy(c - 0.6 * dx, c - 0.6 * dy, F / 10, 3.0, 0.7, 0.3)
    elif kind == "host":
        im = true_psf(c, c, 0.6 * F, fwhm, shape) + galaxy(c + 0.5, c - 0.3, 0.6 * F, 6.0, 0.6, 0.8)
    elif kind == "offset_host":
        im = true_psf(c, c, 0.6 * F, fwhm, shape) + galaxy(c + 1.0, c - 6.0, 0.5 * F, 5.0, 0.5, 1.4)
    elif kind == "faint_irregular":
        Ff = 0.08 * F
        im = (true_psf(c, c, 0.3 * Ff, fwhm, shape)
              + galaxy(c - 2.5, c - 1.5, 0.45 * Ff, 4.5, 0.6, 0.5)
              + galaxy(c + 2.5, c + 1.5, 0.35 * Ff, 4.0, 0.7, 2.0))
    var = np.full(im.shape, 400.0) + np.clip(im, 0, None) * 0.05
    return im + rng.normal(0, np.sqrt(var)), var


def classify(kind, rng, shape, scale=1.0):
    per = {}
    for band, fwhm in SEEING.items():
        st, sv = scene("star", rng, shape, fwhm, F=1e5)
        p = fit_psf(st, sv, PIX)
        im, var = scene(kind, rng, shape, fwhm)
        bk = np.median(im[:3])
        im = (im - bk) * scale + bk
        per[band] = fit_stamp(im, var, PIX, psf=(p["alpha"], p["beta"]))
    return combine_bands(per), per


KINDS = ("double", "host", "offset_host", "faint_irregular", "single")
full = "--full" in sys.argv
t0 = time.time()
failures = []
if not full:
    rng = np.random.default_rng(3)
    for shape in ("moffat", "mismatched"):
        for kind in KINDS:
            v, per = classify(kind, rng, shape)
            bands = {b: (r["verdict"], round(r["sep_as"], 2)) for b, r in per.items()}
            print(f"{shape:10s} {kind:15s} -> {v:45s} {bands}")
            is_lens = v.startswith("LENS-LIKE")
            if (kind == "double") != is_lens:
                failures.append((shape, kind, v))
else:
    for scale, label in ((1.0, "bright r~18"), (0.08, "faint r~20.7")):
        for shape in ("moffat", "mismatched"):
            for kind in KINDS:
                out = Counter()
                for seed in range(12):
                    v, _ = classify(kind, np.random.default_rng(100 + seed), shape, scale)
                    out[v.split(":")[0]] += 1
                print(f"{label:13s} {shape:10s} {kind:15s} {dict(out)}")
                n_lens = out.get("LENS-LIKE double", 0)
                if (kind == "double" and n_lens < 11) or (kind != "double" and n_lens > 0):
                    failures.append((label, shape, kind, dict(out)))
print(f"{time.time() - t0:.1f}s total")
if failures:
    print("FAILURES:", failures)
    sys.exit(1)
print("ALL TWO-PSF TESTS PASSED")
