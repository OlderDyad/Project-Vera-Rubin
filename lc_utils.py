"""
lc_utils.py
───────────
Shared light curve utilities used by both calibrate_with_castles.py and lens_hunter.py.

Implements all defenses Gemini identified:
  1. Overlap filter  — discard pairs with < 1 year common window
  2. Density filter  — discard pairs where one curve has < 30% points of other
  3. ZDCF            — Z-transformed Discrete Correlation Function,
                       designed for irregular time-series without interpolation
                       (replaces scipy.signal.correlate for lag detection)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# DATA QUALITY FILTERS  (Gemini's pre-flight checks)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class QualityReport:
    pair_id:          str
    n_A:              int
    n_B:              int
    overlap_days:     float
    density_ratio:    float   # min(nA,nB) / max(nA,nB)
    passes_overlap:   bool
    passes_density:   bool
    passes_all:       bool
    reject_reason:    str


def quality_check(lc_A: pd.DataFrame,
                  lc_B: pd.DataFrame,
                  pair_id: str = "pair",
                  min_overlap_days: float = 365.0,
                  min_density_ratio: float = 0.30) -> QualityReport:
    """
    Pre-flight data quality check.
    Returns a QualityReport. Only proceed to scoring if passes_all is True.

    Gemini's two rules:
      - Overlap filter:  common MJD window must be >= min_overlap_days (default 1 yr)
      - Density filter:  shorter curve must have >= 30% points of longer curve
    """
    t_A = lc_A["mjd"].values
    t_B = lc_B["mjd"].values

    overlap_start = max(t_A.min(), t_B.min())
    overlap_end   = min(t_A.max(), t_B.max())
    overlap_days  = max(0.0, overlap_end - overlap_start)

    n_A = len(lc_A)
    n_B = len(lc_B)
    density_ratio = min(n_A, n_B) / max(n_A, n_B) if max(n_A, n_B) > 0 else 0.0

    passes_overlap = overlap_days  >= min_overlap_days
    passes_density = density_ratio >= min_density_ratio

    reasons = []
    if not passes_overlap:
        reasons.append(f"overlap {overlap_days:.0f}d < {min_overlap_days:.0f}d")
    if not passes_density:
        reasons.append(f"density ratio {density_ratio:.2f} < {min_density_ratio:.2f}")

    return QualityReport(
        pair_id        = pair_id,
        n_A            = n_A,
        n_B            = n_B,
        overlap_days   = overlap_days,
        density_ratio  = density_ratio,
        passes_overlap = passes_overlap,
        passes_density = passes_density,
        passes_all     = passes_overlap and passes_density,
        reject_reason  = "; ".join(reasons) if reasons else "OK",
    )


# ══════════════════════════════════════════════════════════════════════════════
# ZDCF  (Z-transformed Discrete Correlation Function)
# ══════════════════════════════════════════════════════════════════════════════
#
# The ZDCF (Alexander 1997) calculates time lags directly from data point
# PAIRS, not from an interpolated grid. This eliminates the np.interp trap
# Gemini identified — no flat lines, no spurious 0-lag peaks.
#
# Algorithm:
#   1. For every pair of points (t_i from A, t_j from B), compute lag = t_i - t_j
#   2. Bin the pairs by lag
#   3. In each bin, compute the Fisher Z-transformed correlation coefficient
#   4. The strongest POSITIVE peak (smoothed, contiguous half-max centroid) is
#      the lag; measure_lag() adds an RSS bootstrap uncertainty
#
# Reference: Alexander, T. 1997, ASSL, 218, 163

def zdcf(t_A: np.ndarray, f_A: np.ndarray,
         t_B: np.ndarray, f_B: np.ndarray,
         lag_range: Tuple[float, float] = (-90, 90),
         n_bins: int = 60,
         min_pairs_per_bin: int = 11) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z-transformed Discrete Correlation Function (Alexander 1997).

    For every pair (t_i from A, t_j from B) the lag is t_i - t_j.  Pairs are
    binned by lag and, in each bin, a proper Pearson correlation coefficient
    is computed from that bin's own pairs (own means / own std devs), then
    Fisher z-transformed.  Bins with fewer than min_pairs_per_bin pairs are
    NaN (Alexander recommends >= 11).

    Sign convention: a positive peak at lag L means B leads A by L days,
    i.e. shifting B by +L (t_B + L) aligns it with A.

    Returns
    -------
    lag_centers : center of each lag bin (days)
    zdcf_vals   : Fisher z of the per-bin correlation coefficient (NaN = too few pairs)
    n_pairs     : number of data pairs per bin
    """
    lag_min, lag_max = lag_range
    edges   = np.linspace(lag_min, lag_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    L  = (t_A[:, None] - t_B[None, :]).ravel()
    a  = np.broadcast_to(f_A[:, None], (len(t_A), len(t_B))).ravel()
    b  = np.broadcast_to(f_B[None, :], (len(t_A), len(t_B))).ravel()

    idx = np.searchsorted(edges, L, side="right") - 1
    ok  = (idx >= 0) & (idx < n_bins)
    idx, a, b = idx[ok], a[ok], b[ok]

    n   = np.bincount(idx, minlength=n_bins).astype(float)
    sa  = np.bincount(idx, a,     minlength=n_bins)
    sb  = np.bincount(idx, b,     minlength=n_bins)
    saa = np.bincount(idx, a * a, minlength=n_bins)
    sbb = np.bincount(idx, b * b, minlength=n_bins)
    sab = np.bincount(idx, a * b, minlength=n_bins)

    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sab / n - (sa / n) * (sb / n)
        va  = saa / n - (sa / n) ** 2
        vb  = sbb / n - (sb / n) ** 2
        r   = cov / np.sqrt(va * vb)

    good = (n >= min_pairs_per_bin) & (va > 0) & (vb > 0) & np.isfinite(r)
    zdcf_vals = np.full(n_bins, np.nan)
    zdcf_vals[good] = np.arctanh(np.clip(r[good], -0.9999, 0.9999))

    return centers, zdcf_vals, n.astype(int)


def _pick_peak(lag_centers: np.ndarray, zdcf_vals: np.ndarray,
               smooth_days: float = 20.0):
    """
    Locate the strongest POSITIVE correlation peak.
    Returns (signed_lag, half_width, peak_r) or (nan, nan, nan).

    - Anti-correlation dips are never selected (the old |z| argmax let them win).
    - z is smoothed over ~smooth_days so a single noisy bin can't win.
    - Lag = z-weighted centroid of the contiguous region above half max.
    - Width = half of that contiguous region (old code used every bin above
      half max anywhere in the range, which inflated it to hundreds of days).
    """
    valid = ~np.isnan(zdcf_vals)
    if valid.sum() < 3:
        return np.nan, np.nan, np.nan

    bw = float(lag_centers[1] - lag_centers[0])
    k  = max(1, int(round(smooth_days / bw)))
    z0 = np.where(valid, zdcf_vals, 0.0)
    if k > 1:
        w  = np.ones(k)
        num = np.convolve(z0, w, "same")
        den = np.convolve(valid.astype(float), w, "same")
        with np.errstate(invalid="ignore", divide="ignore"):
            zs = num / den
    else:
        zs = z0.copy()
    zs[~valid] = -np.inf

    i  = int(np.argmax(zs))
    pk = zs[i]
    if not np.isfinite(pk) or pk <= 0:
        return np.nan, np.nan, np.nan

    lo = i
    while lo > 0 and zs[lo - 1] >= pk / 2:
        lo -= 1
    hi = i
    while hi < len(zs) - 1 and zs[hi + 1] >= pk / 2:
        hi += 1

    wts = np.clip(zs[lo:hi + 1], 0, None)
    lag = float((lag_centers[lo:hi + 1] * wts).sum() / wts.sum())
    hw  = max((lag_centers[hi] - lag_centers[lo]) / 2.0, bw)
    return lag, float(hw), float(np.tanh(pk))


def best_lag_from_zdcf(lag_centers: np.ndarray,
                        zdcf_vals: np.ndarray,
                        n_pairs: np.ndarray) -> Tuple[float, float]:
    """
    Backward-compatible wrapper: returns (|lag|, half-width) of the strongest
    positive ZDCF peak, or (0.0, 999.0) if none.  Prefer measure_lag(), which
    keeps the sign and gives a bootstrap uncertainty.
    """
    lag, hw, _ = _pick_peak(lag_centers, zdcf_vals)
    if not np.isfinite(lag):
        return 0.0, 999.0
    return float(abs(lag)), float(hw)


def measure_lag(t_A: np.ndarray, f_A: np.ndarray,
                t_B: np.ndarray, f_B: np.ndarray,
                lag_range: Tuple[float, float] = (-900, 900),
                bin_days: float = 5.0,
                min_bin_days: float = 5.0,
                min_pairs_per_bin: int = 11,
                smooth_days: float = 20.0,
                n_boot: int = 50,
                seed: int = 0) -> dict:
    """
    Measure the time delay between two light curves.

    Point estimate from the full-data ZDCF; uncertainty from random-subset
    selection (RSS) bootstrap (Peterson et al. 1998): resample each curve
    with replacement (duplicates dropped), re-run ZDCF + peak pick, and take
    the 16th–84th percentile half-range of the recovered lags (floored at one
    bin width). The peak's half-max width is NOT used: it measures how slowly
    the quasar varies, not how well the peak is located. validation_bench.py
    shows this bootstrap still UNDER-estimates real errors (RMS pull ~5).

    If fewer than half the bootstrap realisations find a peak, the lag is
    treated as unconstrained (lag_unc = 999).

    Returns dict:
      lag        signed lag (days); shift B by +lag to align with A
      lag_abs    |lag|
      lag_unc    bootstrap 1-sigma (days)
      peak_r     correlation coefficient at the peak
      peak_width half-max half-width of the full-data peak (days)
      boot_ok    fraction of bootstrap runs that found a peak
      centers, zdcf, n_pairs  — full-data ZDCF arrays
    """
    bw     = max(float(bin_days), float(min_bin_days))
    n_bins = max(10, int(round((lag_range[1] - lag_range[0]) / bw)))

    cs, zv, npr = zdcf(t_A, f_A, t_B, f_B, lag_range, n_bins, min_pairs_per_bin)
    lag, hw, r  = _pick_peak(cs, zv, smooth_days)

    out = {"lag": 0.0, "lag_abs": 0.0, "lag_unc": 999.0, "peak_r": 0.0,
           "peak_width": 999.0, "boot_ok": 0.0,
           "centers": cs, "zdcf": zv, "n_pairs": npr}
    if not np.isfinite(lag):
        return out
    out.update(lag=lag, lag_abs=abs(lag), peak_r=r, peak_width=hw)

    if n_boot and n_boot > 0:
        rng  = np.random.default_rng(seed)
        lags = []
        for _ in range(n_boot):
            ia = np.unique(rng.integers(0, len(t_A), len(t_A)))
            ib = np.unique(rng.integers(0, len(t_B), len(t_B)))
            c2, z2, _ = zdcf(t_A[ia], f_A[ia], t_B[ib], f_B[ib],
                             lag_range, n_bins, min_pairs_per_bin)
            l2, _, _ = _pick_peak(c2, z2, smooth_days)
            if np.isfinite(l2):
                lags.append(l2)
        out["boot_ok"] = len(lags) / n_boot
        if out["boot_ok"] >= 0.5:
            p16, p84 = np.percentile(lags, [16, 84])
            out["lag_unc"] = float(max((p84 - p16) / 2.0, bw))
    else:
        out["lag_unc"] = hw
        out["boot_ok"] = 1.0
    return out


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE: prepare light curve for ZDCF
# ══════════════════════════════════════════════════════════════════════════════

def prep_lc(lc: pd.DataFrame,
            flux_col: str = "flux",
            time_col: str = "mjd",
            sigma_clip: float = 4.0,
            band_col: str = "band") -> Tuple[np.ndarray, np.ndarray]:
    """
    Clean and prepare a light curve for ZDCF.
    - Drops NaN values
    - Sigma-clips outliers (per band if a band column is present)
    - If a band column is present, each band is normalised to zero mean /
      unit variance before the bands are merged.  Without this, ZTF g and r
      points sit at different flux levels and the g/r offset — not the
      quasar's variability — dominates the correlation.
    - Returns (times, fluxes) as numpy arrays sorted by time
    """
    cols = [time_col, flux_col] + ([band_col] if band_col in lc.columns else [])
    df = lc[cols].dropna().copy()

    def _clip(g):
        f   = g[flux_col].values
        med = np.median(f)
        mad = np.median(np.abs(f - med)) * 1.4826
        if mad <= 0:
            return g
        return g[np.abs(f - med) < sigma_clip * mad]

    if band_col in df.columns and df[band_col].nunique() > 1:
        parts = []
        for _, g in df.groupby(band_col):
            g = _clip(g)
            if len(g) < 5:
                continue
            g = g.copy()
            s = g[flux_col].std()
            g[flux_col] = (g[flux_col] - g[flux_col].mean()) / (s if s > 0 else 1.0)
            parts.append(g)
        if parts:
            df = pd.concat(parts)
    else:
        df = _clip(df)

    df = df.sort_values(time_col)
    return df[time_col].values, df[flux_col].values


# ══════════════════════════════════════════════════════════════════════════════
# QUICK SELF-TEST
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Testing lc_utils.py ...\n")

    rng = np.random.default_rng(42)

    # Simulate two light curves with a known 14-day lag and unequal sampling
    t_dense = np.sort(rng.uniform(58000, 58600, 400))   # 400 pts
    t_sparse = np.sort(rng.uniform(58100, 58500, 80))    # 80 pts (sparse)

    signal_fn = lambda t: np.sin(t / 60) + 0.3 * np.sin(t / 20) + rng.normal(0, 0.05, len(t))

    f_dense  = signal_fn(t_dense)
    f_sparse = signal_fn(t_sparse - 14.0) * 0.7 + rng.normal(0, 0.05, len(t_sparse))

    lc_A = pd.DataFrame({"mjd": t_dense,  "flux": f_dense})
    lc_B = pd.DataFrame({"mjd": t_sparse, "flux": f_sparse})

    # ── Quality check ────────────────────────────────────────────────────────
    qr = quality_check(lc_A, lc_B, pair_id="test_pair")
    print(f"Quality check: overlap={qr.overlap_days:.0f}d  "
          f"density={qr.density_ratio:.2f}  passes={qr.passes_all}")
    print(f"Reject reason: {qr.reject_reason}\n")

    # ── ZDCF ────────────────────────────────────────────────────────────────
    tA, fA = prep_lc(lc_A)
    tB, fB = prep_lc(lc_B)

    centers, zvals, npairs = zdcf(tA, fA, tB, fB, lag_range=(-60, 60), n_bins=50)
    best, unc = best_lag_from_zdcf(centers, zvals, npairs)

    print(f"ZDCF result:   best lag = {best:.1f} days  (true = 14.0 days)")
    print(f"               uncertainty = ± {unc:.1f} days")
    print(f"               recovered: {'✓' if abs(best - 14.0) <= 3 else '✗'}")