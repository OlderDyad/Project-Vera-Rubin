"""
validation_bench.py
───────────────────
Delay-recovery validation bench for Project Vera Rubin.

Question it answers: when lc_utils.measure_lag() is given real light curves
of lenses whose time delays are already published, how often does it get
the right answer, and are its error bars honest?

Data: ZTF public data-release light curves from IRSA (PSF photometry on
every science image, including epochs with no alert). These are far
denser than ALeRCE alert detections: ~200-1200 epochs per image per band.

Each lensed image is fetched separately with a small cone around its
measured position, so image labels (A, B, C, D) are explicit. Only systems
whose images ZTF resolves as separate sources are included.

Two modes per image pair:
  blind     — the survey's own lag search (default ±1500 d, 5-d bins).
              This is the honest test of rubin_survey_v3.py.
  windowed  — lag range scaled to the published delay (±(2Δt+100) d) with
              finer bins. This tests whether the delay is recoverable at
              all from these data, given a rough prior.

A pair "passes" if |measured − published| ≤ max(2σ, 5% of published), with
σ = measured (RSS bootstrap) and published errors in quadrature, AND the
sign (which image leads) is right where the image labels are confirmed.
σ/Δt is reported so that passes with uninformative error bars stand out.

Usage:
    python validation_bench.py                 # fetch (cached) + run
    python validation_bench.py --refresh       # re-download from IRSA
    python validation_bench.py --lens Q0957+561

Outputs:
    outputs/validation/validation_bench.csv
    outputs/validation/validation_bench.png
    outputs/validation/cache/<lens>_<image>.csv   (IRSA downloads)
    table validation_bench in outputs/survey_v3/survey_results.db
"""

import argparse
import io
import os
import sqlite3
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from lc_utils import measure_lag, prep_lc

OUT_DIR   = os.path.join("outputs", "validation")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
DB_PATH   = os.path.join("outputs", "survey_v3", "survey_results.db")
IRSA_URL  = ("https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
             "?POS=CIRCLE%20{ra:.6f}%20{dec:.6f}%20{r:.6f}"
             "&BANDNAME=g,r&FORMAT=csv")

# ══════════════════════════════════════════════════════════════════════════════
# BENCH CATALOG
# ══════════════════════════════════════════════════════════════════════════════
# Image positions: medians of ZTF DR source positions (IRSA), matched to the
# published image layout. labels_confirmed=False means the A/B assignment was
# made by brightness only, so the sign check is skipped for that system.
#
# Pairs: (leading image, trailing image, |delay| days, 1σ days, reference)

BENCH = {
    "Q0957+561": {
        "images": {"A": (150.336224, 55.898805), "B": (150.336838, 55.897135)},
        "labels_confirmed": True,       # A = northern image
        "pairs": [("A", "B", 417.0, 3.0, "Kundic+1997")],
    },
    "SDSS1004+4112": {
        "images": {"A": (151.145023, 41.210933), "B": (151.145507, 41.211913),
                   "C": (151.140945, 41.209683), "D": (151.141918, 41.213627)},
        "labels_confirmed": True,       # offsets match Inada+2003 layout
        "pairs": [("C", "A", 825.23, 0.46, "Munoz+2022"),
                  ("C", "B", 782.20, 0.43, "Munoz+2022"),
                  ("B", "A",  43.03, 0.63, "Munoz+2022 (AC-BC)")],
        # C→D = 2458.5 d exceeds what a ~7.5-yr ZTF baseline can test.
    },
    "SDSS1029+2623": {
        "images": {"A?": (157.308165, 26.389825), "BC?": (157.302015, 26.392253)},
        "labels_confirmed": False,      # A vs merged B+C not yet confirmed
        "pairs": [("A?", "BC?", 744.0, 10.0, "Fohlmeister+2013")],
    },
    "HE1104-1805": {
        "images": {"A": (166.639120, -18.356601), "B": (166.639961, -18.356969)},
        "labels_confirmed": False,      # A = brighter image
        "pairs": [("B", "A", 152.2, 3.0, "Poindexter+2007")],
    },
    "SDSS1001+5027": {
        "images": {"A": (150.369205, 50.465827), "B": (150.368140, 50.466246)},
        "labels_confirmed": False,      # A = brighter image
        "pairs": [("A", "B", 119.3, 3.3, "RathnaKumar+2013")],
    },
    "SDSS1206+4332": {
        "images": {"A": (181.623627, 43.539090), "B": (181.623619, 43.538255)},
        "labels_confirmed": False,      # A = brighter image
        "pairs": [("A", "B", 111.3, 3.0, "Eulaers+2013")],
    },
}

BLIND_RANGE = (-1500, 1500)
BLIND_BIN   = 5.0
PASS_FRAC   = 0.05     # 5% of published delay
PASS_NSIG   = 2.0


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

def _cone_radius(lens, img):
    """Half the distance to the nearest other image, capped at 1.0"."""
    ra0, dec0 = BENCH[lens]["images"][img]
    seps = []
    for k, (ra, dec) in BENCH[lens]["images"].items():
        if k == img:
            continue
        dra = (ra - ra0) * np.cos(np.radians(dec0)) * 3600
        seps.append(np.hypot(dra, (dec - dec0) * 3600))
    return min(1.0, 0.5 * min(seps)) if seps else 1.0


def fetch_image_lc(lens, img, refresh=False, timeout=180):
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = img.replace("?", "q")
    path = os.path.join(CACHE_DIR, f"{lens}_{safe}.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path)
    ra, dec = BENCH[lens]["images"][img]
    url = IRSA_URL.format(ra=ra, dec=dec, r=_cone_radius(lens, img) / 3600)
    for attempt in range(3):
        try:
            raw = urllib.request.urlopen(url, timeout=timeout).read()
            df  = pd.read_csv(io.BytesIO(raw))
            df.to_csv(path, index=False)
            return df
        except Exception as e:
            if attempt == 2:
                raise
            print(f"    retry {lens} {img}: {e}")
            time.sleep(5)


def clean_lc(df, max_magerr=0.25):
    """Quality cuts, nightly binning per band, magnitude → flux."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["mjd", "flux", "band"])
    d = df[(df["catflags"] == 0) & (df["magerr"] < max_magerr)].copy()
    d["band"]  = d["filtercode"].str[-1]
    d["night"] = np.floor(d["mjd"] - 0.5)
    d["flux"]  = 10 ** (-0.4 * (d["mag"] - 25.0))
    out = (d.groupby(["band", "night"], as_index=False)
             .agg(mjd=("mjd", "mean"), flux=("flux", "mean")))
    return out[["mjd", "flux", "band"]].sort_values("mjd").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# BENCH
# ══════════════════════════════════════════════════════════════════════════════

def run_pair(lcs, lead, trail, dt_pub, dt_err, mode):
    """measure_lag(trail, lead): a positive lag means `lead` leads."""
    tT, fT = prep_lc(lcs[trail])
    tL, fL = prep_lc(lcs[lead])
    if mode == "blind":
        rng, bw, sm = BLIND_RANGE, BLIND_BIN, 20.0
    else:
        w   = 2 * dt_pub + 100
        rng = (-w, w)
        bw  = float(np.clip(dt_pub / 50.0, 1.0, 5.0))
        sm  = 4 * bw
    m = measure_lag(tT, fT, tL, fL, lag_range=rng, bin_days=bw,
                    min_bin_days=bw, smooth_days=sm, n_boot=100, seed=0)
    return m, rng, bw


def evaluate(lens, lead, trail, dt_pub, dt_err, m, labels_confirmed):
    """
    PASS  — |measured| agrees with published within max(2σ, 5%), where σ is
            measured and published errors in quadrature, AND the sign is right
            (sign only checked where image labels are confirmed).
    Also returns precision = σ_meas / Δt_pub, so a pass with a huge error bar
    is visible as uninformative rather than counted as a success.
    """
    lag, unc = m["lag"], m["lag_unc"]
    found    = unc < 999
    sig      = np.hypot(unc, dt_err) if found else np.inf
    err_abs  = abs(abs(lag) - dt_pub)
    mag_ok   = found and err_abs <= max(PASS_NSIG * sig, PASS_FRAC * dt_pub)
    sign_raw = bool(lag > 0) if found else None
    sign_ok  = sign_raw if labels_confirmed else None
    passed   = bool(mag_ok and (sign_ok is not False))
    pull     = (abs(lag) - dt_pub) / sig if found else np.nan
    prec     = unc / dt_pub if found else np.nan
    return passed, sign_ok, sign_raw, err_abs, pull, prec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--refresh", action="store_true", help="re-download from IRSA")
    ap.add_argument("--lens", default=None, help="run one lens only")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║  VALIDATION BENCH — delay recovery on known lenses           ║")
    print("║  Data: ZTF public data-release light curves (IRSA)           ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    rows = []
    lenses = [args.lens] if args.lens else list(BENCH)
    for lens in lenses:
        cfg = BENCH[lens]
        print(f"  {lens}")
        lcs = {}
        for img in cfg["images"]:
            try:
                lcs[img] = clean_lc(fetch_image_lc(lens, img, args.refresh))
            except Exception as e:
                print(f"    ✗ fetch failed for image {img}: {e}")
                lcs[img] = clean_lc(None)
            nb = lcs[img]["band"].value_counts().to_dict() if len(lcs[img]) else {}
            print(f"    image {img:4s} nights per band: {nb}")

        for lead, trail, dt_pub, dt_err, ref in cfg["pairs"]:
            if len(lcs[lead]) < 30 or len(lcs[trail]) < 30:
                print(f"    {lead}→{trail}: too few epochs — skipped")
                continue
            for mode in ("blind", "windowed"):
                m, rng, bw = run_pair(lcs, lead, trail, dt_pub, dt_err, mode)
                passed, sign_ok, sign_raw, err_abs, pull, prec = evaluate(
                    lens, lead, trail, dt_pub, dt_err, m, cfg["labels_confirmed"])
                rows.append({
                    "lens": lens, "pair": f"{lead}->{trail}", "mode": mode,
                    "published_d": dt_pub, "published_err_d": dt_err, "reference": ref,
                    "measured_d": round(m["lag"], 1), "measured_err_d": round(m["lag_unc"], 1),
                    "peak_r": round(m["peak_r"], 3), "boot_ok": round(m["boot_ok"], 2),
                    "abs_error_d": round(err_abs, 1),
                    "pull_sigma": round(pull, 2) if np.isfinite(pull) else None,
                    "precision": round(prec, 3) if np.isfinite(prec) else None,
                    "sign_ok": sign_ok, "sign_as_labelled": sign_raw,
                    "labels_confirmed": cfg["labels_confirmed"],
                    "passed": passed,
                    "lag_range": f"{rng[0]:.0f},{rng[1]:.0f}", "bin_d": bw,
                    "n_lead": len(lcs[lead]), "n_trail": len(lcs[trail]),
                })
        print()

    if not rows:
        print("  No pairs measured.")
        return 1
    res = pd.DataFrame(rows)
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    res["run_utc"] = run_ts

    # ── Console table ────────────────────────────────────────────────────
    print(f"  {'Lens':15s} {'Pair':9s} {'Mode':8s} {'Published':>10s} "
          f"{'Measured':>16s} {'r':>5s} {'pull':>6s} {'sign':>5s}  {'σ/Δt':>5s}  Result")
    print("  " + "─" * 93)
    for _, r in res.iterrows():
        meas = (f"{r.measured_d:7.1f} ± {r.measured_err_d:5.1f}"
                if r.measured_err_d < 999 else f"{r.measured_d:7.1f}   (none)")
        if r.sign_ok is not None:
            sign = "✓" if r.sign_ok else "✗"
        elif r.sign_as_labelled is not None:
            sign = "(✓)" if r.sign_as_labelled else "(✗)"   # labels unconfirmed
        else:
            sign = "—"
        pull = f"{r.pull_sigma:+.1f}" if r.pull_sigma is not None else "  —"
        print(f"  {r.lens:15s} {r.pair:9s} {r['mode']:8s} {r.published_d:10.1f} "
              f"{meas:>16s} {r.peak_r:5.2f} {pull:>6s} {sign:>5s}  "
              f"{(f'{100*r.precision:4.0f}%' if r.precision is not None else '   —'):>5s}  "
              f"{'PASS' if r.passed else 'fail'}")

    for mode in ("blind", "windowed"):
        sub = res[res["mode"] == mode]
        good = sub[sub.passed & (sub.precision.astype(float) <= 0.10)]
        print(f"\n  {mode.upper():9s}: {int(sub.passed.sum())}/{len(sub)} pairs consistent with "
              f"published; {len(good)} of those with σ/Δt ≤ 10%")
    ok = res[(res["mode"] == "windowed") & res.pull_sigma.notna()
             & (res.abs_error_d < 0.5 * res.published_d)]
    if len(ok) >= 2:
        print(f"  Error-bar honesty (windowed, excluding wrong peaks): RMS pull = "
              f"{np.sqrt(np.mean(ok.pull_sigma.astype(float) ** 2)):.2f}"
              "  (≈1 means the bootstrap σ is about right)")

    # ── Save ─────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, "validation_bench.csv")
    res.to_csv(csv_path, index=False)
    print(f"\n  ✓ Saved {csv_path}")
    try:
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        res.assign(sign_ok=res.sign_ok.map({True: 1, False: 0, None: None}))\
           .to_sql("validation_bench", conn, if_exists="replace", index=False)
        conn.close()
        print(f"  ✓ Saved table validation_bench in {DB_PATH}")
    except Exception as e:
        print(f"  ⚠ DB save failed: {e}")

    _plot(res, os.path.join(OUT_DIR, "validation_bench.png"))
    return 0


def _plot(res, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed — no plot)")
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    lim = [10, 3000]
    ax.plot(lim, lim, color="0.6", lw=1, zorder=0)
    ax.fill_between(lim, [x * 0.95 for x in lim], [x * 1.05 for x in lim],
                    color="0.9", zorder=0, label="±5%")
    for mode, mk, col in (("blind", "o", "#c0504d"), ("windowed", "s", "#2f6db5")):
        sub = res[(res["mode"] == mode) & (res.measured_err_d < 999)]
        ax.errorbar(sub.published_d, sub.measured_d.abs(),
                    yerr=sub.measured_err_d.clip(upper=3000),
                    fmt=mk, color=col, ms=6, capsize=2, label=mode, alpha=0.85)
        for _, r in sub.iterrows():
            ax.annotate(f"{r.lens.split('+')[0]} {r.pair}", (r.published_d, abs(r.measured_d)),
                        fontsize=6, xytext=(4, 2), textcoords="offset points", color=col)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Published delay (days)"); ax.set_ylabel("Measured |delay| (days)")
    ax.set_title("Delay recovery — ZTF DR light curves, lc_utils.measure_lag")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  ✓ Saved {path}")


if __name__ == "__main__":
    sys.exit(main())
