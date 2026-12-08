"""
gaia_dr4_lightcurves.py
───────────────────────
Gaia DR4 per-image light curves (July 2014 - January 2020) for library
candidates that Gaia DR4's gravitational-lens module also found, plus a
time-delay search with an honest chance estimate.

Input : library/gaia_dr4_gravlens_library_matches.csv  (library <-> Gaia DR4 GravLens matches)
Output: library/gaia_dr4_lightcurves.csv               (visit-averaged G flux per image)
        library/gaia_dr4_delay_fits.csv                (ZDCF + joint multi-instrument GP delay fit)
        library/gaia_dr4_variability.csv               (rms, reduced chi2 per image)
        library/figures/gaia_dr4_<alias>_delay.png     (light curves + ZDCF vs chance band)

Data: gaiadr4.grav_lens_observation via the ESA Gaia archive TAP (no account).
Epochs are Gaia days since J2010.0 (TCB); MJD = epoch + 55197.

Method
  * Transits within 2 days are averaged into one "visit" (Gaia scans a source
    twice ~106 min apart, and often again within a day).
  * Variability: reduced chi2 of the visit fluxes about their weighted mean.
  * Delay: ZDCF (lc_utils.zdcf) over +/-1500 d between the two best-sampled
    images. Chance level: 300 pairs of UNRELATED damped-random-walk quasars with
    the same sampling and S/N; the fraction whose highest peak (any lag) beats
    the observed one is the false-alarm probability.

Caveat: for pairs closer than ~1" Gaia blends the images, and the blended flux
changes with scan direction, which can mimic variability. Treat sub-arcsecond
systems (EDFS-a_239, EDFS-b_321) as unreliable here.

Result 2026-12-08: all quasars vary; EUC-W5 (both images, 52 visits each) peak
r=0.57 at +950 d is NOT significant (false-alarm 22-46%). Gaia alone cannot
measure these delays; Gaia 2014-2020 + Rubin LSST 2025+ gives a ~10-year baseline.

Joint fit: joint_delay_fit.py (Gaia + Rubin, per-instrument offsets, microlensing).
Drop a Rubin export at library/rubin_<alias>.csv and rerun to include it.

Usage:  python gaia_dr4_lightcurves.py
"""
import io
import os
import urllib.parse
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lc_utils import zdcf
import joint_delay_fit

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
LIB = "library"
MATCHES = os.path.join(LIB, "gaia_dr4_gravlens_library_matches.csv")
SUBARCSEC = {"EDFS-a_239", "EDFS-b_321"}
# Rubin ForcedSource exports to add to the joint fit when available (image,band,expMidptMJD,psfFlux,psfFluxErr)
RUBIN = {al: p for al, p in (("EUC-W5", "library/rubin_EUC-W5.csv"), ("EUC-W7", "library/rubin_EUC-W7.csv"))
         if os.path.exists(p)}
LAG_RANGE, N_BINS, MIN_PAIRS, N_SIM = (-1500, 1500), 30, 11, 300


def gaia_query(adql, timeout=300):
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode()
    return pd.read_csv(io.BytesIO(urllib.request.urlopen(GAIA_TAP, data=data, timeout=timeout).read()))


def visits(g):
    g = g.sort_values("epoch")
    grp = (g.epoch.diff() > 2).cumsum()
    w = 1 / g.g_flux_error ** 2
    out = pd.DataFrame({
        "t": g.epoch.groupby(grp).mean(),
        "f": (g.g_flux * w).groupby(grp).sum() / w.groupby(grp).sum(),
        "e": 1 / np.sqrt(w.groupby(grp).sum()),
        "n": g.epoch.groupby(grp).size()})
    return out.reset_index(drop=True)


def zdcf_peak(a, b):
    fa = (a.f - a.f.mean()) / a.f.std()
    fb = (b.f - b.f.mean()) / b.f.std()
    lc, z, n = zdcf(a.t.values, fa.values, b.t.values, fb.values,
                    lag_range=LAG_RANGE, n_bins=N_BINS, min_pairs_per_bin=MIN_PAIRS)
    return lc, np.tanh(z), n


def chance(a, b, n_sim=N_SIM, tau=300.0, seed=1):
    """Max-r over all lags for unrelated DRW quasars sampled like a and b."""
    rng = np.random.default_rng(seed)

    def drw(t):
        x = np.zeros(len(t))
        x[0] = rng.normal()
        for i in range(1, len(t)):
            c = np.exp(-(t[i] - t[i - 1]) / tau)
            x[i] = c * x[i - 1] + rng.normal(0, np.sqrt(1 - c * c))
        return x

    peaks, curves = [], []
    for _ in range(n_sim):
        sa = a.copy(); sb = b.copy()
        sa["f"] = drw(a.t.values) + rng.normal(0, (a.e / a.f.std()).values)
        sb["f"] = drw(b.t.values) + rng.normal(0, (b.e / b.f.std()).values)
        lc, r, _ = zdcf_peak(sa, sb)
        peaks.append(np.nanmax(r)); curves.append(r)
    return np.array(peaks), np.nanpercentile(np.array(curves), [2.5, 97.5], axis=0)


def main():
    m = pd.read_csv(MATCHES)
    ids = ",".join(str(x) for x in m.lens_source_id.unique())
    obs = gaia_query(
        "SELECT lens_source_id, component_id, transit_id, epoch, g_mag, g_flux, g_flux_error "
        f"FROM gaiadr4.grav_lens_observation WHERE lens_source_id IN ({ids})")
    obs = obs[np.isfinite(obs.g_flux) & (obs.g_flux > 0)]
    obs = obs.merge(m[["lens_source_id", "component_id", "library_alias"]].drop_duplicates(),
                    on=["lens_source_id", "component_id"])

    rows, var, lcs = [], [], {}
    for (al, ls, c), g in obs.groupby(["library_alias", "lens_source_id", "component_id"]):
        v = visits(g)
        lcs.setdefault(al, []).append((ls, c, v))
        for r in v.itertuples():
            rows.append({"library_alias": al, "lens_source_id": ls, "component_id": c,
                         "epoch_gaia_d": round(r.t, 4), "mjd": round(r.t + 55197.0, 4),
                         "g_flux": r.f, "g_flux_error": r.e, "n_transits": r.n})
        if len(v) >= 4:
            w = 1 / v.e ** 2
            mu = (v.f * w).sum() / w.sum()
            var.append({"library_alias": al, "lens_source_id": ls, "component_id": c,
                        "n_transits": len(g), "n_visits": len(v),
                        "g_mag_median": round(-2.5 * np.log10(v.f.median()) + 25.6874, 2),
                        "rms_pct": round(100 * v.f.std() / v.f.median(), 1),
                        "err_pct": round(100 * v.e.median() / v.f.median(), 1),
                        "chi2r": round((((v.f - mu) / v.e) ** 2).sum() / (len(v) - 1), 1),
                        "note": "blended sub-arcsec pair; scan-angle effects" if al in SUBARCSEC else ""})
    pd.DataFrame(rows).to_csv(os.path.join(LIB, "gaia_dr4_lightcurves.csv"), index=False)
    pd.DataFrame(var).to_csv(os.path.join(LIB, "gaia_dr4_variability.csv"), index=False)
    print(pd.DataFrame(var).to_string(index=False))

    fits = []
    for al, lst in lcs.items():
        lst = sorted(lst, key=lambda x: -len(x[2]))
        if len(lst) < 2 or len(lst[1][2]) < 15 or al in SUBARCSEC:
            continue
        (la, ca, a), (lb, cb, b) = lst[0], lst[1]
        lc, r, n = zdcf_peak(a, b)
        i = np.nanargmax(r)
        peaks, band = chance(a, b)
        fap = np.mean(peaks >= r[i])
        print(f"{al}: ZDCF peak r={r[i]:.2f} at lag {lc[i]:+.0f} d; chance of a peak this high = {fap:.0%}")
        jf = joint_delay_fit.fit(os.path.join(LIB, "gaia_dr4_lightcurves.csv"), al, rubin_csv=RUBIN.get(al))
        print(f"{al}: joint GP fit {jf['delay']:+.0f} d (68% {jf['lo']:+.0f}..{jf['hi']:+.0f}), "
              f"false-alarm {jf['false_alarm']:.0%}, instruments {', '.join(jf['instruments'])}")
        fits.append({"library_alias": al, "zdcf_peak_r": round(r[i], 2), "zdcf_lag_d": lc[i], "zdcf_false_alarm": round(fap, 2),
                     "gp_delay_d": jf["delay"], "gp_lo_d": jf["lo"], "gp_hi_d": jf["hi"],
                     "gp_false_alarm": round(jf["false_alarm"], 2), "instruments": "+".join(jf["instruments"]),
                     "n_points": jf["n_points"], "detected": jf["false_alarm"] < 0.01})
        fig, ax = plt.subplots(2, 1, figsize=(9, 7))
        for (v, lab) in ((a, f"{la} c{ca}"), (b, f"{lb} c{cb}")):
            mag = -2.5 * np.log10(v.f) + 25.6874
            ax[0].errorbar(v.t + 55197, mag - np.median(mag), 1.0857 * v.e / v.f, fmt="o", ms=3, label=lab)
        ax[0].invert_yaxis(); ax[0].set_xlabel("MJD"); ax[0].set_ylabel("G − median (mag)")
        ax[0].set_title(f"{al}: Gaia DR4 light curves of the two images (2014–2020)"); ax[0].legend(fontsize=7)
        ax[1].fill_between(lc, band[0], band[1], color="0.85", label="95% range for unrelated quasars")
        ax[1].plot(lc, r, "o-", ms=3, label="observed")
        ax[1].axhline(0, color="0.5", lw=0.5)
        ax[1].set_xlabel("lag (days)"); ax[1].set_ylabel("correlation r (ZDCF)")
        ax[1].set_title(f"peak r = {r[i]:.2f} at {lc[i]:+.0f} d; chance of this peak or higher: {fap:.0%}", fontsize=9)
        ax[1].legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(LIB, "figures", f"gaia_dr4_{al}_delay.png"), dpi=120)
        plt.close(fig)
    pd.DataFrame(fits).to_csv(os.path.join(LIB, "gaia_dr4_delay_fits.csv"), index=False)


if __name__ == "__main__":
    main()
