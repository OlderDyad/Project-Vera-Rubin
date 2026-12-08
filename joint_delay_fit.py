"""
joint_delay_fit.py
──────────────────
Time-delay fit for a two-image lensed quasar using light curves from several
instruments at once (e.g. Gaia DR4 G 2014-2020 + Rubin LSST r/i 2025+).

Model
  Both images sample ONE intrinsic quasar light curve, modelled as a damped
  random walk (DRW, a Gaussian process with covariance s^2 exp(-|dt|/tau_d)).
  Image B is the same curve delayed by `delay` days. Every (image, instrument)
  group gets its own free magnitude offset, which absorbs:
    * filter / zero-point differences between instruments (Gaia G vs Rubin r),
    * the A/B flux ratio (magnification) in each band,
    * slow microlensing to first order.
  The offsets are linear parameters and are marginalised analytically
  (generalised least squares), so the only search is over the delay.

  Profile likelihood L(delay) on a grid -> best delay, 68% interval
  (Delta lnL = 0.5), and a false-alarm probability from simulated UNRELATED
  quasar pairs with the same sampling.

Sign convention: delay > 0 means image B lags image A (B(t) = A(t - delay)).

Input: a table with columns  image ('A'/'B'), inst (e.g. 'gaia_G', 'rubin_r'),
       t (MJD), mag, err.
  * load_gaia_dr4(...)   converts library/gaia_dr4_lightcurves.csv rows.
  * load_rubin_forced(...) converts an RSP ForcedSource export
    (columns: image, band, expMidptMJD, psfFlux, psfFluxErr).

Usage:
  python joint_delay_fit.py --fit EUC-W5                       # Gaia DR4 only
  python joint_delay_fit.py --fit EUC-W5 --rubin w5_rubin.csv  # Gaia + Rubin
  python joint_delay_fit.py --validate

Validation (python joint_delay_fit.py --validate): EUC-W5's real Gaia epochs
plus mock Rubin seasons, injected delays, recovery fraction vs years of Rubin.
"""
import argparse

import numpy as np
import pandas as pd

GAIA_ZP = 25.6874          # Gaia G zero point (e-/s -> mag)
NJY_ZP = 31.4              # nJy -> AB mag


# ── data loaders ─────────────────────────────────────────────────────────
def load_gaia_dr4(csv_path, alias, image_map):
    """
    Rows of library/gaia_dr4_lightcurves.csv for one library alias.
    image_map: {(lens_source_id, component_id): 'A' or 'B'}
    """
    d = pd.read_csv(csv_path)
    d = d[d.library_alias == alias]
    out = []
    for (ls, c), img in image_map.items():
        g = d[(d.lens_source_id == ls) & (d.component_id == c)]
        out.append(pd.DataFrame({
            "image": img, "inst": "gaia_G", "t": g.mjd.values,
            "mag": -2.5 * np.log10(g.g_flux.values) + GAIA_ZP,
            "err": 1.0857 * g.g_flux_error.values / g.g_flux.values}))
    return pd.concat(out, ignore_index=True)


def load_rubin_forced(csv_path, bands=("r", "i"), nightly=True):
    """RSP ForcedSource export with columns image, band, expMidptMJD, psfFlux, psfFluxErr."""
    d = pd.read_csv(csv_path)
    d = d[d.band.isin(bands) & (d.psfFlux > 0)]
    d = pd.DataFrame({"image": d.image, "inst": "rubin_" + d.band, "t": d.expMidptMJD,
                      "mag": -2.5 * np.log10(d.psfFlux) + NJY_ZP,
                      "err": 1.0857 * d.psfFluxErr / d.psfFlux})
    if nightly:                                   # average visits within a night
        d["night"] = np.floor(d.t - 0.5)
        w = 1 / d.err ** 2
        d = (d.assign(wm=d.mag * w, w=w).groupby(["image", "inst", "night"])
             .agg(t=("t", "mean"), wm=("wm", "sum"), w=("w", "sum")).reset_index())
        d = pd.DataFrame({"image": d.image, "inst": d.inst, "t": d.t,
                          "mag": d.wm / d.w, "err": 1 / np.sqrt(d.w)})
    return d.reset_index(drop=True)


# ── likelihood ───────────────────────────────────────────────────────────
def _design(groups):
    labels = sorted(set(groups))
    return np.array([[g == lab for lab in labels] for g in groups], float)


def lnlike(data, delay, sigma, tau_d, micro=0.0, micro_tau=3000.0, jitter=None):
    """
    Marginal log-likelihood of the delay (offsets marginalised, GP parameters fixed).
    Covariance = intrinsic DRW on delay-shifted times (shared by both images)
               + microlensing DRW on observed times, independent per image
               + measurement errors (+ optional extra scatter per instrument).
    """
    img = np.asarray(data.image.values, dtype=object)
    t_obs = data.t.values
    t = t_obs - np.where(img == "B", delay, 0.0)
    y = data.mag.values
    k = sigma ** 2 * np.exp(-np.abs(t[:, None] - t[None, :]) / tau_d)
    if micro > 0:
        same = img[:, None] == img[None, :]
        k += same * micro ** 2 * np.exp(-np.abs(t_obs[:, None] - t_obs[None, :]) / micro_tau)
    var = data.err.values ** 2
    for inst, j in (jitter or {}).items():
        var = var + (np.asarray(data.inst.values, dtype=object) == inst) * j ** 2
    k[np.diag_indices_from(k)] += var
    x = _design(list(zip(img, data.inst)))
    try:
        cho = np.linalg.cholesky(k)
    except np.linalg.LinAlgError:
        return -np.inf
    solve = lambda b: np.linalg.solve(cho.T, np.linalg.solve(cho, b))
    a = x.T @ solve(x)
    beta = np.linalg.solve(a, x.T @ solve(y))
    r = y - x @ beta
    return -0.5 * (r @ solve(r) + 2 * np.log(np.diag(cho)).sum() + np.linalg.slogdet(a)[1])


def fit_drw(data):
    """DRW amplitude and timescale from the images treated separately (delay not needed)."""
    best = (-np.inf, None)
    for sigma in (0.05, 0.1, 0.2, 0.3):
        for tau_d in (30, 100, 300, 1000):
            ll = sum(lnlike(data[data.image == im], 0.0, sigma, tau_d) for im in ("A", "B"))
            if ll > best[0]:
                best = (ll, (sigma, tau_d))
    return best[1]


def delay_profile(data, delays, sigma=None, tau_d=None, **noise):
    """noise: micro, micro_tau, jitter (see lnlike)."""
    if sigma is None:
        sigma, tau_d = fit_drw(data)
    ll = np.array([lnlike(data, d, sigma, tau_d, **noise) for d in delays])
    return ll, (sigma, tau_d)


def summarize(delays, ll):
    i = int(np.nanargmax(ll))
    inside = delays[ll >= ll[i] - 0.5]
    return {"delay": delays[i], "lo": inside.min(), "hi": inside.max(),
            "dlnL": ll[i] - np.nanmedian(ll)}


# ── simulation helpers ───────────────────────────────────────────────────
def drw_curve(t, sigma, tau_d, rng):
    order = np.argsort(t)
    ts = t[order]
    x = np.empty(len(t))
    x[0] = rng.normal(0, sigma)
    for k in range(1, len(ts)):
        c = np.exp(-(ts[k] - ts[k - 1]) / tau_d)
        x[k] = c * x[k - 1] + rng.normal(0, sigma * np.sqrt(1 - c * c))
    out = np.empty(len(t))
    out[order] = x
    return out


def simulate(template, delay, sigma, tau_d, rng, lensed=True, micro=0.0, micro_tau=3000.0, jitter=None):
    """
    New magnitudes on the template's sampling: lensed (shared curve) or unrelated.
    micro: rms (mag) of slow independent drifts per image (microlensing), DRW with micro_tau.
    jitter: {inst: extra rms (mag)} beyond the quoted errors (e.g. Gaia scan systematics).
    """
    d = template.copy()
    ta = d.t.values - np.where(d.image.values == "B", delay, 0.0)
    if lensed:
        sig = drw_curve(ta, sigma, tau_d, rng)
    else:
        sig = np.empty(len(d))
        for im in ("A", "B"):
            m = d.image.values == im
            sig[m] = drw_curve(d.t.values[m], sigma, tau_d, rng)
    if micro > 0:
        for im in ("A", "B"):
            m = d.image.values == im
            sig[m] += drw_curve(d.t.values[m], micro, micro_tau, rng)
    noise = d.err.values.copy()
    for inst, j in (jitter or {}).items():
        m = d.inst.values == inst
        noise[m] = np.hypot(noise[m], j)
    offs = {g: rng.normal(0, 0.5) for g in set(zip(d.image, d.inst))}
    d["mag"] = 20 + sig + np.array([offs[g] for g in zip(d.image, d.inst)]) + rng.normal(0, noise)
    return d


def false_alarm(data, delays, sigma, tau_d, observed_dlnl, n_sim=100, seed=3):
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_sim):
        sim = simulate(data, 0.0, sigma, tau_d, rng, lensed=False)
        ll, _ = delay_profile(sim, delays, sigma, tau_d)
        stats.append(summarize(delays, ll)["dlnL"])
    return float(np.mean(np.array(stats) >= observed_dlnl))


def mock_rubin(start_mjd, years, ra_season=(213, 45), per_year=40, err=0.02, rng=None):
    """
    Mock LSST r+i nightly points for a southern field: an observing season each
    year (day-of-year window), `per_year` nights split between r and i.
    """
    rng = rng or np.random.default_rng(0)
    rows = []
    y0 = int(np.floor((start_mjd - 51544.5) / 365.25 + 2000))
    for yr in range(years):
        s = 51544.5 + (y0 + yr - 2000) * 365.25 + ra_season[0]
        length = (ra_season[1] + 365 - ra_season[0]) % 365
        nights = np.sort(rng.uniform(s, s + length, per_year))
        for k, t in enumerate(nights):
            for im in ("A", "B"):
                rows.append({"image": im, "inst": "rubin_r" if k % 2 else "rubin_i",
                             "t": t, "mag": 0.0, "err": err})
    d = pd.DataFrame(rows)
    return d[d.t >= start_mjd].reset_index(drop=True)


def validate(gaia_csv, alias="EUC-W5", n_sim=20, seed=11, sigma=0.08, tau_d=300.0,
             micro=0.05, jitter=0.03):
    """
    Recovery of injected delays with the real Gaia epochs of `alias` plus mock
    Rubin seasons. Realistic defaults for W5: intrinsic DRW rms 0.08 mag
    (observed 7-9%), independent microlensing drifts of 0.05 mag per image,
    0.03 mag extra Gaia scatter. Also reports the false-alarm rate (unrelated
    pairs) on the same sampling, and where the REAL Gaia-only score falls.
    """
    g = pd.read_csv(gaia_csv)
    g = g[g.library_alias == alias]
    comps = sorted(g.groupby(["lens_source_id", "component_id"]).size().sort_values().index[-2:])
    gaia = load_gaia_dr4(gaia_csv, alias, {comps[0]: "A", comps[1]: "B"})
    rng = np.random.default_rng(seed)
    delays = np.arange(-1500, 1501, 20.0)
    jit = {"gaia_G": jitter}
    fitnoise = {"micro": micro, "jitter": jit}
    print(f"Validation on {alias}: {len(gaia)} Gaia points; DRW rms {sigma} mag, tau {tau_d} d; "
          f"microlensing {micro} mag; Gaia extra scatter {jitter} mag; {n_sim} sims per cell")
    print(f"{'true delay':>10} {'Rubin yrs':>9} {'recovered':>10} {'false alarms':>12}")
    real = None
    for yrs in (0, 2, 5):
        tmpl = gaia if yrs == 0 else pd.concat([gaia, mock_rubin(60900, yrs, rng=rng)], ignore_index=True)
        null = []
        for _ in range(n_sim):
            sim = simulate(tmpl, 0.0, sigma, tau_d, rng, lensed=False, micro=micro, jitter=jit)
            null.append(summarize(delays, delay_profile(sim, delays, sigma, tau_d, **fitnoise)[0])["dlnL"])
        thr = np.percentile(null, 95)
        if yrs == 0:
            real = summarize(delays, delay_profile(gaia, delays, sigma, tau_d, **fitnoise)[0])
        for true in (300.0, 950.0):
            ok = 0
            for _ in range(n_sim):
                sim = simulate(tmpl, true, sigma, tau_d, rng, lensed=True, micro=micro, jitter=jit)
                s = summarize(delays, delay_profile(sim, delays, sigma, tau_d, **fitnoise)[0])
                ok += (abs(s["delay"] - true) <= 50) and (s["dlnL"] > thr)
            print(f"{true:10.0f} {yrs:9d} {ok:7d}/{n_sim:<2d} {'5% (by construction)':>12}")
    print(f"Real {alias} Gaia-only: best {real['delay']:+.0f} d, score dlnL={real['dlnL']:.1f}")
    print("'recovered' = within 50 d AND above the 95th percentile of unrelated pairs.")


def fit(gaia_csv, alias, rubin_csv=None, sigma=0.08, tau_d=300.0, micro=0.05, jitter=0.03,
        n_sim=100, seed=5):
    """
    Delay fit for one library pair: Gaia DR4 (two best-sampled images = A, B)
    plus an optional Rubin ForcedSource export (with an 'image' column A/B).
    Returns a dict with the best delay, 68% interval, score and false-alarm rate.
    """
    g = pd.read_csv(gaia_csv)
    g = g[g.library_alias == alias]
    comps = sorted(g.groupby(["lens_source_id", "component_id"]).size().sort_values().index[-2:])
    data = load_gaia_dr4(gaia_csv, alias, {comps[0]: "A", comps[1]: "B"})
    if rubin_csv:
        data = pd.concat([data, load_rubin_forced(rubin_csv)], ignore_index=True)
    noise = {"micro": micro, "jitter": {"gaia_G": jitter}}
    delays = np.arange(-1500, 1501, 10.0)
    ll, _ = delay_profile(data, delays, sigma, tau_d, **noise)
    res = summarize(delays, ll)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_sim):
        sim = simulate(data, 0.0, sigma, tau_d, rng, lensed=False, micro=micro, jitter={"gaia_G": jitter})
        null.append(summarize(delays[::2], delay_profile(sim, delays[::2], sigma, tau_d, **noise)[0])["dlnL"])
    res["false_alarm"] = float(np.mean(np.array(null) >= res["dlnL"]))
    res["n_points"] = len(data)
    res["instruments"] = sorted(set(data.inst))
    return res


def main():
    ap = argparse.ArgumentParser(description="Multi-instrument lensed-quasar delay fit")
    ap.add_argument("--validate", action="store_true", help="recovery test with mock Rubin seasons")
    ap.add_argument("--fit", metavar="ALIAS", help="fit one library pair, e.g. EUC-W5")
    ap.add_argument("--rubin", help="Rubin ForcedSource CSV with columns image,band,expMidptMJD,psfFlux,psfFluxErr")
    ap.add_argument("--gaia", default="library/gaia_dr4_lightcurves.csv")
    ap.add_argument("--n-sim", type=int, default=20)
    a = ap.parse_args()
    if a.validate:
        validate(a.gaia, n_sim=a.n_sim)
    if a.fit:
        r = fit(a.gaia, a.fit, a.rubin, n_sim=max(a.n_sim, 100))
        print(f"{a.fit}: {r['n_points']} points from {', '.join(r['instruments'])}")
        print(f"  best delay {r['delay']:+.0f} d (68%: {r['lo']:+.0f} to {r['hi']:+.0f}), "
              f"score {r['dlnL']:.1f}, false-alarm probability {r['false_alarm']:.0%}")
        print("  A delay counts as detected only if the false-alarm probability is below ~1%.")


if __name__ == "__main__":
    main()
