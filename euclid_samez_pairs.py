"""
euclid_samez_pairs.py
─────────────────────
Wide-separation lensed-quasar search (the LONG-DELAY track).

Finds pairs of Euclid DR1 slitless-spectroscopy quasars 1.0-30" apart that
share the same redshift. Lensed images of one quasar have identical redshifts;
at these separations the two spectra do not overlap, so the test is clean
(unlike the sub-arcsecond compact track). Separation sets the time delay:
~1" pairs give weeks, ~5" pairs give months to years.

Contaminants measured on the DR1 deep fields (2026-12-02):
  * Stars classified 'qso' that pile up at fixed template redshifts
    (z = 1.02, 2.55, 3.51, 0.03, ...). Removed by dropping redshift "spikes"
    and by a Gaia proper-motion/parallax check on both members.
  * Faint extended 'qso' objects (misclassified galaxies). Removed by
    VIS < 23.5 and point_like_prob > 0.5.
  Results (2026-12-02): deep fields 7 same-z pairs vs 5.8 +/- 2.5 by chance ->
  EDFS-Z1 (1.24", z=1.88) and EDFS-Z2 (4.63", z=1.89) after Gaia. Wide survey
  (552k qso spectra) 82 vs 69 +/- 9 by chance -> 7 after Gaia, 5 kept after
  images/WISE (EUC-W1 2.4" with a possible red lens galaxy; W4-W7 15-27").
  Same-z alone is weak in the wide survey: most pairs there are chance matches.

Usage (PC or RSP; IRSA needs no account):
  python euclid_samez_pairs.py --survey deep
  python euclid_samez_pairs.py --survey wide           # ~552k quasars; ~110 cached batches, resumable
Outputs:
  outputs/euclid_samez/qso_<survey>.csv     downloaded quasar list (reused on rerun)
  outputs/euclid_samez/pairs_<survey>.csv   same-z pairs with Gaia flags and delay estimate
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from crossmatch_utils import gaia_cone
from delay_estimate import delay_range


OUT = os.path.join("outputs", "euclid_samez")
VIS_MAX = 23.5
POINT_LIKE_MIN = 0.5
SEP_MIN, SEP_MAX = 1.0, 30.0      # arcsec; below ~1" use the compact track (spectra overlap)
DZ_MAX = 0.005                    # |dz| / (1+z), ~1500 km/s
SPIKE_FACTOR = 4                  # a 0.01-wide z bin > 4x its local baseline (and > 10 extra) is a template spike

TABLES = {"deep": ("deep", "deep_survey", "deep"),
          "wide": ("wide_survey", "wide_survey", "wide_survey")}


def _post(q, timeout=600):
    """IRSA TAP sync via POST (long ID lists exceed the GET URL limit)."""
    import io
    import urllib.parse
    import urllib.request
    data = urllib.parse.urlencode({"QUERY": q, "FORMAT": "csv", "LANG": "ADQL", "REQUEST": "doQuery"}).encode()
    return pd.read_csv(io.BytesIO(urllib.request.urlopen("https://irsa.ipac.caltech.edu/TAP/sync",
                                                         data=data, timeout=timeout).read()))


def decode_position(object_id):
    """
    Euclid MER object_id encodes position: |id| = RA*1e7 followed by |Dec|*1e7 (9 digits),
    sign = sign of Dec. Verified to 0.0004" against the catalogue (2026-12-02).
    """
    oid = np.asarray(object_id, dtype=np.int64)
    a = np.abs(oid)
    return (a // 1_000_000_000) / 1e7, (a % 1_000_000_000) / 1e7 * np.sign(oid)


def download(survey, batch=1000, workers=4):
    """
    DR1 spectra classed 'qso' that have another such quasar within SEP_MAX, with
    VIS flux, point-like probability and redshift. Joining the full MER table times
    out for the wide survey, so: fetch all qso IDs (~40 s), decode positions, keep
    objects with a neighbour, then look up redshift + MER values in cached batches.
    """
    from concurrent.futures import ThreadPoolExecutor
    spe, mer, gal = TABLES[survey]
    path = os.path.join(OUT, f"qso_{survey}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    idp = os.path.join(OUT, f"qso_ids_{survey}.csv")
    if not os.path.exists(idp):
        _post(f"SELECT object_id, spe_qso_prob FROM euclid_dr1_spectro_z_spe_classification_{spe} "
              f"WHERE spe_class = 'qso'", timeout=900).to_csv(idp, index=False)
    ids = pd.read_csv(idp)
    ra, dec = decode_position(ids.object_id.values)
    r, d = np.radians(ra), np.radians(dec)
    xyz = np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]
    pr = np.array(sorted(cKDTree(xyz).query_pairs(np.radians(SEP_MAX / 3600))))
    keep = np.unique(pr.ravel()) if len(pr) else np.array([], int)
    ids = ids.iloc[keep].reset_index(drop=True)
    print(f"{len(ra)} qso spectra; {len(ids)} have another within {SEP_MAX} arcsec -> looking up "
          f"{(len(ids) + batch - 1) // batch} batches", flush=True)
    cdir = os.path.join(OUT, f"batches_{survey}")
    os.makedirs(cdir, exist_ok=True)

    def one(k):
        bp = os.path.join(cdir, f"b{k:05d}.csv")
        if os.path.exists(bp):
            return pd.read_csv(bp)
        sub = ids.iloc[k * batch:(k + 1) * batch]
        lst = ",".join(str(int(x)) for x in sub.object_id)
        for attempt in range(4):
            try:
                z = _post(f"SELECT object_id, spe_z, spe_z_rel FROM euclid_dr1_spectro_z_spe_galaxy_candidates_{gal} "
                          f"WHERE spe_rank = 0 AND object_id IN ({lst})")
                m = _post(f"SELECT object_id, point_like_prob, flux_vis_psf FROM euclid_dr1_mer_catalogue_{mer} "
                          f"WHERE object_id IN ({lst})")
                break
            except Exception as exc:
                print(f"  batch {k}: retry {attempt + 1} ({str(exc)[:60]})", flush=True)
                time.sleep(20)
        else:
            raise RuntimeError(f"batch {k} failed; rerun to resume")
        out = sub.merge(m, on="object_id", how="left").merge(z, on="object_id", how="left")
        out.to_csv(bp, index=False)
        return out

    n = (len(ids) + batch - 1) // batch
    parts, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        for k, part in enumerate(ex.map(one, range(n)), 1):
            parts.append(part)
            if k % 10 == 0 or k == n:
                print(f"  {k}/{n} batches ({(time.time() - t0) / 60:.0f} min)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["ra"], df["dec"] = decode_position(df.object_id.values)
    df.to_csv(path, index=False)
    return df


def clean(df):
    df = df.dropna(subset=["spe_z"]).copy()
    df["vis"] = -2.5 * np.log10(df.flux_vis_psf.clip(lower=1e-6)) + 23.9
    q = df[(df.vis < VIS_MAX) & (df.point_like_prob > POINT_LIKE_MIN)].copy()
    h, e = np.histogram(q.spe_z, bins=np.arange(0, 6.01, 0.01))
    # a spike = a 0.01-wide bin far above its local baseline (running median over +/-0.15 in z)
    base = pd.Series(h).rolling(31, center=True, min_periods=5).median().fillna(0).values
    spikes = e[:-1][(h > SPIKE_FACTOR * np.maximum(base, 1)) & (h - base > 10)]
    bad = np.zeros(len(q), bool)
    for s in spikes:
        bad |= np.abs(q.spe_z.values - (s + 0.005)) < 0.012
    print(f"{len(df)} quasars with z; {len(q)} bright point-like; "
          f"{bad.sum()} dropped at {len(spikes)} template-spike redshifts")
    return q[~bad].reset_index(drop=True)


def find_pairs(q, n_random=300):
    ra, de = np.radians(q.ra.values), np.radians(q.dec.values)
    xyz = np.c_[np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]
    pr = np.array(sorted(cKDTree(xyz).query_pairs(np.radians(SEP_MAX / 3600))))
    if not len(pr):
        return pd.DataFrame()
    i, j = pr[:, 0], pr[:, 1]
    sep = np.degrees(np.arccos(np.clip((xyz[i] * xyz[j]).sum(1), -1, 1))) * 3600
    z = q.spe_z.values

    def same(zz):
        return (np.abs(zz[i] - zz[j]) / (1 + (zz[i] + zz[j]) / 2) < DZ_MAX) & (sep >= SEP_MIN)

    m = same(z)
    rng = np.random.default_rng(0)
    rnd = [same(rng.permutation(z)).sum() for _ in range(n_random)]
    print(f"{(sep >= SEP_MIN).sum()} quasar pairs {SEP_MIN}-{SEP_MAX}\"; same redshift: {m.sum()} "
          f"(chance expectation {np.mean(rnd):.1f} +/- {np.std(rnd):.1f})")
    a, b = i[m], j[m]
    swap = q.vis.values[a] > q.vis.values[b]                     # A = brighter
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    return pd.DataFrame({
        "ra_a": q.ra.values[a], "dec_a": q.dec.values[a], "ra_b": q.ra.values[b], "dec_b": q.dec.values[b],
        "sep": sep[m], "z_a": z[a], "z_b": z[b], "zrel_a": q.spe_z_rel.values[a], "zrel_b": q.spe_z_rel.values[b],
        "vis_a": q.vis.values[a], "vis_b": q.vis.values[b],
        "id_a": q.object_id.astype("int64").values[a], "id_b": q.object_id.astype("int64").values[b],
    }).sort_values("sep").reset_index(drop=True)


def gaia_flags(p):
    out = []
    for r in p.itertuples(index=False):
        f = []
        for ra, dec in ((r.ra_a, r.dec_a), (r.ra_b, r.dec_b)):
            try:
                g = [s for s in gaia_cone(ra, dec, radius_arcsec=1.0) if s["dist_arcsec"] < 0.6]
                f.append("star" if any(s["is_star"] for s in g) else "ok")
            except Exception:
                f.append("err")
        out.append("/".join(f))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--survey", choices=["deep", "wide"], default="deep")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    q = clean(download(a.survey))
    p = find_pairs(q)
    if p.empty:
        print("No same-redshift pairs.")
        return 0
    print(f"Gaia check on {2 * len(p)} positions ...", flush=True)
    p["gaia"] = gaia_flags(p)
    est = [delay_range(r.sep, r.vis_b - r.vis_a, (r.z_a + r.z_b) / 2) for r in p.itertuples()]
    p["delay_days_mid"] = [round(e[1], 0) for e in est]
    p["delay_days_range"] = [f"{e[0]:.0f}-{e[2]:.0f}" for e in est]
    p["status"] = np.where(p.gaia.str.contains("star"), "reject: Gaia star", "candidate")
    path = os.path.join(OUT, f"pairs_{a.survey}.csv")
    p.to_csv(path, index=False)
    keep = p[p.status == "candidate"]
    print(f"\n{len(keep)} candidate pair(s) after Gaia (saved {path}):")
    for r in keep.itertuples():
        print(f"  ({r.ra_a:.5f}, {r.dec_a:+.5f})  sep {r.sep:5.2f}\"  z {r.z_a:.3f}/{r.z_b:.3f}  "
              f"VIS {r.vis_a:.1f}/{r.vis_b:.1f}  delay ~{r.delay_days_mid:.0f} d ({r.delay_days_range})")
    print("\nNext: python euclid_check.py --ra <ra> --dec <dec> --name <name>  (images), "
          "then add survivors to library/lens_candidates.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
