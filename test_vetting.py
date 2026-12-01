"""Offline test of weekly_sweep vetting rules with stubbed ANTARES / TAP."""
import sys, types, sqlite3, os, tempfile, importlib.util
from types import SimpleNamespace as NS
path = sys.argv[1]

# --- stubs --------------------------------------------------------------
DEC0 = -28.0
def off(ra, dec, d_as):          # shift east by d_as arcsec
    import math
    return ra + d_as / 3600 / math.cos(math.radians(dec)), dec
LOCI = {}
def mk(name, ra, dec, t0, t1):
    LOCI[name] = NS(ra=ra, dec=dec, properties={"oldest_alert_observation_time": t0,
                                                "newest_alert_observation_time": t1})
ac = types.ModuleType("antares_client"); acs = types.ModuleType("antares_client.search")
acs.get_by_id = lambda i: LOCI.get(i); acs.search = lambda q: []
sys.modules["antares_client"] = ac; sys.modules["antares_client.search"] = acs
nw = types.ModuleType("notify_windows"); nw.send_windows_notification = lambda *a: None
sys.modules["notify_windows"] = nw

DIA = []   # (id, ra, dec, n)
OBJ = []   # (id, ra, dec, rflux)
SRC_T = {} # dia id -> (t0, t1)
import re, math
class Svc:
    def search(self, q, maxrec=None):
        m = re.search(r"CIRCLE\('ICRS', ([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)", q)
        if "dp2.DiaSource" in q:
            i = int(re.search(r"diaObjectId = (\d+)", q).group(1)); t = SRC_T.get(i)
            return [{"t0": t[0] if t else None, "t1": t[1] if t else None}]
        ra, dec, r = map(float, m.groups())
        near = lambda a, d: 3600*math.hypot((a-ra)*math.cos(math.radians(dec)), d-dec) <= r*3600
        if "dp2.DiaObject" in q:
            return [{"diaObjectId": i, "ra": a, "dec": d, "nDiaSources": n} for i, a, d, n in DIA if near(a, d)]
        return [{"objectId": i, "coord_ra": a, "coord_dec": d, "r_psfFlux": f} for i, a, d, f in OBJ if near(a, d)]
rta = types.ModuleType("rubin_tap_adapter")
rta.get_tap_service = lambda *a, **k: Svc(); rta.fetch_objects_tap = lambda *a, **k: []
sys.modules["rubin_tap_adapter"] = rta

spec = importlib.util.spec_from_file_location("ws", path); ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)
tmp = tempfile.mkdtemp(); ws.SURVEY_DB = __import__("pathlib").Path(tmp, "t.db")
ws.VETTED_CSV = __import__("pathlib").Path(tmp, "v.csv"); ws.LOG_FILE = __import__("pathlib").Path(tmp, "l.log")

# --- cases ---------------------------------------------------------------
rows = []; flux = lambda m: 10 ** (-0.4 * (m - 31.4))
def case(tag, sep, lag, rungs=5, nA=30, nB=30, dm=0.5, tA=(61000, 61400), tB=(61000, 61400),
         same_dia=False, ant=True, objB=True, lag_unc=None):
    k = len(rows); ra, dec = 50 + k * 0.01, DEC0; rb, db = off(ra, dec, sep)
    ia, ib = f"ANT2026{tag:>12}"[:19].replace(" ", "a")+"a", None
    ia = ("ANT2026" + f"{k:02d}" + "a" * 16)[:19]; ib = ("ANT2026" + f"{k:02d}" + "b" * 16)[:19]
    if ant:
        mk(ia, ra, dec, *tA); mk(ib, rb, db, *tB); pid = f"{ia}x{ib}"
    else:
        pid = f"{9000+k}x{9100+k}"
    DIA.append((1000+k, ra, dec, nA)); SRC_T[1000+k] = tA
    if not same_dia: DIA.append((2000+k, rb, db, nB)); SRC_T[2000+k] = tB
    OBJ.append((3000+k, ra, dec, flux(20)))
    if objB: OBJ.append((4000+k, rb, db, flux(20 + dm)))
    rows.append(dict(pair_id=pid, anchor=tag, ra=ra, dec=dec, sep=sep, lag_days=lag, lag_unc=(0.1 * lag if lag_unc is None else lag_unc), score=0.5,
                     rungs=rungs, ra_b=rb, dec_b=db))
case("GOOD_compact", 2.0, 40)
case("GOOD_dp2_ids", 1.5, 30, ant=False)
case("wide_25as", 25.5, 40)
case("split_0p3", 0.3, 40)
case("few_dets_B", 2.0, 40, nB=3)
case("same_dia", 2.0, 40, same_dia=True)
case("dmag_4", 2.0, 40, dm=4.0)
case("lag_247_short_base", 2.0, 247.5, tA=(61000, 61250), tB=(61000, 61250))
case("low_overlap", 2.0, 10, tA=(61000, 61400), tB=(61390, 61790))
case("rungs_3", 2.0, 40, rungs=3)
case("no_objB", 2.0, 40, objB=False)
case("imprecise_lag", 2.0, 40, lag_unc=30.0)
c = sqlite3.connect(ws.SURVEY_DB)
import pandas as pd; pd.DataFrame(rows).to_sql("candidates", c, index=False); c.close()

surv = ws.vet_candidates()
got = sorted(s["anchor"] for s in surv)
print("SURVIVORS:", got)
print(open(ws.LOG_FILE).read())
assert got == ["GOOD_compact", "GOOD_dp2_ids"], got
print("ALL RULE TESTS PASSED")
