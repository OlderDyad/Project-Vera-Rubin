# Project Vera Rubin — Combined Technical & Scientific Review

**Date:** December 1, 2026  
**Scope:** Full technical and scientific audit of `E:\Downloads\rubin_discovery_toolkit\rubin_discovery` (discovery engine, ZDCF time-delay core, Rubin TAP/ANTARES adapters, validation bench, catalog cross-matching, cosmology modules, and operational automation), combining the Carbon and Neon reviews.

---

## 1. Executive Assessment

**Overall Verdict:** Project Vera Rubin has a **strong scientific core, unusually high epistemic integrity, and working end-to-end infrastructure**, but suffered from **specific algorithmic leaks and schema mismatches** that allowed simulated DP0.2 objects, single-AGN subtraction artifacts, and seasonal cadence gaps to outscore genuine compact lenses. In addition, with live Rubin currently spanning ~1 short observing season plus a ~240-day seasonal gap, **inverting the discovery funnel**—searching `dp2.Object` + `dp2.DiaObject` directly for compact variable point-source pairs first, then visually inspecting DP2 cutouts and tracking time delays as Season 2 builds—is far better matched to current Rubin data than blind ZDCF alone.

### Key Strengths
1. **Exemplary Scientific Honesty (`science_gate.py` & `validation_bench.py`):** [`science_gate.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/science_gate.py#L1-L57) explicitly gates interpretive $H_0$ claims from the model-dependent scaling estimator, and [`validation_bench.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/validation_bench.py#L1-L345) benchmarks blind vs. windowed ZDCF recovery and error-bar honesty (`pull_sigma`) on dense IRSA ZTF DR light curves.
2. **Clear, Validated ZDCF Core (`lc_utils.py`):** Per-bin Fisher $z$-transformed Pearson correlation ([`lc_utils.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/lc_utils.py#L100-L153)), contiguous half-maximum positive-peak centroiding ([`_pick_peak`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/lc_utils.py#L155-L200)), and per-band zero-mean/unit-variance normalization ([`prep_lc`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/lc_utils.py#L286-L329)) recover `Q0957+561` blind ($407.4 \pm 6.1\text{ d}$ vs. $417.0\text{ d}$, $r = 0.933$) and `SDSS1004+4112` C→B blind ($760.8 \pm 5.3\text{ d}$ vs. $782.2\text{ d}$, $r = 0.790$).
3. **Unambiguous Publication Target & Complementarity to TDCOSMO 2026:**
   * TDCOSMO 2026 (`arXiv:2610.14781`, `2610.14881`) achieved a ~3% $H_0$ ($71.1^{+2.4}_{-2.3}\text{ km s}^{-1}\text{ Mpc}^{-1}$) using JWST/HST imaging and spatially resolved kinematics on **11 already-known legacy lenses**.
   * They do **not** perform blind alert discovery. Project Vera Rubin sits upstream: finding *previously uncatalogued* time-delay lenses in Rubin/LSST—matching the AAS Editor-in-Chief bar in [`technical_note_v3.md`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/technical_note_v3.md#L17-L29).
4. **Working Operational Stack:** Multiprocess SQLite WAL persistence ([`rubin_survey_v3.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rubin_survey_v3.py#L169-L175)), live RSP DP1/DP2 TAP access, ANTARES LSST stream ingestion, RSP JupyterLab DP2 image cutouts, and automated Monday Task Scheduler runs ([`weekly_sweep.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/weekly_sweep.py)).

---

## 2. Pipeline Architecture & Leak Summary

```mermaid
flowchart TD
    A["Seed Catalog (CASTLES / ANTARES / Quasars)"] --> B["Fetch Objects & LCs (rubin_survey_v3.py)"]
    B --> B1["1. RSP TAP (rubin_tap_adapter.py)"]
    B --> B2["2. ANTARES LSST Stream"]
    B --> B3["3. ALeRCE ZTF Fallback"]
    B1 & B2 & B3 --> C["Quality Check (lc_utils.quality_check)"]
    C -->|"Non-blocking + unshifted overlap"| D["6-Rung Scorer (score_pair)"]
    D --> D1["Rung 1: ZDCF + RSS Bootstrap (min_bin=5d override)"]
    D --> D2["Rungs 2, 4, 5: Raw Flux + np.interp across Seasonal Gaps"]
    D --> D3["Rung 3: Lomb-Scargle | Rung 6: Mass-Delay"]
    D1 & D2 & D3 --> E[("survey_results.db (candidates & anisotropy_detections)")]
    E --> F["Rung 7 Cross-Match (SIMBAD 404 -> UNKNOWN_SYSTEM + guessed B coords)"]
    E --> G["Vetting Filter (weekly_sweep.py: Overlap + DP2 Object/DiaObject)"]
    G --> H["RSP DP2 Cutout & Multi-Band Confirmation"]
```

---

## 3. Consolidated Findings (Carbon F1–F7 + Neon N1–N4)

### Core Discovery & Scoring Findings
* **F1 [CRITICAL] — `np.interp` across seasonal gaps + multi-band flux mixing in Rungs 2, 4, and 5 ([`rubin_survey_v3.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rubin_survey_v3.py#L346-L431)):** Rungs 2, 4, and 5 bypass `prep_lc()` and linearly interpolate raw multi-band `lc["flux"]` across 240-day seasonal gaps, turning empty seasonal baselines into collinear ramps with $r \approx 0.7\text{–}0.9$.
* **F2 [HIGH] — Rubin `zdcf_bin = 2.0d` silently overridden to `5.0d` ([`rubin_survey_v3.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rubin_survey_v3.py#L320-L325)):** `measure_lag(..., min_bin_days=5.0)` forces 5d bins and 20d smoothing even in `--settings rubin`, washing out 10–25 day galaxy-scale lens delays.
* **F3 [HIGH] — `rubin_tap_adapter.py` default schema (`dp02_dc2_catalogs`) & `N1` DP0.2 DC2 contamination ([`rubin_tap_adapter.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rubin_tap_adapter.py#L43)):** Calling `fetch_objects_tap()` without `schema="dp2"` silently queried simulated 5-year DP0.2 DC2 data for any ANTARES seed inside the DC2 footprint—evidenced by the 22 `ANT2026vrxko8dpaoyb` pairs (`2090224380960309923`, `1394.5d` lag) in `survey_results.db`.
* **N2 [HIGH] — Prompt vs. DP2 `diaObjectId` mismatch:** ANTARES live Prompt `dia_object_id`s (e.g., `170028485673746580`) do not equal `dp2.DiaObject.diaObjectId` (e.g., `737052603157839939`), and in `dp2.ForcedSourceOnDiaObject`, `psfFlux` is direct forced flux (`psfDiffFlux` is difference flux). Cross-matching ANTARES into DP2 requires a spatial cone search (`<= 1–2"`), not raw ID lookup.
* **F4 [HIGH] — Non-blocking `quality_check()` & unshifted overlap ([`rubin_survey_v3.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rubin_survey_v3.py#L585-L600)):** Unconstrained/short-baseline pairs still enter `candidates` and `anisotropy_detections`.
* **F5 [HIGH] — Rung 7 SIMBAD 404 → false `UNKNOWN_SYSTEM` & guessed Companion B coordinates ([`rung7_crossmatch.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rung7_crossmatch.py#L82-L116)):** `simbad.u-strasbg.fr` (and `simbad.cds.unistra.fr`) return HTTP 404, whereas **`https://simbad.harvard.edu/simbad/sim-tap/sync`** returns HTTP 200. Previously, 404 errors returned `[]`, which `classify_pair()` marked `UNKNOWN_SYSTEM`, while lines 274–275 guessed Component B at a fixed $45^\circ$ NE offset without `cos(dec)`.
* **F6 [MEDIUM] — ZDCF microlensing drift & underestimated bootstrap errors ([`validation_bench.csv`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/outputs/validation/validation_bench.csv)):** Slow microlensing trends cause blind ZDCF misses on `SDSS1001+5027`, `SDSS1206+4332`, and `SDSS1004+4112` B→A, and RSS bootstrap ignores DRW red-noise correlation (`pull_sigma` ~3.7–10.2).

### Downstream Physics & Orchestration Findings
* **N3a [HIGH] — `anisotropy_detections` pollution ([`rubin_survey_v3.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/rubin_survey_v3.py#L624-L639)):** Every `score >= 0.25, rungs >= 2` match—including simulated DC2 objects and seasonal aliases—was logged into `anisotropy_detections` with hardcoded `z_L=0.5, z_S=2.0` and `published_delay_d == measured_delay_d`.
* **N3b [HIGH] — Ellis & Baldwin (1984) dipole formula error ([`anisotropy_monitor.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/anisotropy_monitor.py#L171-L174)):** Computed `(2 + alpha - x) * beta` instead of `[2 + x * (1 + alpha)] * beta`, underestimating the kinematic dipole amplitude by $>2\times$ ($1.5\beta$ vs. $3.5\beta$ for $\alpha=0.5, x=1$).
* **N3c [MEDIUM] — Split-brain orchestration & `h0_pipeline.py` ordering ([`weekly_sweep.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/weekly_sweep.py), [`h0_pipeline.py`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/h0_pipeline.py#L155-L163)):** `weekly_sweep.py` ran `rubin_survey_v3.py` and then called `run_pipeline.py --mode rubin` without `--analysis-only` (running the survey twice); `h0_pipeline.load_pipeline_delays()` queried `candidates` without `ORDER BY score ASC`, letting lower-scoring rows overwrite higher-scoring rows for the same anchor.
* **F7 & N4 [LOW] — Repo hygiene & seeds:** Note that [`seeds/compact_lenses.csv`](file:///e:/Downloads/rubin_discovery_toolkit/rubin_discovery/seeds/compact_lenses.csv) *does* exist, while legacy `step1..5` scripts, `.bak_*` files, and extra virtualenvs clutter the root directory.

---

## 4. Inverted-Funnel Strategy & Roadmap

1. **Phase 1 — Hunt Directly in DP2 First (`dp2_compact_lens_finder.py`):** Query `dp2.DiaObject` (`nDiaSources >= 15`) across the 6 Rubin Deep Drilling Fields (`ECDFS`, `COSMOS`, `XMM-LSS`, `ELAIS-S1`, `EDFS-a`, `EDFS-b`), find `0.7"–5.0"` pairs via `cKDTree`, vet against `dp2.Object` (distinct `objectId`, $r \le 23.0$, $|\Delta r| \le 2.5$, $|\Delta(g-i)| \le 0.6$, point-like morphology), reject Gaia DR3 stars (`Plx`/`PM` S/N > 3), cross-check SIMBAD, and export a ranked shortlist for RSP `12"×12"` DP2 cutouts.
2. **Phase 2 — Pipeline Hardening:**
   * Default `rubin_tap_adapter.py` to `dp2`.
   * Un-clamp Rubin `2.0d` ZDCF bins, make Rungs 2/4/5 gap-safe and band-normalized, store `(ra_b, dec_b, data_source)`, and gate `anisotropy_detections` strictly to `not delay_uncertain and rungs >= 4`.
   * Point `rung7_crossmatch.py` to `https://simbad.harvard.edu/simbad/sim-tap/sync`, distinguish API failures from `UNKNOWN_SYSTEM`, and use real `(ra_b, dec_b)`.
   * Fix Ellis & Baldwin formula in `anisotropy_monitor.py`, sort `load_pipeline_delays()` in `h0_pipeline.py`, and pass `--analysis-only` from `weekly_sweep.py`.
3. **Phase 3 — Next Upgrades (Post-Verification):** Add low-order microlensing detrending before ZDCF (benchmarking on `validation_bench.py`), extract coordinates from Lasair watchlists 1053 & 1192 via API, and archive legacy scripts/virtualenvs.
