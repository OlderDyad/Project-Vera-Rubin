# Project Vera Rubin — lensed-quasar discovery with Rubin LSST & Euclid

Citizen-science search for **new gravitationally lensed quasars** and their **time delays** in public Rubin Observatory (LSST DP2) and Euclid (Q1/DR1) data.

**➡ Candidate library:** [`library/`](library/README.md) — machine-readable list of new lensed-quasar candidates ranked by estimated time delay (CSV + Euclid images). All entries are unconfirmed candidates (lens or binary quasar).

**➡ Workflow & methods:** [`Docs/LENS_SEARCH_WORKFLOW.md`](Docs/LENS_SEARCH_WORKFLOW.md)

---

# Project Vera Rubin — Reference Library

Annotated bibliography of papers informing the pipeline design, science modules,
and future methodology. Organized by category.

---

## Core Pipeline Methodology

### Alexander 1997
**Alexander, T. 1997, in Astronomical Time Series, eds. D. Maoz, A. Sternberg & E. M. Leibowitz, 163**
- Introduces the Z-transformed Discrete Correlation Function (ZDCF)
- Foundational algorithm for all time-delay measurements in this pipeline
- Key detail: bias-corrected DCF using Fisher z-transform; equal-population binning
- See: `lc_utils.py` — `zdcf()` function

### Fohlmeister et al. 2013
**Fohlmeister, J. et al. 2013, ApJ, 764, 186**
- Published time delays for SDSS J1004+4112 (821d) and SDSS J1029+2623 (744d)
- Primary validation targets for the ZTF pipeline
- These delays are the ground-truth benchmarks in `rubin_survey_v3.py`

---

## Cosmological Framework

### Bansal & Huterer 2025
**Bansal, S. & Huterer, D. 2025, "On the Difficulties with Late-Time Solutions for the Hubble Tension", U. Michigan**
- Defines five cosmological scenarios tested in `mstep_comparison.py`
  - Scenario 1: ΛCDM (H0=67.4 everywhere)
  - Scenario 2: SH0ES (H0=73.0 everywhere)
  - Scenario 3: Mstep z_t=0.01 (trivial — indistinguishable from ΛCDM via lensing)
  - Scenario 4: Mstep z_t=0.15 (testable — H0~70.5 for z_L<0.15 vs H0~67 for z_L>0.15)
  - Scenario 5: DESI w0waCDM bias (H0 shift grows with z_L)
- Key insight: our cluster lenses at z_L~0.6 are most sensitive to Scenarios 4 and 5
- The "sweet spot" lens redshift range for Mstep discrimination is z_L = 0.05–0.25

### DESI Collaboration 2025
**DESI Collaboration, 2025, DR2 BAO**
- Evidence for dynamical dark energy: w0 ≈ -0.76, wa ≈ -0.79 for w0waCDM best-fit
- H0 effective value shifts by ~10 km/s/Mpc at z_L~0.6-0.7 under this model
- Implemented in `h0_pipeline.py` Module 3: DESI H0(z) comparison
- Our z_L~0.6 cluster lenses sit in peak sensitivity zone for this test

### Wagner 2018
**Wagner, J. 2018, A&A, 620, A86**
- Mass-sheet degeneracy (MSD) in strong gravitational lensing
- Explains the ~15-20% systematic floor for cluster lens H0 measurements
- Directly informs uncertainty budget in `h0_pipeline.py` Module 1
- Key: MSD cannot be broken without stellar kinematics or external convergence

### Wagner 2019
**Wagner, J. 2019, MNRAS, 487, 4492**
- Data-based distances for cosmology-free H0 measurements
- Framework for H0 inference without assuming a lens mass model
- Informs long-term systematic reduction strategy for compact Rubin lenses

---

## Statistical Foundations

### Ellis & Baldwin 1984
**Ellis, G.F.R. & Baldwin, J.E. 1984, MNRAS, 206, 377**
- Kinematic dipole prediction for number count asymmetry
- Foundational reference for `anisotropy_monitor.py` Module B (Cosmic Dipole)
- Predicted N+/N- ratio from our 370 km/s velocity: 1.00370
- Key limitation: stellar contamination in radio/optical dipole surveys
  (our variability filter is a direct response to this flaw)

### Oguri & Marshall 2010
**Oguri, M. & Marshall, P.J. 2010, MNRAS, 405, 2579**
- Strong lens rate predictions as a function of survey parameters
- Baseline for `anisotropy_monitor.py` Module C (S8 tension probe)
- ΛCDM quad predictions: 72 expected in full Rubin survey (18000 deg²)
- S8 discrimination: ~1.3σ with full Rubin — marginal, but independent systematic

### Secrest et al. 2022
**Secrest, N.J. et al. 2022, ApJ Letters**
- Observed dipole amplitude in quasar catalogs: ~0.010–0.016 (2-3× kinematic prediction)
- The "dipole anomaly" — the signal Module B is designed to test with lensed AGN
- Our advantage: variability confirmation removes stellar contamination

---

## Future Methodology

### Mingarelli et al. 2026
**Mingarelli, C.M.F., Larsen, B., Eisenberg, E., Zheng, Q. & Hutchison, F. 2026**
**"Fingerprints of Individual Supermassive Black Hole Binaries in Pulsar Timing Arrays"**
**arXiv:2603.05722**
- Derives a geometric "fingerprint" Υab — spatial cross-correlation pattern unique to
  a single SMBHB — that distinguishes it from the stochastic GW background
- **Conceptual analogy to this pipeline**: their spatial fingerprint (PTA cross-correlations)
  maps directly to our temporal fingerprint (ZDCF time-echo). Both detect a specific
  source against a statistical background using correlation structure, not imaging.
- **Key result**: Bayes factor ~1611 distinguishing single CW source from isotropic
  background; ~160 distinguishing from autocorrelation-only noise
- **Implementation candidate**: Formal Bayesian model comparison in Rung 7
  - H_lens: correlated variability with lag consistent with lensing geometry
  - H_binary: uncorrelated AGN pair (their "diagonal-only" null hypothesis)
  - A B_lens/B_binary Bayes factor would replace/augment the current penalty scoring
- **Narrative value**: "temporal fingerprint" vs. their "spatial fingerprint" framing
  useful for methodology paper describing the discovery pipeline
- **Status**: Flagged for implementation when first UNKNOWN_SYSTEM candidate appears

---

## Survey & Broker Infrastructure

### Ivezić et al. 2019
**Ivezić, Ž. et al. 2019, ApJ, 873, 111**
- LSST Science Requirements Document baseline
- Key parameters used in pipeline settings: 0.2" median PSF, 20 det minimum,
  2.0d ZDCF bins (Rubin mode), 18000 deg² survey footprint

### Patterson et al. 2019
**Patterson, M.T. et al. 2019, PASP, 131, 018001**
- ZTF alert distribution system
- Baseline for `rubin_survey_v3.py` ZTF mode settings:
  min_sep=0.5", zdcf_bin=5.0d, lag_range=±900d, min_det=30

### Matheson et al. 2021
**Matheson, T. et al. 2021, AJ, 161, 107**
- ANTARES alert broker description
- Locus abstraction, filter architecture, Kafka stream output
- Directly implemented in `antares_lens_consumer.py`
- ANTARES filter MR !1 pending review (runner infrastructure issue, not code problem)

---

## Pipeline Publications

### McKnight 2026
**McKnight, D. 2026, Research Notes of the AAS, AAS75139**
**"Time-Domain Recovery of Gravitational Lens Delays in Archival ZTF Photometry"**
- Primary publication for this pipeline
- Reports ZDCF recovery of known delays for SDSS J1004+4112 and SDSS J1029+2623
- H0 = 62.4 ± 9.1 km/s/Mpc (2 cluster lenses, scaling method)
- Establishes pipeline as validated tool for Rubin LSST alert stream application

---

## Facility Ecosystem

This pipeline sits in the middle of a multi-facility chain. The natural workflow is:

```
Euclid (morphology)  →  finds lens candidates at scale
         ↓
Rubin / Roman (time domain)  →  ZDCF measures time delays  ← THIS PIPELINE
         ↓
JWST / ELT (spectroscopy)  →  breaks MSD, delivers H0 to <1%
```

### Euclid — ESA (already operating) ★ HIGHEST PRIORITY
**ESA Euclid Mission, launched July 2023**
- Wide-field space telescope covering 15,000 deg² in optical + NIR
- **Strong lensing yield**: 500 lens candidates in Q1 (0.45% of survey area);
  ~7,000 high-confidence candidates expected in DR1 (October 2026);
  ~100,000 over full mission — 100× more than currently known
- **Resolution**: resolves Einstein radii < 1" in large numbers for the first time
  — directly complementary to variability-based discovery
- **Pipeline relevance**:
  - Euclid Q1/DR1 catalog = the next generation seed list for `rubin_survey_v3.py`
  - Any AGN-type lens in Euclid catalog becomes a ZDCF target for Rubin/ZTF
  - Cross-matching Euclid lens candidates against ZTF/Rubin light curves is
    the most scalable path to new time-delay measurements
- **Action**: When DR1 releases (October 2026), cross-match Euclid lens catalog
  against ZTF archival photometry — many will already have 5+ years of light curves
- **Key paper**: Euclid Collaboration (Walmsley et al.) 2025, arXiv:2503.15324
  "Euclid Quick Data Release Q1: The Strong Lensing Discovery Engine"

### Nancy Grace Roman Space Telescope — NASA (launch September 2026)
**NASA Roman Space Telescope, target launch early September 2026**
- 2.4m space telescope at Sun-Earth L2; 300 Mpix WFI in optical + NIR (0.48–2.3μm)
- Field of view 0.281 deg² — 100× larger than Hubble at comparable resolution
- **High-Latitude Time-Domain Survey (HLTDS)**:
  - 14 deg² total (Wide + Deep tiers), 5-day cadence over 2 years
  - Split between north and south fields within 36° of ecliptic poles
  - North field centered near NEP (RA=18h, Dec=+66.5°)
- **Seed overlap**:
  - **B1608+656** (RA=16h09m, Dec=+65°34') — ~14° from NEP, potentially in HLTDS
    footprint. Galaxy quad, 77-day delay, 5-day cadence ideal for ZDCF.
  - HE0435-1223, WFI2033-4723 — southern field candidates pending exact footprint
- **Pipeline integration plan** (2027+):
  - Add `--settings roman` mode to `rubin_survey_v3.py`
  - Parameters: 0.11"/pixel, NIR filters (F106/F129/F158/F184), min_sep=0.05",
    zdcf_bin=2.0d (5-day cadence gives ~146 epochs over 2-year baseline)
  - B1608+656 is the priority Roman seed to monitor
- **Data availability**: commissioning ~6 months post-launch; first science ~Spring 2027
- **Key reference**: Roman HLTDS documentation at roman-docs.stsci.edu

### JWST — NASA/ESA (already operating) ★ ACTIONABLE NOW
**James Webb Space Telescope, launched December 2021**
- 6.5m space telescope, NIRSpec IFU spectroscopy and NIRCam imaging
- **Direct relevance to pipeline**:
  - WFI2033-4723 (compact seed!) already has first JWST-based lens model for
    time-delay cosmography (TDCOSMO; arXiv:2503.00099)
  - TDCOSMO using JWST-NIRSpec IFU for spatially resolved kinematics of lens
    galaxies — this directly breaks the mass-sheet degeneracy (MSD) that limits
    our H0 to ±15-20% systematic
  - RXJ1131-1231 (compact seed) already has JWST-NIRSpec IFU kinematics
- **What JWST provides**: stellar velocity dispersion maps → external convergence
  constraint → MSD broken → H0 systematic reduced from ~15% to ~3%
- **Pipeline implication**: Any UNKNOWN_SYSTEM discovery we make becomes a JWST
  spectroscopy target for systematic reduction. This is the path from discovery
  to publication-quality H0 measurement.
- **Key paper**: TDCOSMO Collaboration 2025, A&A — JWST-NIRSpec kinematics for
  7 time-delay lenses; H0 with improved systematics

### ESO Extremely Large Telescope — ELT (first light ~2029)
**ESO ELT, 39m primary mirror, Cerro Armazones, Chile**
- Largest optical/NIR telescope ever built; adaptive optics to diffraction limit
- **Key instruments for lens work**:
  - HARMONI: IFU spectrograph, AO-corrected — spatially resolved kinematics of
    faint lens galaxies at z~0.3-0.7; will supersede JWST for ground-based MSD breaking
  - MICADO: high-resolution imaging camera — sub-10mas astrometry for lens geometry
  - MOSAIC (2030s): multi-object spectrograph — bulk lens galaxy redshift surveys
- **Pipeline relevance**: ELT is the long-term verification engine. Once Rubin/Roman
  delivers unknown lens candidates at scale, ELT provides the spectroscopic
  confirmation and kinematic modeling needed for H0 at <1% per lens
- **Synergy explicitly designed**: MOSAIC documentation states synergies with
  Euclid, Rubin, Roman, and SKAO — the pipeline ecosystem is converging
- **Timeline**: First light ~2029, MOSAIC ~2030s

### VLT / Keck — existing 8-10m facilities (available now)
**ESO Very Large Telescope (VLT) and Keck Observatory**
- Already used by TDCOSMO for lens spectroscopy:
  - VLT/MUSE: integral field spectroscopy for lens galaxy kinematics
  - Keck/KCWI: used for RXJ1131-1231 kinematics (TDCOSMO 2025)
- **Pipeline relevance**: For any UNKNOWN_SYSTEM discovery, VLT/Keck spectroscopy
  is the first-step verification (confirm AGN redshifts, lens galaxy redshift,
  velocity dispersion) before JWST/ELT follow-up
- **Accessibility**: ESO and Keck both have open call proposals; a lens discovery
  from this pipeline would be competitive for DDT (Director's Discretionary Time)

---

## Papers to Watch

| Paper / Topic | Why Relevant | Status |
|---|---|---|
| Euclid DR1 (October 2026) | ~7000 lens candidates — next seed list for pipeline | **TRIGGER: Oct 2026** |
| TDCOSMO 2025 | Updated H0 from 7 lenses with JWST kinematics — direct comparison | Read now |
| Roman HLTDS finalized footprint | Confirm B1608+656 overlap | Monitor |
| Migkas et al. 2021 | X-ray cluster H0 anisotropy — Module A comparison dataset | Read |
| ANTARES LSST commissioning notes | Filter infrastructure for LSST stream | Monitor |
| Rubin LSST DESC strong lensing | Morphology catalog — complementary to variability | Monitor |

---

*Last updated: 2026-05-12*
*Maintained by: David E. McKnight, Battle Creek MI*
*Repository: https://github.com/OlderDyad/Project-Vera-Rubin*
