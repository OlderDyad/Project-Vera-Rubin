# Lensed-Quasar Candidate Library — Rubin LSST & Euclid

An open, machine-readable list of **new gravitationally lensed quasar candidates** (strong lens candidates) found by Project Vera Rubin in public **Rubin Observatory LSST Data Preview 2 (DP2)** and **Euclid Q1/DR1** data. Candidates are ranked by their **expected time delay**, because the long-term goal is time-delay measurements.

Every entry is a **candidate, not a confirmed lens**. Each one could still be a **binary (dual) quasar**. Confirmation needs spatially resolved spectroscopy of each image, or detection of the lens galaxy.

*Keywords: gravitational lensing, strong lensing, lensed quasar candidates, multiply imaged quasars, time-delay cosmography, Hubble constant, binary quasars, dual AGN, Rubin Observatory, LSST, DP2, Euclid DR1, Euclid Deep Field South (EDF-S), slitless spectroscopy, citizen science.*

## The list

`lens_candidates.csv` holds one row per candidate, sorted by expected delay (longest first).

| Name | Alias | Separation | z | Est. delay (days) | Track | Confidence |
|---|---|---|---|---|---|---|
| [J054714.90−582502.6](figures/J054714.90-582502.6.png) | EUC-W4 | 14.8″ | 1.08 | years if cluster-lensed | wide | low |
| [J044646.39−321957.4](figures/J044646.39-321957.4.png) | EUC-W5 | 18.4″ | 1.76 | years if cluster-lensed | wide | low |
| [J004513.63−641956.2](figures/J004513.63-641956.2.png) | EUC-W6 | 19.0″ | 1.61 | years if cluster-lensed | wide | low |
| [J130252.10+700641.0](figures/J130252.10+700641.0.png) | EUC-W7 | 27.3″ | 1.33 | years if cluster-lensed | wide | low |
| [J040825.83−495402.6](figures/J040825.83-495402.6.png) | EDFS-Z2 | 4.63″ | 1.89 | ~570 (100–2300) | wide | low (colours differ) |
| [J034338.29−492004.7](figures/J034338.29-492004.7.png) | EDFS-Z1 | 1.24″ | 1.88 | ~80 (15–320) | wide | medium |
| [J035716.35−494438.8](figures/J035716.35-494438.8.png) | EDFS-a_239 | 0.83″ | 1.47 | ~40 (10–160) | compact | medium |
| [J041432.89−465624.0](figures/J041432.89-465624.0.png) | EDFS-b_321 | 0.66″ | 1.73 | ~28 (6–110) | compact | high |
| [J055214.72−410139.9](figures/J055214.72-410139.9.png) | EUC-W1 | 2.43″ | 1.47 | ~5 (1–21), very uncertain | wide | medium |

The four pairs 15–27″ apart would need a galaxy group or cluster as the lens. They are most likely physical quasar pairs, and are listed because, if lensed, their delays would be years. Rubin DP2 forced photometry (2026-12-02): EDFS-Z1 varies strongly (its two images are blended in Rubin). EDFS-Z2's images are resolved but differ by about 1.1 mag in g−z colour with no lens galaxy visible, which points to a binary quasar. EUC-W1 has a red, near-infrared-only source about 1.5″ from both images, which is a possible lens galaxy.

**Columns in the CSV:**
- `name`: IAU-style J2000 position.
- `alias`: internal pipeline name.
- `ra_deg`, `dec_deg`: ICRS, degrees.
- `sep_arcsec`: image separation.
- `z_source`: Euclid DR1 slitless-spectroscopy redshift.
- `delta_mag_vis`: brightness difference in Euclid VIS.
- `est_delay_days`, `est_delay_range_days`: see below.
- `track`: which search found it.
- `confidence`, `evidence`, `against`, `status`, `date_added`, `figure`.

## Related lists in this folder

**`euclid_he2026_lensed_qso_candidates.csv`: 26 external candidates.** These are lensed-quasar candidates from the Euclid DR1 catalogue search by He, Tang & Shu 2026 (arXiv:2611.39459), in the same columns as `lens_candidates.csv`.
- We added an SIS delay estimate to each (see below). Ten have estimated delays of 100 days or more.
- None has a Gaia DR4 lens component within 3″.
- They are listed for cross-reference and Rubin follow-up. They are not our discoveries, so please cite the original paper.

**`gaia_dr4_gravlens_library_matches.csv`: our candidates in Gaia DR4.** These are matches between our candidates and the Gaia DR4 gravitational-lens tables (`gaiadr4.grav_lens_component`, released 2026-12-02).
- Gaia DR4 independently lists 7 of our candidates as quasars or lens components. Its quasar redshifts agree with ours:
  - EDFS-b_321 (z 1.74, two components) and EDFS-a_239 (z 1.47).
  - EUC-W5 (z 1.75 / 1.77, both images), EUC-W6 (z 1.61) and EUC-W7 (z 1.33).
  - EUC-W4 (z 1.13), 7″ from our position.

**`gaia_dr4_lightcurves.csv`, `gaia_dr4_variability.csv`: Gaia light curves.** These hold the per-image Gaia G-band light curves from July 2014 to January 2020, averaged per visit, with a variability summary. They come from `gaia_dr4_lightcurves.py`.
- Every quasar varies: reduced χ² is 5.7 and 10.7 for the two EUC-W5 images, 50 for EUC-W6 and 31 for EUC-W7.
- Gaia blends sub-arcsecond pairs (EDFS-a_239, EDFS-b_321) in a way that changes with scan direction, so their Gaia variability is unreliable.
- A delay search between the two well-sampled images of EUC-W5 finds a highest correlation of r = 0.57 at +950 d. Unrelated quasars with the same sampling give a peak that high 45% of the time, so **no delay is detected**.
  - In 2016 the two W5 images changed in opposite directions at the same time, which is not what lensed images do.
  - See [figures/gaia_dr4_EUC-W5_delay.png](figures/gaia_dr4_EUC-W5_delay.png).
- Gaia (2014–2020) plus Rubin LSST (2025 onward) will give about a 10-year baseline for these southern targets. That is long enough for multi-year delays.
- **Joint multi-instrument delay fit** (`joint_delay_fit.py`, results in `gaia_dr4_delay_fits.csv`). Gaia and Rubin light curves are fitted together:
  - one shared quasar light curve (damped random walk), with image B delayed;
  - a free offset for each image in each instrument;
  - slow independent microlensing drifts in each image.
  Gaia alone gives no detection: EUC-W5 +890 d has a 54% false-alarm probability and EUC-W7 +1000 d has 12%. Simulations of W5 with mock Rubin seasons recover a real 300–950-day delay in about 10–20% of cases from Gaia alone, and about 45% with Gaia plus 5 years of Rubin. Drop a Rubin export at `library/rubin_<alias>.csv` and rerun `gaia_dr4_lightcurves.py` to include it.

## Time-delay estimates

The delay is estimated with a singular isothermal sphere (SIS) lens model using the separation and VIS flux ratio, over lens redshifts from 0.3 to 0.8 × z_source (`delay_estimate.py`).
- These are order-of-magnitude values for ranking only.
- Real lenses can differ by a factor of 2 or more, and the flux ratio is affected by microlensing, dust and lens-galaxy light.
- The delay grows with separation squared, so separations of about 1″ or more are needed for delays of months.

## How candidates are found

1. **Wide track: same-redshift quasar pairs** (`euclid_samez_pairs.py`). Pairs of Euclid DR1 slitless-spectroscopy quasars 1–30″ apart with matching redshift, |Δz|/(1+z) < 0.005.
   - Cuts: VIS < 23.5, point-like, template-spike redshifts removed, Gaia proper motion and parallax < 5σ.
   - At these separations the two spectra do not overlap.
   - Euclid DR1 deep fields: 7 same-z pairs against 5.8 ± 2.5 expected by chance; after the Gaia check, 2 survive (EDFS-Z1, EDFS-Z2).
   - Euclid DR1 wide survey (552,097 quasar spectra): 82 same-z pairs against 69 ± 9 expected by chance, so most are coincidences. 7 survived the Gaia check, and 5 survived visual and WISE checks.
2. **Compact track: blended variable objects** (`dp2_compact_lens_finder.py` → `rsp_two_psf_fit.py` → `vet_lens_candidates.py`).
   - Rubin DP2 objects that are extended, quasar-coloured and variable are fitted with one or two point sources, or a point source plus host galaxy.
   - Survivors are vetted against Gaia, SIMBAD, the Euclid Q1 lens catalogue, and a Euclid four-band fit with DR1 spectroscopy.
   - The pipeline is validated blind on the known lens DES J0407−5006.

Full workflow, calibration and the contaminants found so far are in [`Docs/LENS_SEARCH_WORKFLOW.md`](../Docs/LENS_SEARCH_WORKFLOW.md).

## Known limitations

- Euclid DR1 "qso" classes and redshifts for bright point sources are heavily contaminated by stars at fixed template redshifts. We remove them, but some real quasars are lost with them.
- Below about 1″ the Euclid slitless spectra of the two images overlap, so matching redshifts are weaker evidence.
- No lens galaxy has yet been detected for any entry.

## Data sources

- Rubin Observatory DP2, through the Rubin Science Platform.
- Euclid Q1/DR1, through IRSA.
- Gaia DR3, through the VizieR Harvard mirror.
- SIMBAD.
- CatWISE2020 / AllWISE.
- Euclid Q1 strong-lens catalogue (Zenodo 15025832).
- Gaia DR4 (ESA Gaia archive; `gaiadr4.grav_lens_component`, `gaiadr4.grav_lens_observation`).
- He, Tang & Shu 2026, arXiv:2611.39459 (external Euclid DR1 candidates).

## Citing / contact

If you use this list, please cite the repository; see `CITATION.cff` at the repository root.

David McKnight (independent researcher), GitHub [@OlderDyad](https://github.com/OlderDyad). Corrections and follow-up results are welcome through GitHub issues.
