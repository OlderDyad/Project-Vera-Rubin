# Lens Search Workflow & Knowledge Base

*Project Vera Rubin — current as of 2026-12-02. This replaces the older command notes in `Workflow.mb`.*

## 1. What the pipeline does now

Two complementary searches for **lensed quasars** in Rubin data:

| Track | Finds | Tool | Status |
|---|---|---|---|
| **Delay track** | Wide pairs (≳1″) with measurable time delays | `rubin_survey_v3.py` → `weekly_sweep.py` | Running weekly; validated on ZTF (`validation_bench.py`: 3/7 known delays recovered blind) |
| **Compact track** | Close pairs (0.6–3.5″) that DP2 merges into one catalogue object | `dp2_compact_lens_finder.py --mode blended` → `rsp_two_psf_fit.py` → `vet_lens_candidates.py` | First full run 2026-12-01/02: 645 targets → **2 strong candidates** |
| **Wide same-z track** (long delays) | Quasar pairs 1–30″ apart with the same Euclid DR1 redshift | `euclid_samez_pairs.py --survey deep` / `--survey wide` | 2026-12-02: deep → **2** (EDFS-Z1, EDFS-Z2); wide (552k quasars, ~12 min) → 82 same-z vs 69 ± 9 chance → **5 kept** (EUC-W1 2.4″ best; W4–W7 15–27″ low) |

**Candidate library:** `library/lens_candidates.csv` + `library/README.md`. This is the public, searchable list, ranked by estimated delay (`delay_estimate.py`, SIS model). Add every vetted survivor here. Directed notifications to researchers are on hold for now (2026-12-02); discoverability comes from GitHub/Zenodo.

**Mission focus:** long time delays. Delay grows with separation², so ≳1″ pairs (wide track) are the priority. The compact track's sub-arcsecond systems have delays of weeks.

Galaxy-scale lensed quasars are mostly **0.5–2″** apart, too close for Rubin to separate cleanly. That is why the compact track exists and why it produced the first real candidates.

## 2. Compact-track workflow (in order)

| Step | Where | Command | Time | Output |
|---|---|---|---|---|
| 1. Pre-select | PC | `python dp2_compact_lens_finder.py --mode blended` | ~1 min | `rsp_targets/blended_candidates_r175.csv` (DES J0407 control first) |
| 2. Push target list | PC | `git add rsp_targets/... ; git commit ; git push` | | |
| 3. Pixel fit | RSP terminal | `cd ~/Project-Vera-Rubin && git pull`<br>`nohup python rsp_two_psf_fit.py --csv rsp_targets/blended_candidates_r175.csv --out ~/two_psf_results > ~/two_psf_results.log 2>&1 &` | ~45 s/target (645 ≈ 8–9 h) | `~/two_psf_results/results.csv` + PNG per LENS-LIKE |
| 4. Check progress | RSP terminal | `tail ~/two_psf_results.log` | | first line should be the J0407 control = LENS-LIKE |
| 5. Download | RSP | `cp ~/two_psf_results/results.csv ~/notebooks/` → right-click → Download → save to `outputs\results.csv` | | |
| 6. Vet | PC | `python vet_lens_candidates.py` | ~8 min | `outputs/vetted_lens_candidates.csv`, `outputs/euclid_vetted_candidates.png` |

**Resume:** if the RSP run stops, rerun the same `nohup` line; finished targets are skipped. Targets marked `error` are retried.

**Rubin light curves for any position (RSP notebook):** find `dp2.Object` within 0.6″, then `dp2.ForcedSource JOIN dp2.Visit ON visit` → `psfFlux`, `expMidptMJD`. Reduced χ² against a constant tells real variability from noise; A−B in the same visits cancels calibration errors and gives the colour check. `dp2.DiaSource` alone records only >5σ changes and missed both Z pairs.

**Single-candidate checks:**
- `python euclid_check.py --ra <ra> --dec <dec> --name <name>`: Euclid cutouts.
- In the RSP notebook, set `fit_targets = [...]`, then run `%run -i ~/Project-Vera-Rubin/rsp_two_psf_fit.py`.

## 3. Vetting chain (`vet_lens_candidates.py`)

1. **Colour grade (Rubin).** The brightness difference between components must agree across g, r, i.
   - Unreliable below ~1″: the best candidate was grade C. All grades are vetted.
2. **Gaia DR3.** Parallax or proper motion > 5σ at either component → **reject** (star).
3. **SIMBAD.**
   - Known lens → flagged.
   - Star at a component → reject.
   - Catalogued galaxy *at the companion's position* → reject (neighbour).
   - Galaxy *between* the images is kept and noted as a "possible lens galaxy".
4. **Euclid Q1 lens catalogue** (Zenodo 15025832). Flags anything within 10″.
5. **Euclid images** (Q1/DR1 via IRSA). Cutout figure for all survivors in coverage.
6. **Euclid measurements.**
   - Two-point-source fit in VIS/Y/J/H: separation, angle, brightness ratio, VIS sharpness.
   - DR1 catalogue: point-like probability, slitless-spectroscopy class, redshift, emission lines.
   - Gives a verdict: **STRONG / GOOD / WEAK / REJECT**.
     - REJECT: components resolved in VIS (galaxies), or reliable redshifts differ by > 0.05.
     - STRONG: ≥ 3 pieces of evidence and nothing against. GOOD: ≥ 2 and nothing against. Otherwise WEAK.
     - Below 1″ the two slitless spectra overlap, so "same redshift" counts only if Euclid classes at least one component as QSO. Otherwise it is printed as a `~` note, not evidence.
     - Redshifts that differ but are flagged low-reliability count *against* (not a reject).

## 4. Calibration facts (measured, keep)

**DES J0407−5006, our positive control** (published: 1.68″, Δm 1.25, z_s = 1.515, Anguita+2018):
- Rubin two-PSF fit: double at **1.71″**, Δm 1.1–1.2, in all 3 bands.
- Euclid fit: 1.63–1.72″, angle 54–60°, VIS FWHM 0.18″ (point-like).
  - Brightness difference varies by **0.9 mag** across bands, because the lens galaxy adds NIR light. Perfectly matched colours are *not* required.
- Euclid DR1 spectroscopy: **z = 1.519 / 1.520**, with Hα + Hβ in both images.
  - Class reported as "galaxy": the class label is unreliable, the redshift is not.

**Known limitations:**
- DP2 catalogues merge images ≲2″ apart into one extended object. The fainter image rarely gets its own variable detections (J0407 B: 2).
- The ZTF bench bootstrap underestimates lag errors about 5× (RMS pull 5.5).
- Rubin cannot measure a delay for pairs below ~1″: the variability is the blended light of both images.
- Euclid slitless spectra of components < ~1″ apart overlap, so they are not fully independent.

## 5. Contaminants (what fooled us, and the rule that now stops it)

| Contaminant | How it fakes a lens | Count (2026-12-02) | Rule |
|---|---|---|---|
| Moving stars | Proper motion leaves dipole residuals → fake "variability"; star pairs look like matched doubles | 10/36 LENS-LIKE (every bright sub-arcsec double) | Gaia >5σ PM/parallax (bulk per field, mandatory) |
| Quasar + neighbour galaxy | Compact galaxy at 2–3″ fits as second point source | 4 | SIMBAD galaxy at companion position |
| AGN in host galaxy | Host light fits as second component | most of the 645 | PS+HOST model; Euclid VIS shows host |
| Compact galaxy pairs | Two resolved galaxies | EDFS-a_501, EDFS-b_572, EDFS-b_474 | Euclid VIS FWHM > 0.25″ |
| Galaxy nucleus + clump < 1″ | Two compact cores; overlapping slitless spectra give "the same z" | EDFS-a_484 (0.81″, z 0.851/0.852, both class galaxy) | Same-z below 1″ counts only with a QSO class; check VIS cutout |
| Saturated bright stars | Wrongly flagged extended | 212 of 871 at r 16–17 | Blended mode starts at r ≥ 17.5 |
| Split nuclei / subtraction artefacts | One source → two DiaObjects < 1″ apart | many | 0.7″ minimum separation; ≥ 10 DIA detections |
| Stars in Euclid DR1 "qso" class | Bright point sources fitted at fixed template redshifts (z = 1.02, 2.55, 3.51, 0.03 …) give many false "same-z pairs" | 8 of 10 deep-field same-z pairs | Drop template-spike redshifts; Gaia > 5σ motion on both members |
| Simulated DC2 rows | Old DP0.2 default schema | 26 rows (purged) | dp2 default schema |

## 6. Candidates (as of 2026-12-02)

| Name | RA, Dec | Sep | Evidence | Status |
|---|---|---|---|---|
| **EDFS-b_321** | 63.63705, −46.93999 | 0.66″ | Two point sources in 4 Euclid bands; constant geometry; Δm 1.2–1.4 (spread 0.2); both QSO (Euclid spectra); **z = 1.727 / 1.730**, [OIII] in both; WISE W1−W2 = 1.13 (quasar); Rubin variable (37 DIA); no Gaia PM; not in SIMBAD/Euclid lens cat | **Strong candidate** — needs resolved spectroscopy / lens galaxy |
| **EDFS-a_239** | 59.31813, −49.74411 | 0.83″ | Two point sources in 4 bands; constant geometry; shared line at 16,188 Å (z ≈ 1.467 both; pipeline mislabels one as [OII] z = 3.34); fainter image redder (Δm 1.56 VIS vs 0.3–0.6 NIR); WISE W1−W2 = 1.3–1.45 (quasar) | **Candidate** — lens or binary quasar |
| **EDFS-Z2** (J040825.83−495402.6) | 62.10764, −49.90073 | 4.63″ | Euclid same-z pair: both QSO, z = 1.888 / 1.891, Hβ + [OIII] in both; CatWISE W1−W2 1.30; no Gaia motion; est. delay ~570 d (100–2300) | **Downgraded (low):** Rubin DP2 resolves both (~40 visits); A is ~1.1 mag redder in g−z than B with no lens galaxy seen, so likely a binary quasar; no variability yet (χ²ᵣ ≈ 1.2) |
| **EDFS-Z1** (J034338.29−492004.7) | 55.90953, −49.33465 | 1.24″ | Euclid same-z pair: both QSO, z = 1.884 / 1.881, Hβ + [OIII] in both; W1−W2 1.16; est. delay ~80 d | Candidate; brighter image swaps between VIS and H; Rubin DP2 (blended): strongly variable, χ²ᵣ 15–28, fading coherently in g/r/i |
| **EUC-W1** (J055214.72−410139.9) | 88.06134, −41.02776 | 2.43″ | Euclid same-z (1.466/1.468), equal-brightness compact images; red NIR-only source ~1.5″ away (possible lens galaxy) | Candidate, medium; quasar check (WISE too faint) pending |
| EUC-W4…W7 | see `library/lens_candidates.csv` | 15–27″ | Same-z WISE-quasar pairs; would need cluster lenses | Low; most likely physical pairs |
| EDFS-a_501 | 58.82659, −49.79607 | 2.6″ | Resolved galaxies; arc-like features nearby | Not a quasar lens; possible group-scale lens (low priority) |

## 7. When we have done all we can without a telescope

The archival checks, in order, and what's left:

1. ✅ Rubin variability (DP2 DIA)
2. ✅ Gaia proper motion / parallax
3. ✅ SIMBAD / Euclid Q1 lens catalogue (novelty)
4. ✅ Euclid imaging: two point sources, consistent geometry and colours
5. ✅ Euclid slitless redshifts: same z in both components
6. ⬜ **Lens-galaxy search:** subtract two PSFs in the Euclid VIS/H stacks and look for residual light between the images.
7. ⬜ **Inspect the Euclid 1-D spectra** directly: overlap/contamination, broad-line shapes, spectral similarity.
8. ◐ **Supporting AGN evidence:** WISE W1−W2 done (b_321 1.13, a_239 1.3–1.45, J0407 control 1.19; > 0.8 = quasar). eROSITA DR1 X-ray still to check.
9. ⬜ **Simple lens model** (SIS): predicted lens position, Einstein radius (~0.3″), expected delay (days).

**After 6–9 we stop:** further progress needs new data.
- If a lens galaxy shows in step 6 → "high-confidence candidate".
- Otherwise → "candidate: lens or binary quasar".

**Routes forward:**
- Candidate note (Claude Doc, shareable): https://claude.ai/artifact/RcSiLDmfe2dHxJQZQVnUDR
- Public library in `library/` (GitHub; Zenodo DOI on release) — current route.
- *(On hold)* Send to the Rubin/Euclid strong-lensing community and to spectroscopic lens-follow-up programmes (e.g. 4MOST strong-lensing survey).
- Write an RNAAS candidate note.
- Wait for Euclid DR2 and further Rubin data.

**Confirmation means** resolved spectra of each image (same quasar, same z, similar continuum) or detection of the lens galaxy.

## 8. External services (no accounts needed except RSP)

- **Gaia:** `vizier.cfa.harvard.edu` ASU (bulk field queries in seconds). The CDS host times out from the RSP.
- **SIMBAD:** `simbad.harvard.edu/simbad/sim-tap`. The CDS host returned 404.
- **Euclid DR1 images:** SIA collections `euclid_dr1_deep_DpdMerBksMosaic` / `euclid_dr1_wide_DpdMerBksMosaic`. IRSA gives HTTP 400 for DR1 cutouts, so `euclid_check.py` reads byte ranges from the public S3 bucket `nasa-irsa-euclid-dr1` instead.
- **Euclid DR1 object IDs encode position:** |id| = RA×10⁷ followed by |Dec|×10⁷ (9 digits); the sign is the sign of Dec. Joining the full wide MER table times out, so `euclid_samez_pairs.py` decodes positions and looks up only the pair members, in batches of 1,000 (POST; batches of 5,000 silently fail).
- **Euclid:** IRSA SIA `euclid_DpdMerBksMosaic`; cutouts via `irsa.ipac.caltech.edu/ibe/...?center=..&size=..`; DR1 tables via IRSA TAP (`euclid_dr1_*`).
  - Use `itertuples`, **not** `iterrows`: 19-digit object IDs lose precision as floats.
- **Gaia DR4 (released 2026-12-02):** ESA archive TAP `gea.esac.esa.int/tap-server/tap` (no account; HTTP 429 on release day). Lens tables `gaiadr4.grav_lens_component` / `grav_lens_observation` give per-image G light curves 2014-07 to 2020-01 (epoch = days since J2010.0; MJD = epoch + 55197). `python gaia_dr4_lightcurves.py` refreshes `library/gaia_dr4_*` and runs `joint_delay_fit.py` (Gaia + Rubin joint GP delay fit with per-instrument offsets and microlensing; `--validate` for recovery tests; add Rubin data as `library/rubin_<alias>.csv` with columns image,band,expMidptMJD,psfFlux,psfFluxErr). Result: all library quasars vary; EUC-W5 delay search not significant (45% chance).
- **Euclid Q1 lens catalogue:** Zenodo record 15025832.
