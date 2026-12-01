# Inference pipeline (paper Figs. 7 and 8)

Code that produces `fig07_validation_pkqk_full_vs_pkqkwst_box` (Fig. 7) and
`posterior_std` (Fig. 8): SBI (NPE via ilias) validation for

| row | summary statistic | training range | run directory |
|-----|-------------------|----------------|---------------|
| 1 | P_ℓ(k ≤ 0.6) + Q₀ | full prior | `bk_test/ilias_runs/qk_kmax0.6_noise0.0_ext_200c_40000` |
| 2 | P_ℓ(k ≤ 0.6) + Q₀ + WST (angle-averaged, grid 256) | Ωm ∈ [0.15, 0.45], σ8 ∈ [0.65, 0.95] | `all_test/ilias_runs/qk_kmax0.6_wstgrid256_avgangles_noise0.0_Om0.15-0.45_s80.65-0.95_hodfix` |

A full-prior Pk+Q₀+WST run (`..._fullrange_hodfix`) is also available as an
alternative row 2.

Training set: 4000 Quijote LH cosmologies × 10 HOD draws = 40000 mock (emulator)
galaxy catalogs. Test set: the cosmologies in `quijote_saved_idx.txt` (mock +
Quijote N-body "truth" catalogs). Galaxy noise = 0.0 everywhere.

## 1. `statistics/` — generate summary statistics

| step | script | launcher | output |
|------|--------|----------|--------|
| HOD × cosmology LH table | `gen_lh_hod_ext_40000.py` | — | `LH_points_HOD_cosmo_ext_40000.txt` |
| Pk + Bk/Qk, mock catalogs (LH 0–3999) | `gal_pk_bk_ext_40000_mock.py` | `run_pk_bk_mock_40000.slurm` | `wide_hod_ext_40000/{Pk,Bk}_all_noise/*_mock_LH_{i}.dill` |
| Pk + Bk/Qk, truth catalogs (test sims) | `gal_pk_bk_ext_40000_truth.py` | `run_pk_bk_truth_40000.slurm` | `wide_hod_ext_40000/{Pk,Bk}_all_noise/*_truth_LH_{i}.dill` |
| RSD galaxy positions, mock LH 0–3999 | `gal_pos_ext_40000_mock.py` | `run_gal_pos_mock_40000.slurm` (args `2000 4000`; rerun with `0 2000` for LH 0–1999) | `wide_hod_ext_40000/galaxy_rsd_pos_noise/*_mock_LH_{i}.dill` |
| RSD galaxy positions, truth (test sims) | `gal_pos_ext_40000_truth.py` | `run_gal_pos_truth_40000.slurm` | `wide_hod_ext_40000/galaxy_rsd_pos_noise/*_truth_LH_{i}.dill` |
| WST of the RSD galaxy positions, mock + truth | `gal_wst_ext_40000.py` | — (GPU; shard with `srun`) | `WST_all_noise/WST_angular_NGP_kc34pi_galnoise_{noise}_{mock,truth}_galaxy_LH_{i}.dill` |

### WST (`gal_wst_ext_40000.py`)

This script computes the angular wavelet scattering transform of each galaxy
catalog with `ScatteringOp` from
[galactic_wavelets](https://github.com/bregaldo/galactic_wavelets). Galaxies
are painted with NGP onto a 256³ overdensity mesh. The transform uses J = 6,
Q = 1, k_c = 3π/4, angular width π/4, line of sight along x, and moments
½, 1, 2. For each of the 10 HOD draws it stores `rsd_s{0,1,2}_{kind}_{ihod}_256`
together with `theta_hod_*`, `theta_cosmo_*` and `galsum_*`.

```bash
python statistics/gal_wst_ext_40000.py both            # truth first, then mock
srun -n 4 python statistics/gal_wst_ext_40000.py mock  # shard = SLURM_PROCID / SLURM_NTASKS
python statistics/gal_wst_ext_40000.py mock 0 4 0.0    # explicit shard, nshards, noise
```

- **Inputs:** it processes every `Galaxy_pos_galnoise_{noise}_{kind}_LH_{i}.dill`
  it finds in `IN_DIRS`. Those are `OUT_DIR/gal_position/` (preferred) and
  `wide_hod_ext_40000/galaxy_rsd_pos_noise/`. The first directory wins
  because the `/work` copies of sims duplicated there are truncated.
- **Outputs:** written to `OUT_DIR = /u/yzhang116/NN/analyze/WST_all_noise`
  (`/work/hdd` is near quota). Existing outputs are skipped, so you can rerun
  the script to resume.
- **Inputs are deleted (`DELETE_INPUTS = True`).** After each sim's output
  is written and passes validation (it reloads cleanly with the right `isim`,
  all keys are present, values are finite, and the s1/s2 lengths are the same
  for every HOD), *every* copy of that sim's galaxy-position file is removed.
  Files for sims that fail validation are kept. Set `DELETE_INPUTS = False`
  if you still need the positions.
- **Next step:** `split/prepare_wst_train_test_40000.py` reads isim < 2000
  (mock + truth) from this `OUT_DIR`, and isim ≥ 2000 (mock only) from
  `wide_hod_ext_40000/WST_all_noise/`.

## 2. `split/` — build train/test sets

Train = every LH sim not in `quijote_saved_idx.txt` (mock only);
test = sims in `quijote_saved_idx.txt` (mock + truth). Rows are ordered
`(isim ascending, ihod 0..9)` in every file. The Pk, Bk and WST `theta_all`
arrays must stay row-aligned, because the SBI drivers concatenate them
column-wise.

| script | output |
|--------|--------|
| `prepare_pk_40000.py [noise]` | `Pk_nbar_NGP_galnoise_{noise}_200c_{train,test}.dill` |
| `prepare_bk_40000.py [noise]` | `Bk_NGP_galnoise_{noise}_200c_{train,test}.dill` |
| `prepare_wst_train_test_40000.py [noise]` | `NN/inference/wide_hod_ext/WST_all_noise/WST_nbar_angular_NGP_kc34pi_40000_galnoise_{noise}_{train,test}.dill` (read by the `sbi/` drivers) |

## 3. `sbi/` — run the SBI pipeline

Each submit script chains 4 SLURM jobs: preprocess → Optuna HPO
(40 workers × 5 = 200 trials) → retrain top 10 nets (array) → validate
(softmax-weighted ensemble on `validation_mock` and `validation_quijote`).

```bash
# row 1: Pk+Q0, full prior
bash sbi/submit_pkqk_ilias.sh 0.6 0.0 qk
# row 2: Pk+Q0+WST, restricted box (as in the paper)
MODEL_SUFFIX=_hodfix bash sbi/submit_pkqkwst_ilias_range.sh 0.6 0.0 0.15 0.45 0.65 0.95
# Pk+Q0+WST over the full prior (no box cut)
MODEL_SUFFIX=_hodfix bash sbi/submit_pkqkwst_ilias_range.sh 0.6 0.0 full
```

`MODEL_SUFFIX` is appended to the run directory; use a new one for every
rerun, since preprocessing is skipped if the directory already has
`x_train.npy`. SLURM logs go to `sbi/logs_ilias/` (git-ignored).

Requires the `nn` conda env and ilias at `/u/yzhang116/ilias`.

## 4. `plot/` — the figures

```bash
# Fig. 7 (row 2 = box run; default)
python plot/plot_validation_pkqk_full_vs_pkqkwst_box.py --row2 box
# alternative row 2: Pk+Q0+WST trained on the full prior
python plot/plot_validation_pkqk_full_vs_pkqkwst_box.py --row2 fullrange

# Fig. 8: posterior std vs true Om / sigma8 on the box test set
python plot/errorbar_pkqk_wst_restricted_range.py
```

Fig. 7 row 1 is validated on all 1000 test catalogues (100 simulations × 10
HOD draws): the row-1 ensemble evaluated with no parameter cut, saved in
`validation_{quijote,mock}_box_Om0-1_s80-1/` of its run directory. Row 2 uses
its own `validation_{quijote,mock}/` (560 catalogues, 56 simulations). The
coverage and TARP bands are bootstrap intervals over test *simulations*: each
resample draws simulations with replacement and keeps all ten of their
catalogues together (`--boot_unit simulation`, the default;
`--boot_unit catalogue` resamples individual catalogues instead).

Fig. 8 also needs the full-range P_ℓ (k_max = 0.3–0.6) and P_ℓ+Q₀ ensembles
evaluated on the box test set (`validation_quijote_box_Om0.15-0.45_s80.65-0.95/`
in those run directories). The code for these ensemble re-evaluations
(`eval_fullrange_ensemble_on_boxes.py`) is not in this repo.

## Data files

- `quijote_saved_idx.txt` — LH sim ids of the test set.
- `quijote_LH_params_4000.txt` — Quijote LH cosmologies (Om Ob h ns s8) for
  LH 0–3999, the cosmology columns of `LH_points_HOD_cosmo_ext_40000.txt`.
