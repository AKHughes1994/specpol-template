# Specpol template — QU-fitting + RM synthesis

Source-agnostic template of the broadband QU-fitting and RM synthesis pipeline. Copy this whole directory for each new source, set the source in `source_config.py`, drop in the polkat JSON files, and run.

The pipeline decomposes broadband complex polarisation spectra $P(\lambda^2) = Q + iU$ into a sum of phenomenological Faraday components (thin screens, thick screens, power-law screens) using Bayesian nested sampling via [dynesty](https://dynesty.readthedocs.io), then selects the simplest model consistent with the data via the Bayesian evidence. See `EXAMPLE.md` for a worked example of the fitting API. `JEFFREYS_PRIOR.md` explains the Jeffreys prior on the thick-component width σ_φ and how it is computed.

---

## Starting a new source

```bash
cp -r Specpol /path/to/<SOURCE>/Specpol
cd /path/to/<SOURCE>/Specpol
```

1. **Configure** — edit `source_config.py`. At minimum set `SOURCE_NAME` (e.g. `'GX_339-4'`). Check `OBSERVATORY`, `CENTRAL_FREQ_GHZ` and `LAMBDA_SQ_REF` if you're not using MeerKAT L-band.
2. **Input spectra** — copy the polkat `*_polarization.json` files into `files/target/polkat_json/`, then
   ```bash
   python3 files/target/convert_json_to_text.py
   ```
   which writes `files/target/QU_text/<SOURCE_NAME>_QU_<YYYYMMDD>[_HHMMSS].txt` (one per epoch; a `_HHMMSS` suffix is added when two epochs share a date, and an `_ejecta` file when polkat found a second component).
3. **Ionosphere** — `python3 tools/run_spinifex.py` writes `files/spinifex_iono/spinifex_rm_all.txt` (needs [spinifex](https://github.com/lofar-astron/spinifex) and an internet connection). Skip this and set `IONO_LOC = None` to assume zero ionospheric RM.
4. **RM synthesis** — `python3 scripts/faraday_synthesis.py`. **Run this before fitting**: its RM-CLEAN components set the Faraday-depth prior range for each epoch (`REQUIRE_RMCLEAN` in `faraday_fit.py`), and it writes the per-epoch ISM RM estimate to `rmsynth/target/target_ism_rm.txt`.
5. **ISM RM prior (optional)** — set `PHI_ISM` in `source_config.py` to the median from `target_ism_rm.txt` and `CONSTRAIN_ISM_RM = True` to pin the first S/P component's RM to ISM + ionosphere.
6. **Flagging** — inspect `plots/target/*/..._flagging_diagnostic.png` and add per-epoch `[[overrides]]` (RFI ranges, clip thresholds) to `flagging_config.toml` as needed.
7. **λ² properties** — needed if you fit `T` components. `python3 scripts/setup_lambda_sq_properties.py` sets up everything that depends on the channels, from your QU text files (flagged as the fit flags them) plus the default `MEERKAT_BANDS`:
   - prints the λ² properties of each band and of all combined: RMTF FWHM, largest scale π/λ²_min, largest |φ| √3/δλ², and W_max (the widest Faraday-thick width the band is sensitive to, Rudnick & Cotton 2023);
   - recommends the σ_φ upper limit (2 × the largest W_max of any band) and narrows `PHI_MIN`/`PHI_MAX` to the largest |φ| if they are wider;
   - calibrates the thick-component integration grid (`THICK_NSIG_FIT`/`THICK_NPHI_FIT`) at that upper limit on every channel;
   - shows the `source_config.py` lines that would change and asks y/n. On yes it updates them and writes the λ² grid file for the Jeffreys σ_φ prior (`JEFFREYS_CHANNELS`, the union of the kept QU-text channels), so every epoch gets the same prior. `--yes` writes without asking.

   Run it after step 6 and again whenever the flagging or the bands change; models fitted with different grids can't be compared. Set `JEFFREYS_CHANNELS = 'observation'` to use each epoch's own channels instead.
8. **Fit** — `tools/run_all_model.sh` fits every model in `MODELS` to every epoch (slow: days for a full suite; parallelise across epochs on a cluster). Single fits: `python3 scripts/faraday_fit.py <MODEL_TYPE> files/target/QU_text/<file>.txt`.
9. **Model selection** — `python3 tools/compare_models.py` writes per-epoch summaries to `files/target/summary/`. Put the chosen models in `BEST_MODELS` in `tools/run_best_models.sh` to regenerate just those.
10. **Summary plot** — `python3 tools/plot_s_components.py` plots the S-component parameters vs time and writes a CSV to `results/target/`.

### Where the source-specific settings live

| File | What to set |
|---|---|
| `source_config.py` | Source name and directory, observatory, band centre, default MeerKAT bands (`MEERKAT_BANDS`), ionosphere, RM synthesis / CLEAN settings, fit options (tied RM, RM-CLEAN prior range), nested-sampling settings (sampler, cores, live points, stopping criteria, seed), every prior (Priors section: `P0_PRIOR`, `PSI_0_PRIOR` and the preferred EVPA, the Faraday-depth range, the ISM RM constraint, `SIGMA_PHI_PRIOR` with `JEFFREYS_CHANNELS`, `N_PRIOR`, `BETA_PRIOR`), jet PA, thick-component grid coefficients. **Shared by every tool.** |
| `flagging_config.toml` | Default clipping + per-epoch `[[overrides]]` (matched on substrings of the file stem) |
| `tools/run_all_model.sh` | `MODELS` fitted to every epoch, optional `EXTRA_MODELS` per epoch |
| `tools/run_best_models.sh` | `DEFAULT_MODELS` and per-epoch `BEST_MODELS` |
| `scripts/faraday_fit.py` | FDF plot windows (`FDF_PHI_RANGE`, `FDF_DIAG_PHI_RANGE`) |

---

## Scripts (`scripts/`)

The five library modules, imported by everything else and not run directly, and the three pipeline scripts. To import the modules elsewhere (e.g. in a notebook), put `scripts/` and the repository root on `sys.path`, as each script and tool does at the top:

```python
import sys
sys.path[:0] = ['<path>/Specpol/scripts', '<path>/Specpol']
```

| Module | Role |
|---|---|
| `faraday_utils.py` | Physical model components and spectral utilities: thin screens, power-law screens, thick screens (super-Gaussian, following Anderson et al. 2016), RM synthesis, RMTF, polarisation helpers, spinifex iono RM loading, MeerKAT band channels (UHF, L, S0–S4). |
| `faraday_data.py` | Data I/O and Stokes I fitting: loading QU text files, channel flagging, power-law and polynomial Stokes I fits, validation. |
| `faraday_model.py` | Bayesian fitting engine: dynesty wrapper, likelihood, prior transforms (Cartesian ↔ polar, RM ordering), result storage. |
| `faraday_plot.py` | Fit panels, corner plots, convergence diagnostics, FDF diagnostics, summary figures. |
| `faraday_processing.py` | Posterior post-processing: KDE mode detection, circular/axial angle handling, 68% HDIs per mode, $(a, b) \to (p_0, \psi_0)$. |

Pipeline scripts (run from any directory; paths are resolved from `BASE_DIR` in `source_config.py`):

| Script | Role |
|---|---|
| `faraday_fit.py` | Main fitting script: `python3 faraday_fit.py <MODEL_TYPE> <QU_text_file>`. `MODEL_TYPE` is a string of `S` (thin), `T` (thick), `P` (power-law) components, e.g. `S`, `ST`, `SST`, `PP`. |
| `faraday_synthesis.py` | RM synthesis + RM-CLEAN on every epoch with [RM-Tools](https://github.com/CIRADA-Tools/RM-Tools) `rmsynth1d`/`rmclean1d`; outputs to `rmsynth/target/`. Optional args override the target directories. |
| `faraday_simulate.py` | Simulates a dataset from a user-specified model and fits it with the same pipeline (validation, prior tests). Simulates the default `MEERKAT_BANDS`, or `SIM_BANDS`, or your QU text channels with `USE_DATA_CHANNELS = True` (Simulation section of `source_config.py`, with `SIM_N_CHAN`, `SNR` and the Stokes I spectrum). Outputs to `simulated/`, with a subdirectory per band combination (e.g. `simulated/L_S0/`). |
| `setup_lambda_sq_properties.py` | Everything that depends on the channels (step 7): λ² properties, σ_φ and φ limits, the thick-component integration grid and the Jeffreys λ² grid file; offers to update `source_config.py`. Writes `results/` and `plots/prior_calibration_diagnostics/`: the grid calibration and the channels kept per epoch and band with the Jeffreys σ_φ prior on each. |

## Tools (`tools/`)

Run from any directory; paths are resolved from `BASE_DIR` in `source_config.py`.

| Script | Role |
|---|---|
| `run_spinifex.py` | Ionospheric RMs from spinifex in a window around each epoch (position and time read from the QU text headers). |
| `compare_models.py` | Evidence-based model selection: simplest model within $\Delta \ln Z \leq 10$ of the best. Stops if an epoch's thick-component models used different σ_φ priors. |
| `plot_sigma_phi_prior.py` | Jeffreys σ_φ prior on the shared λ² grid against each epoch's own flagged channels, at a few N, with no fitting; writes `plots/target/sigma_phi_prior_diagnostic.png` and a table of the largest CDF difference per epoch. Run after `setup_lambda_sq_properties.py`. |
| `plot_s_components.py` | Time series of S-component parameters (iono-corrected RM) for one model type. |
| `run_all_model.sh`, `run_best_models.sh` | Batch runners (above). |

---

## Directory structure

```
Specpol/
├── source_config.py        ← settings shared by every tool
├── flagging_config.toml
├── scripts/                ← library modules and pipeline scripts
├── tools/                  ← runnable tools and batch runners
├── deprecated/             ← superseded tools, kept for reference
├── files/
│   ├── target/
│   │   ├── convert_json_to_text.py
│   │   ├── target_lambda_sq_grid.txt  ← λ² grid for the σ_φ prior (setup_lambda_sq_properties.py)
│   │   ├── polkat_json/    ← polkat JSON outputs (input)
│   │   ├── QU_text/        ← per-epoch QU spectra (fitting input)
│   │   └── summary/        ← model-selection summaries (compare_models.py)
│   └── spinifex_iono/      ← ionospheric RMs (run_spinifex.py)
├── results/target/         ← per-epoch nested sampling outputs (JSON + pkl)
├── plots/target/           ← per-epoch diagnostic plots
├── rmsynth/target/         ← RM synthesis / CLEAN outputs + target_ism_rm.txt
└── simulated/              ← faraday_simulate.py outputs
```

The `target` subdirectory name is `SOURCE_DIR` in `source_config.py`; there's no need to rename it per source, since each source gets its own copy of the template. The empty directories hold a `.gitkeep`.

---

## Dependencies

A pinned environment is in `requirements.txt` (Python 3.12.3):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Not covered by `requirements.txt`:

- **[polkat](https://github.com/AKHughes1994/polkat)** — MeerKAT polarisation calibration and QU extraction pipeline that produces the input JSON files. Only needed to process raw visibilities.
- **[spinifex](https://github.com/lofar-astron/spinifex)** — only needed for `run_spinifex.py`.
- **RM-Tools CLI** — `RM-Tools` is in `requirements.txt`, but make sure `rmsynth1d` and `rmclean1d` are on your `PATH`.

## Caveat

The default thick-component integration grid (`THICK_NSIG_FIT`, `THICK_NPHI_FIT`) was calibrated for MeerKAT L-band (0.85–1.8 GHz), σ_φ ≤ 50 and |φ| ≤ 500 rad/m². For another band or wider priors, run `setup_lambda_sq_properties.py` (step 7) before trusting thick-component results (see `EXAMPLE.md` §8.2).
