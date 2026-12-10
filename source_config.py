# =============================================================================
# SOURCE CONFIGURATION — the one file to edit when adapting to a new source
#
# Every script in tools/ (and files/<SOURCE_DIR>/convert_json_to_text.py)
# imports its source-specific settings from here, so they can't drift apart.
# Per-epoch flagging lives separately in flagging_config.toml, and the model
# lists per epoch live in run_all_model.sh / run_best_models.sh.
# =============================================================================
from pathlib import Path

import astropy.units as u
from astropy.coordinates import EarthLocation

BASE_DIR = Path(__file__).resolve().parent   # this file lives at the repository root
FLAGGING_CONFIG_FILE = BASE_DIR / 'flagging_config.toml'


# -----------------------------------------------------------------------------
# Source identity
# -----------------------------------------------------------------------------
SOURCE_NAME = ''         # e.g. 'GX_339-4'. Prefix of the QU text file names, written to their
                         # headers, and the substring used to find the source in the spinifex files
SOURCE_DIR  = 'target'   # subdirectory of files/, results/, plots/ and rmsynth/


# -----------------------------------------------------------------------------
# Telescope / band
# -----------------------------------------------------------------------------
# Observatory location, used by run_spinifex.py for the ionospheric RM (default: MeerKAT)
OBSERVATORY = EarthLocation(lon=21.44326 * u.deg, lat=-30.712455 * u.deg, height=1059.662443 * u.m)
CENTRAL_FREQ_GHZ = 1.28   # band centre, used as the Stokes I power-law reference (MeerKAT L-band)
LAMBDA_SQ_REF    = 0.05   # m²; ~band centre. psi_0 is sampled referenced to this lambda² (Faraday
                          # rotation removed; p0 unchanged), and power-law p0 is quoted here.
                          # 0.0 -> sample psi_0 at lambda² = 0 (not valid with 'P' components)
                          # None -> disable (power-law components fall back to lambda_sq_0 = 0.05 m²)

# Default MeerKAT bands, any of UHF, L, S0-S4 (MEERKAT_BAND_GHZ in faraday_utils.py). Simulated by
# faraday_simulate.py unless SIM_BANDS or USE_DATA_CHANNELS is set (below), and added to your QU
# text channels by scripts/setup_lambda_sq_properties.py. None -> no default bands
MEERKAT_BANDS  = ['L']
MEERKAT_N_CHAN = 1024   # equal channels per band


# -----------------------------------------------------------------------------
# Simulation (faraday_simulate.py; the true model and MODEL_TO_FIT stay in that file,
# everything else about the fit comes from the fitting settings below)
# -----------------------------------------------------------------------------
# Channels: your data's if USE_DATA_CHANNELS, else SIM_BANDS, else MEERKAT_BANDS, else MeerKAT L-band
USE_DATA_CHANNELS = False   # True: every channel in files/<SOURCE_DIR>/QU_text/*.txt (all epochs)
SIM_BANDS         = None    # MeerKAT bands to simulate, e.g. ['L', 'S4']; None -> MEERKAT_BANDS
SIM_N_CHAN        = None    # channels per band, e.g. 256 for quicker runs; None -> MEERKAT_N_CHAN
                            # (not with USE_DATA_CHANNELS: your data's channels are used as they are)
NAME_BY_BAND      = True    # outputs in simulated/<bands>/, e.g. simulated/L_S0/; False -> simulated/

# Synthetic data
SNR            = 50.0    # polarised S/N, as set by SNR_MODE; the noise sigma is the same in I, Q, U and every channel
SNR_MODE       = 'band'  # 'band': over the whole band, sqrt(Σ|P_i|²) / sigma, so more channels -> noisier channels;
                         # 'channel': the brightest channel's |P| / sigma, so more channels -> more total S/N
SPECTRAL_INDEX = -0.6    # Stokes I index (I ∝ ν^α) of emission without its own 'spectral_index'
NU_REF_GHZ     = 1.3     # reference frequency of the Stokes I power laws and each component's p0
OSCILLATION    = False   # add a sinusoidal oscillation (3 periods over λ²)
ONLY_I         = False   # True: fractional polarisation constant; False: polarised flux constant


# -----------------------------------------------------------------------------
# Ionosphere (spinifex)
# -----------------------------------------------------------------------------
IONO_LOC             = BASE_DIR / 'files' / 'spinifex_iono'   # spinifex dir or single file; None -> iono_rm = 0
IONO_HALF_WINDOW_MIN = 30     # iono RM = mean of spinifex rows within ± this many minutes of the epoch
PHI_SYS              = -0.3   # systematic offset of the spinifex iono RM (rad/m²): true iono = RM_iono - PHI_SYS

ISM_EXCLUDE  = ('ejecta',)   # epochs with any of these in the file stem are left out of the ISM median
MIN_PEAK_SNR = 6.0           # epochs whose FDF peak S/N (RM-tools snrPIfit) is below this are skipped


# -----------------------------------------------------------------------------
# RM synthesis (faraday_synthesis.py: RM-Tools rmsynth1d + rmclean1d)
# -----------------------------------------------------------------------------
RMSYNTH_WEIGHTING        = 'variance'  # channel weighting (-w): 'variance' (inverse-variance) or 'uniform' (all equal)
RMSYNTH_PHI_MAX          = 2500        # largest |Faraday depth| sampled, rad/m² (-l)
RMSYNTH_I_POLY_ORDER     = 4           # Stokes I polynomial order fitted before synthesis, 0-5 (-o)
RMSYNTH_SUPER_RESOLUTION = True        # sharpest RMSF, as per Rudnick & Cotton 2023 (--super-resolution)

# rmclean1d cutoffs: negative = multiples of the FDF noise (sigma), positive = absolute
RMCLEAN_CUTOFF        = -7   # initial CLEAN cutoff (-c)
RMCLEAN_WINDOW_CUTOFF = -3   # deeper CLEAN in windows around the components found first (-w)

# Optional per-epoch cutoff overrides: {(substrings of the file stem,): cutoff}; first match wins,
# e.g. RMCLEAN_CUTOFF_OVERRIDES = {('20240204',): -14}
RMCLEAN_CUTOFF_OVERRIDES        = {}
RMCLEAN_WINDOW_CUTOFF_OVERRIDES = {}


# -----------------------------------------------------------------------------
# Fitting (faraday_fit.py)
# -----------------------------------------------------------------------------
TIE_RM         = False   # share one phi_rm between all S/P components (switched on automatically for all-P models)
SKIP_IF_EXISTS = False   # True: skip fitting and load the existing .pkl if there is one (faraday_simulate.py too)

# Faraday-depth prior range from the RM-CLEAN components (run faraday_synthesis.py first)
USE_RMCLEAN_PHI_RANGE  = True   # derive phi_min/phi_max from the CLEAN components
REQUIRE_RMCLEAN        = True   # exit if no RM-CLEAN file is found, instead of falling back to PHI_MIN/PHI_MAX
RMCLEAN_THRESHOLD_FRAC = 1e-6   # CLEAN components above this fraction of the peak count as real
RMCLEAN_PHI_PADDING    = 10.0   # rad/m² added to each side of the derived range


# -----------------------------------------------------------------------------
# Nested sampling (faraday_fit.py, dynesty)
# -----------------------------------------------------------------------------
SAMPLER     = 'dynamic'   # 'dynamic' (DynamicNestedSampler, rwalk) or 'static' (NestedSampler, rslice)
N_CORES     = 15          # parallel processes; None -> all but 2 of the machine's cores
N_TRIALS    = 1           # repeat each fit with independent random draws; 1 = a single run
MASTER_SEED = 25031995    # random seed, so fits are reproducible

# Sampler settings, scaled with the number of model parameters n
NLIVE_FACTOR    = 150       # live points: nlive = NLIVE_FACTOR * n
SAMPLER_BOUND   = 'multi'   # dynesty bounding: 'multi' (multi-ellipsoid), 'single', 'balls', 'cubes' or 'none'
WALKS_BASE      = 25        # 'dynamic' (rwalk): walks = WALKS_BASE + WALKS_PER_PARAM * n
WALKS_PER_PARAM = 15
SLICE_FACTOR    = 3.0       # 'static' (rslice): slices = 3 + SLICE_FACTOR * n

# Stopping criteria
DLOGZ           = 0.1      # stop when the remaining ln Z is below this ('dynamic': its initial run)
NLIVE_INIT_DIV  = 2        # 'dynamic': initial run with nlive / NLIVE_INIT_DIV live points
NLIVE_BATCH_DIV = 6        # 'dynamic': each added batch with nlive / NLIVE_BATCH_DIV live points
N_EFFECTIVE     = 10_000   # 'dynamic': stop once the posterior has this many effective samples
MAX_ITER        = None     # iteration cap; None -> no limit
MAX_CALL        = None     # likelihood-call cap; None -> no limit
# Slower, more precise ln Z: DLOGZ = 0.01; faster, rougher 'dynamic' settings: NLIVE_INIT_DIV = 3


# -----------------------------------------------------------------------------
# Priors (every prior used by faraday_fit.py, faraday_simulate.py and the tools)
# -----------------------------------------------------------------------------
# Scalar priors are spec tuples:
#   ('uniform', min, max)                       ('log_uniform', min, max)
#   ('gaussian', mean, std)                     ('truncated_gaussian', mean, std, min, max)
#   ('fixed', value)
#   ('jeffreys', sigma_max, channels)           sigma_phi only (see SIGMA_PHI_PRIOR)

# Fractional polarisation p0 of every component: (p0_min, p0_max, distribution), with
# distribution 'radial_uniform' (p(p0) = const), 'log_uniform' (p0_min > 0) or
# 'area_uniform' (p(p0) ∝ p0, i.e. uniform Cartesian a, b)
P0_PRIOR = (0.0, 0.50, 'radial_uniform')

# psi_0: 'uniform', or 'peaked' near PEAKED_ANGLE_DEG (and +90°) when a preferred EVPA is
# expected a priori; f(psi_0) ∝ exp(PEAKED_ANGLE_K cos(4 (psi_0 - PEAKED_ANGLE_DEG)))
PSI_0_PRIOR      = 'uniform'
PEAKED_ANGLE_K   = 1.0   # concentration; higher = more peaked
PEAKED_ANGLE_DEG = 0.0   # preferred psi_0, degrees

# Faraday depth (phi_rm, phi_peak): uniform over the RM-CLEAN range of each epoch
# (USE_RMCLEAN_PHI_RANGE), or over [PHI_MIN, PHI_MAX] when that can't be derived, rad/m²
PHI_MIN = -500.0
PHI_MAX = 500.0

# Mixed S/T models: confine the first S component's phi_rm to this window (to break
# the S/T degeneracy), e.g. ('uniform', -20.0, 20.0). None -> full [phi_min, phi_max] range.
MIXED_ST_CONSTRAINED_PHI_RM = None

# Optional prior pinning the first S (or P) component's RM to the ISM + iono value.
# Run faraday_synthesis.py first: it writes rmsynth/<SOURCE_DIR>/<SOURCE_DIR>_ism_rm.txt,
# whose median (already corrected for iono and PHI_SYS) is what PHI_ISM should be set to.
CONSTRAIN_ISM_RM = False
PHI_ISM          = 0.0                  # expected Galactic ISM Faraday depth (rad/m²)
PHI_ISM_SIGMA    = 3.0                  # Gaussian std of the truncated prior (rad/m²)
PHI_ISM_RANGE    = 3.5 * PHI_ISM_SIGMA  # truncation half-width; 0 -> fixed at PHI_ISM

# Thick components, sigma_phi (rad/m²). Any spec tuple, e.g.
#   ('jeffreys', 50.0, JEFFREYS_CHANNELS)  conditional Jeffreys prior given N on [0, 50]. It goes
#       to zero linearly as sigma_phi -> 0 (where a T component is degenerate with an S one) and
#       falls off where the component is depolarized across the whole band; for slab-like
#       (large N) components its tail falls only as 1/sigma_phi, so sigma_max sets its
#       normalisation. 50 ≈ π / (2 λ²_min), the largest Faraday-thick scale L-band can detect
#   ('log_uniform', 3.0, 50.0)  a lower bound ~1/6 the RMTF FWHM breaks the S/T degeneracy
#   ('uniform', 0.0, 50.0) or ('fixed', 10.0)
# Jeffreys channels: a grid file (columns freq_Hz, lambda_sq, weight; written by
# scripts/setup_lambda_sq_properties.py) gives every epoch the same prior; 'observation' uses each
# epoch's own unflagged channels, weighted by 2 / (Q_err² + U_err²)
JEFFREYS_CHANNELS  = BASE_DIR / 'files' / SOURCE_DIR / f'{SOURCE_DIR}_lambda_sq_grid.txt'
JEFFREYS_N_NODES   = 64     # N nodes, log-spaced over the N prior range
JEFFREYS_SIG_NODES = 2048   # sigma_phi nodes on [0, sigma_max]
SIGMA_PHI_PRIOR    = ('jeffreys', 50.0, JEFFREYS_CHANNELS)

# Thick components, super-Gaussian shape N (2: Gaussian, large: slab). A jeffreys
# sigma_phi prior needs a bounded or fixed N prior
N_PRIOR = ('log_uniform', 2.0, 50.0)

# Power-law components, spectral index beta of p(λ²)
BETA_PRIOR = ('uniform', -5.0, 5.0)


# -----------------------------------------------------------------------------
# Thick-component integration grid
# -----------------------------------------------------------------------------
# For N != 2, ThickComponent integrates the super-Gaussian FDF on a phi grid with
# half-width N_SIG * sigma_phi and N_PHI points, where N_SIG(N) and N_PHI(N) =
# a * N**b + c. Defaults: MeerKAT L-band (0.85-1.8 GHz), sigma_phi = 50 and
# phi_peak = 500 rad/m². For another band or wider priors run
# scripts/setup_lambda_sq_properties.py, which offers to update these lines.
THICK_NSIG_FIT = (19.556, -2.190, 1.316)     # (a, b, c): grid half-width in sigma_phi units
THICK_NPHI_FIT = (7252.291, -4.310, 55.407)  # (a, b, c): grid points (rounded to odd)

# Channels the sigma_phi upper limit, the Jeffreys grid file and the thick-component grid were set
# up for (written by setup_lambda_sq_properties.py); simulations warn if MEERKAT_BANDS aren't among them
LAMBDA_SQ_SETUP = 'L'


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
JET_PA = None   # jet position angle (lower, upper) in deg, e.g. (140.0, 150.0); shown on the
                # psi0 panel of plot_s_components.py (with +90 deg). None hides it
CORNER_DATAPOINTS = True   # draw the individual posterior samples in the corner plots; set False for
                           # journal figures (tens of thousands of points make the PDFs huge)
