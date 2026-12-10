"""
faraday_data: Loading, flagging and Stokes I fitting of the polarization data.

PolarizationData holds one epoch's λ², Q, U (and I) with errors. DataLoader
reads QU text files in physical or fractional units, flags bad channels
(FlaggingConfig) and fits Stokes I (IFitter: power law or polynomial in λ²),
giving the fractional q, u that the fits use. Also data validation and saving.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

from faraday_utils import C_LIGHT

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        raise ImportError("Python ≥3.11 required for tomllib, or install tomli: pip install tomli")


# =============================================================================
# DATA CONTAINERS
# =============================================================================

@dataclass
class FlaggingConfig:
    """
    Channel flagging applied while loading the data.

    Steps run in this order:
    0. Non-finite / invalid values
    1. Gross outliers in any Stokes I/Q/U/V value or error (single pass)
    2. Extreme Stokes I values (clip_stokes_i)
    3. Frequency ranges (freq_ranges)
    4. Error outliers (sigma_clip_errors, iterative)
    5. Spectral baseline outliers (sigma_clip_spectrum, iterative)
    6. Significant Stokes V (sigma_clip_v, iterative)

    Args:
        sigma_clip_extreme: Step 1: flag any value or error more than this many
            MAD sigma from its median, before the iterative steps (catches
            corrupt / RFI channels). None disables it. Default 50.
        clip_stokes_i: Step 2: clip the highest (positive) or lowest (negative)
            Stokes I values, e.g. 2 (2 highest), -3 (3 lowest), [-1, 2] (both).
            None disables it.
        freq_ranges: Step 3: frequency ranges to flag in GHz, e.g. '1.7~1.8' or
            ['1.7~1.8', '0.5~0.63']. None disables it.
        sigma_clip_errors: Step 4: flag errors (or log errors) more than this
            many sigma above the median. None disables it.
        sigma_clip_errors_space: Space for step 4: 'linear' (the errors) or
            'log' (log errors, often better for lognormal-like errors; 'logspace'
            and 'ln' also accepted).
        sigma_clip_spectrum: Step 5: flag residuals from a smooth polynomial
            baseline (in frequency) with |z| above this. None disables it.
        spectrum_stokes: Stokes parameters for step 5, case-insensitive: e.g. 'I',
            ['Q', 'U'], or 'QU' (the amplitude √(Q² + U²), for when high-RM
            wrapping makes Q and U unfittable; can't be combined with 'Q' or 'U').
            None -> ['I'].
        spectrum_deg: Degree of the step-5 baseline, a weighted polynomial in
            standardised frequency. Typically 2-4. Default 3.
        spectrum_jitter: Floor added in quadrature to the Stokes I errors in
            step 5 (same units as I), in the baseline weights and, with
            spectrum_whiten_residuals=False, in the residual scale.
        spectrum_clip_sided: Step-5 side: 'two' (|z| > threshold), 'low' (dips
            only) or 'high' (spikes only).
        spectrum_whiten_residuals: Step-5 residual scale. True:
            z = (X - X̂) / MAD_sigma(X - X̂), so the threshold is a Gaussian
            significance however well the errors are calibrated (the formal
            errors are used if the MAD is zero). False:
            z = (X - X̂) / √(dX² + spectrum_jitter²).
        sigma_clip_v: Step 6: flag channels with |(V - reference) / σ_V| above
            this, or 'auto' for one expected false positive. None disables it.
        clip_v_against: Step-6 reference: 'median' or 'zero'.
        max_iter: Maximum iterations of the iterative steps (4-6).
        verbose: Print flagging statistics.
    """
    sigma_clip_extreme: float = 50.0

    clip_stokes_i: int = None
    freq_ranges: str = None

    sigma_clip_errors: float = None
    sigma_clip_errors_space: str = 'linear'

    sigma_clip_spectrum: float = None
    spectrum_stokes: str = None
    spectrum_deg: int = 3
    spectrum_jitter: float = 0.0
    spectrum_clip_sided: str = 'two'
    spectrum_whiten_residuals: bool = True

    sigma_clip_v: float = None
    clip_v_against: str = 'median'

    max_iter: int = 10
    verbose: bool = True


def load_flagging_config(data_file, config_file, max_iter=10, verbose=True):
    """
    FlaggingConfig for one epoch from flagging_config.toml.

    The [default] block is updated with the first [[overrides]] block whose
    'match' substrings appear in the data file stem. The step-5 Stokes I
    jitter floor is jitter_frac times the median Stokes I of the file.

    Args:
        data_file: QU text file of the epoch
        config_file: flagging_config.toml
        max_iter: Maximum iterations of the iterative flagging steps
        verbose: Print which settings were applied

    Returns:
        FlaggingConfig
    """
    data_file = Path(data_file)
    with open(config_file, 'rb') as fh:
        cfg = tomllib.load(fh)

    params = dict(cfg['default'])
    for override in cfg.get('overrides', []):
        if any(m in data_file.stem for m in override['match']):
            params.update({k: v for k, v in override.items() if k != 'match'})
            if verbose:
                print(f"Flagging: applied override (match={override['match']})")
            break
    else:
        if verbose:
            print("Flagging: using default configuration")

    stokes_i_median = np.median(np.loadtxt(data_file)[:, 1])
    spectrum_jitter = params['jitter_frac'] * stokes_i_median
    if verbose:
        print(f"Stokes I median: {stokes_i_median:.6f}")
        print(f"Jitter fraction: {params['jitter_frac']} ({params['jitter_frac']*100:.1f}%)")
        print(f"Calculated jitter: {spectrum_jitter:.6f}")

    return FlaggingConfig(
        sigma_clip_extreme=params['sigma_clip_extreme'],
        freq_ranges=params['freq_ranges'],
        clip_stokes_i=None,
        max_iter=max_iter,
        sigma_clip_errors=params['sigma_clip_errors'],
        sigma_clip_errors_space='log',
        sigma_clip_spectrum=params['sigma_clip_spectrum'],
        spectrum_deg=params['spectrum_deg'],
        spectrum_jitter=spectrum_jitter,
        spectrum_clip_sided=params['spectrum_clip_sided'],
        spectrum_stokes=params['spectrum_stokes'],
        sigma_clip_v=params['sigma_clip_v'],
        clip_v_against='median',
        verbose=verbose,
    )


@dataclass
class PolarizationData:
    """
    One epoch of polarization data (observed or simulated).

    Args:
        lambda_sq: Wavelength squared (m²), shape (n_chan,)
        Q: Stokes Q (fractional once divided by the I model), shape (n_chan,)
        U: Stokes U (as Q), shape (n_chan,)
        Q_err: Error on Q; None -> zeros
        U_err: Error on U; None -> zeros
        I: Stokes I (physical units), optional
        I_err: Error on I; None -> zeros if I is given
    """
    lambda_sq: np.ndarray
    Q: np.ndarray
    U: np.ndarray
    Q_err: np.ndarray = None
    U_err: np.ndarray = None
    I: np.ndarray = None
    I_err: np.ndarray = None

    def __post_init__(self):
        """Check the array lengths match and fill in missing errors with zeros."""
        n = len(self.lambda_sq)
        assert self.Q.shape == (n,), "Q must have same length as lambda_sq"
        assert self.U.shape == (n,), "U must have same length as lambda_sq"

        if self.Q_err is None:
            self.Q_err = np.zeros(n)
        if self.U_err is None:
            self.U_err = np.zeros(n)

        if self.I is not None:
            assert self.I.shape == (n,), "I must have same length as lambda_sq"
            if self.I_err is None:
                self.I_err = np.zeros(n)

    @property
    def q(self):
        """Fractional Stokes q (Q, when Q is already fractional)."""
        return self.Q

    @property
    def u(self):
        """Fractional Stokes u (U, when U is already fractional)."""
        return self.U

    @property
    def p(self):
        """Fractional polarization p = √(q² + u²)."""
        return np.sqrt(self.Q**2 + self.U**2)

    @property
    def psi(self):
        """Polarization angle ψ = ½ arctan2(u, q) (rad)."""
        return 0.5 * np.arctan2(self.U, self.Q)


# =============================================================================
# STOKES I FITTING
# =============================================================================

class IFitter:
    """
    Weighted fit of a smooth Stokes I spectrum (power law or polynomial in λ²).

    The power law is I(λ²) = I₀ (λ²/λ²₀)^α, i.e. I(ν) ∝ ν^(-2α).

    Args:
        model: 'power-law' or 'polynomial'
        poly_degree: Polynomial degree (model='polynomial')
        central_freq: Reference frequency (GHz) of the power law, λ²₀ =
            (c / central_freq)²; None -> λ²₀ = median λ² of the data
    """

    def __init__(self, model='power-law', poly_degree=3, central_freq=None):
        self.model = model
        self.poly_degree = poly_degree
        self.central_freq = central_freq
        self.fit_params = None
        self.fit_cov = None
        self.I_fit = None
        self.I_fit_err = None
        self.lambda_sq = None  # kept for plotting

    def fit(self, lambda_sq, I, I_err, compute_err=True, alpha_guess=None):
        """
        Fit Stokes I.

        Args:
            lambda_sq: Wavelength squared (m²)
            I: Stokes I
            I_err: Error on I
            compute_err: Also compute the error on the fitted I
            alpha_guess: Starting power-law index (power law only); None -> from
                a log-log fit to the band edges

        Returns:
            (I_fit, I_fit_err); I_fit_err is all zeros if compute_err is False
        """
        weights = 1.0 / I_err**2   # inverse variance

        # =====================================================================
        # STEP 1: Fit the model (parameters + covariance)
        # =====================================================================
        if self.model == 'power-law':
            # Reference λ²₀ at central_freq if set, else the data median
            if self.central_freq is not None:
                lambda_sq_0 = (C_LIGHT / (self.central_freq * 1e9))**2
            else:
                lambda_sq_0 = np.median(lambda_sq)

            # Starting I0
            I0_guess = np.median(I)

            # Starting alpha from a log-log fit to the band edges, unless given
            if alpha_guess is None:
                # Top and bottom 20% of the λ² range
                n = len(lambda_sq)
                edge_fraction = 0.2
                n_edge = max(3, int(n * edge_fraction))  # At least 3 points

                # Bottom and top edges
                bottom_idx = np.arange(min(n_edge, n // 2))
                top_idx = np.arange(max(n // 2, n - n_edge), n)
                edge_idx = np.concatenate([bottom_idx, top_idx])

                # Fit line in log-log space: ln(I) = const + α · ln(λ²)
                # Avoid log(0) or log(negative)
                valid_mask = (lambda_sq[edge_idx] > 0) & (I[edge_idx] > 0)
                if np.sum(valid_mask) >= 3:
                    ln_lsq = np.log(lambda_sq[edge_idx][valid_mask])
                    ln_I = np.log(I[edge_idx][valid_mask])
                    # Weight by SNR
                    snr = I[edge_idx][valid_mask] / I_err[edge_idx][valid_mask]
                    snr_weight = np.clip(snr, 0.1, 100)  # Avoid extreme weights

                    # Fit: slope is α
                    try:
                        poly_coeffs = np.polyfit(ln_lsq, ln_I, deg=1, w=snr_weight)
                        alpha_auto = poly_coeffs[0]
                    except:
                        alpha_auto = -0.7   # default start if the edge fit fails
                else:
                    alpha_auto = -0.7       # default start (too few edge channels)

                alpha_init = alpha_auto
            else:
                alpha_init = alpha_guess

            # Fit [I0, alpha] with λ²₀ fixed
            p0 = [I0_guess, alpha_init]

            # 2-parameter power law with the reference λ²₀ fixed
            def power_law_2param(lsq, I0, alpha):
                return I0 * (lsq / lambda_sq_0)**alpha

            # Fit the power law within bounds
            bounds = ([0, -5], [np.inf, 5])
            try:
                self.fit_params, self.fit_cov = curve_fit(
                    power_law_2param, lambda_sq, I, p0=p0, sigma=I_err,
                    absolute_sigma=False, bounds=bounds
                )
            except RuntimeError:
                print("Warning: Power-law fit failed. Using polynomial instead.")
                self.model = 'polynomial'
                return self.fit(lambda_sq, I, I_err, compute_err=compute_err)

            # Store the reference λ²₀ for later use
            self.lambda_sq_0 = lambda_sq_0

            # Fitted I
            I_fit = power_law_2param(lambda_sq, *self.fit_params)

        else:  # polynomial (with covariance if errors are wanted)
            if compute_err:
                self.fit_params, self.fit_cov = np.polyfit(
                    lambda_sq, I, self.poly_degree, w=np.sqrt(weights), cov=True
                )
            else:
                self.fit_params = np.polyfit(lambda_sq, I, self.poly_degree, w=np.sqrt(weights))
                self.fit_cov = None

            I_fit = np.polyval(self.fit_params, lambda_sq)

        # =====================================================================
        # STEP 2: Error on the fitted I, Var(I) = J Cov J^T
        # =====================================================================
        if compute_err and self.fit_cov is not None:
            # Model-specific Jacobian
            if self.model == 'power-law':
                # Jacobian w.r.t. [I0, alpha]
                I0, alpha = self.fit_params
                ratio = lambda_sq / self.lambda_sq_0

                dI_dI0 = ratio**alpha
                dI_dalpha = I0 * ratio**alpha * np.log(ratio)

                jac = np.column_stack([dI_dI0, dI_dalpha])

            else:  # polynomial
                # Jacobian w.r.t. [cₙ, ..., c₀] (np.polyval order): ∂I/∂cᵢ = (λ²)ⁱ
                jac_list = []
                for coeff_idx in range(self.poly_degree, -1, -1):
                    jac_list.append(lambda_sq**coeff_idx)

                jac = np.column_stack(jac_list)

            # Error propagation: Var(I) = J Cov J^T
            I_fit_var = np.sum(jac @ self.fit_cov * jac, axis=1)
            I_fit_err = np.sqrt(np.abs(I_fit_var))
        else:
            I_fit_err = np.zeros_like(I_fit)

        # Kept for later use (e.g. plotting)
        self.lambda_sq = np.asarray(lambda_sq)
        self.I_fit = I_fit
        self.I_fit_err = I_fit_err

        return I_fit, I_fit_err

    def __repr__(self):
        if self.fit_params is None:
            return f"IFitter(model='{self.model}', not fitted)"

        if self.model == 'power-law':
            I0, alpha = self.fit_params
            return f"IFitter(power-law: I₀={I0:.3e}, λ²₀={self.lambda_sq_0:.4f} (fixed), α_λ²={alpha:.3f}, α_ν={-2*alpha:.3f})"
        else:
            return f"IFitter(polynomial: degree={self.poly_degree})"


# =============================================================================
# CHANNEL FLAGGING
# =============================================================================

def _mad_sigma(x):
    """
    Robust standard deviation from the median absolute deviation, 1.4826 MAD.

    Args:
        x: Values (non-finite ones are ignored)

    Returns:
        Robust sigma (0 if there are no finite values)
    """
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad  # MAD -> sigma for a normal distribution


def flag_channels(data_dict, config: FlaggingConfig):
    """
    Flag bad channels, running the FlaggingConfig steps in order.

    See FlaggingConfig for the steps and their options.

    Args:
        data_dict: Channel arrays 'freq', 'I', 'Q', 'U', 'dI', 'dQ', 'dU'
            (and optionally 'V', 'dV')
        config: FlaggingConfig

    Returns:
        Dict with 'mask' (True = flagged), 'kept_indices', 'flag_counts'
        (statistics per step), 'raw_data' (copy of the input), 'n_total',
        'n_flagged', 'n_kept', 'flagged_regions' (freq_ranges to highlight on
        plots, or None) and 'spectral_fit' (the step-5 baselines, or None)
    """
    # Validate input
    required_keys = ['freq', 'I', 'Q', 'U', 'dI', 'dQ', 'dU']
    for key in required_keys:
        if key not in data_dict:
            raise KeyError(f"data_dict missing required key '{key}'")

    n = len(data_dict['freq'])

    # Basic length validation
    for k, v in data_dict.items():
        if len(v) != n:
            raise ValueError(f"data_dict key '{k}' has length {len(v)} != {n}")

    mask = np.zeros(n, dtype=bool)  # False = good, True = flagged
    flag_counts = {}

    if config.verbose:
        print(f"\nChannel Flagging:")
        print(f"  Total channels: {n}")

    # =========================================================================
    # Step 0: Flag non-finite / invalid values (deterministic)
    # =========================================================================
    flags_before = mask.sum()

    for k, v in data_dict.items():
        arr = np.asarray(v, dtype=float)

        # Flag non-finite values for any provided array
        nonfinite = ~np.isfinite(arr)
        if nonfinite.any():
            mask |= nonfinite

        # For uncertainty arrays, flag non-positive values too
        if k.startswith('d'):
            bad_err = np.isfinite(arr) & (arr <= 0)
            if bad_err.any():
                mask |= bad_err

    flags_total = mask.sum() - flags_before
    if flags_total > 0:
        flag_counts['Non-finite / invalid'] = {
            'count': flags_total,
            'notes': 'Flagged NaN/Inf values (and dX <= 0 for uncertainties)'
        }
        if config.verbose:
            print(f"  - Non-finite / invalid values: {flags_total} channels")
    else:
        if config.verbose:
            print(f"  - Non-finite / invalid values: 0 channels")

    # =========================================================================
    # Step 1: Gross outlier rejection across all Stokes flux and errors
    # =========================================================================
    if config.sigma_clip_extreme is not None:
        flags_before = mask.sum()
        threshold = float(config.sigma_clip_extreme)

        stokes_keys = [k for k in ['I', 'Q', 'U', 'V', 'dI', 'dQ', 'dU', 'dV']
                       if k in data_dict]

        for key in stokes_keys:
            arr = np.asarray(data_dict[key], dtype=float)
            valid = (~mask) & np.isfinite(arr)
            if valid.sum() < 5:
                continue

            med = np.median(arr[valid])
            sig = _mad_sigma(arr[valid])
            if sig == 0:
                sig = np.std(arr[valid])
            if sig == 0:
                continue

            outliers = np.isfinite(arr) & (~mask) & (np.abs(arr - med) > threshold * sig)
            mask |= outliers

        flags_total = mask.sum() - flags_before
        if flags_total > 0:
            flag_counts['Gross outliers'] = {
                'count': flags_total,
                'threshold': f'{threshold:.0f}σ (MAD)',
            }
            if config.verbose:
                print(f"  - Gross outliers ({threshold:.0f}σ MAD, all IQUV flux+errors): "
                      f"{flags_total} channels")
        else:
            if config.verbose:
                print(f"  - Gross outliers ({threshold:.0f}σ MAD): 0 channels")
    else:
        if config.verbose:
            print(f"  - Gross outliers: Not applied (None)")

    # =========================================================================
    # Step 2: Clip extreme Stokes I values (deterministic)
    # =========================================================================
    if config.clip_stokes_i is not None:
        flags_before = mask.sum()

        I = np.asarray(data_dict['I']).astype(float)
        unflagged_idx = np.where(~mask)[0]

        if unflagged_idx.size > 0:
            # Parse clip specification
            if isinstance(config.clip_stokes_i, int):
                clip_spec = [config.clip_stokes_i]
            else:
                clip_spec = list(config.clip_stokes_i)

            low_n = int(abs(sum(x for x in clip_spec if x < 0)))
            high_n = int(sum(x for x in clip_spec if x > 0))

            # Flag lowest values
            if low_n > 0:
                unflagged_idx_now = np.where(~mask)[0]
                if unflagged_idx_now.size > 0:
                    unflagged_I = I[unflagged_idx_now]
                    n_to_flag = min(low_n, unflagged_idx_now.size)
                    if n_to_flag > 0:
                        order = np.argsort(unflagged_I)
                        mask[unflagged_idx_now[order[:n_to_flag]]] = True

            # Flag highest values
            if high_n > 0:
                unflagged_idx_now = np.where(~mask)[0]
                if unflagged_idx_now.size > 0:
                    unflagged_I_now = I[unflagged_idx_now]
                    n_to_flag = min(high_n, unflagged_idx_now.size)
                    if n_to_flag > 0:
                        order = np.argsort(unflagged_I_now)
                        mask[unflagged_idx_now[order[-n_to_flag:]]] = True

        flags_total = mask.sum() - flags_before
        if flags_total > 0:
            flag_counts['Stokes I clipping'] = {
                'count': flags_total,
                'spec': config.clip_stokes_i
            }
            if config.verbose:
                print(f"  - Stokes I clipping (spec: {config.clip_stokes_i}): {flags_total} channels")
        else:
            if config.verbose:
                print(f"  - Stokes I clipping: 0 channels")
    else:
        if config.verbose:
            print(f"  - Stokes I clipping: Not applied (None)")

    # =========================================================================
    # Step 3: Flag specific frequency ranges (deterministic)
    # =========================================================================
    if config.freq_ranges is not None:
        flags_before = mask.sum()

        freq_hz = np.asarray(data_dict['freq']).astype(float)
        freq_ghz = freq_hz / 1e9

        # Handle single string or list of strings
        if isinstance(config.freq_ranges, str):
            ranges_list = [config.freq_ranges]
        else:
            ranges_list = list(config.freq_ranges)

        for freq_range in ranges_list:
            if '~' in freq_range:
                try:
                    freq_min_str, freq_max_str = freq_range.split('~')
                    freq_min = float(freq_min_str.strip())
                    freq_max = float(freq_max_str.strip())

                    range_flags = (freq_ghz >= freq_min) & (freq_ghz <= freq_max)
                    mask |= range_flags

                except ValueError:
                    if config.verbose:
                        print(f"  Warning: Could not parse frequency range '{freq_range}'")
                    continue
            else:
                if config.verbose:
                    print(f"  Warning: Frequency range '{freq_range}' missing '~' separator")

        flags_total = mask.sum() - flags_before
        if flags_total > 0:
            flag_counts['Frequency ranges'] = {
                'count': flags_total,
                'ranges': config.freq_ranges
            }
            if config.verbose:
                print(f"  - Frequency ranges ({config.freq_ranges}): {flags_total} channels")
        else:
            if config.verbose:
                print(f"  - Frequency ranges: 0 channels")
    else:
        if config.verbose:
            print(f"  - Frequency ranges: Not applied (None)")

    # =========================================================================
    # Step 4: Sigma-clip error outliers (statistical, iterative)
    # =========================================================================
    if config.sigma_clip_errors is not None:
        flags_before = mask.sum()

        iterations_used = 0
        errors_clip_space = str(getattr(config, 'sigma_clip_errors_space', 'linear')).lower()

        # Iterative clipping to refine statistics
        for iteration in range(int(getattr(config, 'max_iter', 0))):
            iterations_used = iteration + 1
            newly_flagged_this_iter = False

            for stokes in ['I', 'Q', 'U', 'V']:
                err_key = f'd{stokes}'
                if err_key not in data_dict:
                    continue

                errs = np.asarray(data_dict[err_key]).astype(float)

                # Only consider finite, unflagged, and positive errors (<=0 already flagged in Step 0)
                finite = np.isfinite(errs) & (~mask) & (errs > 0)
                if not finite.any():
                    continue

                if errors_clip_space in ('log', 'logspace', 'ln'):
                    # Log-space clipping (lognormal-like errors)
                    log_err = np.log(errs[finite])
                    med_log = np.median(log_err)
                    sigma_log = _mad_sigma(log_err)

                    if sigma_log == 0:
                        sigma_log = np.std(log_err) if finite.sum() > 1 else 0.0
                    if sigma_log == 0:
                        continue

                    with np.errstate(divide='ignore', invalid='ignore'):
                        err_flags = np.log(errs) > (med_log + config.sigma_clip_errors * sigma_log)

                else:
                    # Linear-space clipping (default)
                    med_err = np.median(errs[finite])
                    sigma_err_est = _mad_sigma(errs[finite])

                    if sigma_err_est == 0:
                        sigma_err_est = np.std(errs[finite]) if finite.sum() > 1 else 0.0
                    if sigma_err_est == 0:
                        continue

                    err_flags = errs > (med_err + config.sigma_clip_errors * sigma_err_est)

                newly_flagged = err_flags & (~mask) & np.isfinite(errs) & (errs > 0)

                if newly_flagged.any():
                    mask |= newly_flagged
                    newly_flagged_this_iter = True

            # Stop if no new flags in this iteration
            if not newly_flagged_this_iter:
                break

        flags_total = mask.sum() - flags_before
        if flags_total > 0:
            threshold_desc = (f'{config.sigma_clip_errors:.1f}σ above median in log-space'
                              if errors_clip_space in ('log', 'logspace', 'ln')
                              else f'{config.sigma_clip_errors:.1f}σ above median')
            flag_counts['Error outliers'] = {
                'count': flags_total,
                'threshold': threshold_desc,
                'space': errors_clip_space,
                'iterations': iterations_used
            }
            if config.verbose:
                print(f"  - Error outliers (threshold: {threshold_desc}, "
                      f"{iterations_used} iter): {flags_total} channels")
        else:
            if config.verbose:
                print(f"  - Error outliers: 0 channels")
    else:
        if config.verbose:
            print(f"  - Error outliers: Not applied (None)")

    # =========================================================================
    # Step 5: Spectral baseline clipping on specified Stokes (statistical, iterative)
    # =========================================================================
    sigma_clip_spectrum = getattr(config, 'sigma_clip_spectrum', None)

    if sigma_clip_spectrum is not None:
        flags_before = mask.sum()

        freq_hz = np.asarray(data_dict['freq'], dtype=float)
        spectrum_deg = int(getattr(config, 'spectrum_deg', 3))
        spectrum_jitter = float(getattr(config, 'spectrum_jitter', 0.0))
        spectrum_clip_sided = str(getattr(config, 'spectrum_clip_sided', 'two')).lower()

        # Parse which Stokes parameters to clip (case-insensitive)
        spectrum_stokes = getattr(config, 'spectrum_stokes', None)
        if spectrum_stokes is None:
            spectrum_stokes_list = ['I']  # Default to Stokes I only
        elif isinstance(spectrum_stokes, str):
            spectrum_stokes_list = [spectrum_stokes.upper()]
        else:
            spectrum_stokes_list = [s.upper() for s in spectrum_stokes]

        # Validate: QU cannot be combined with Q or U individually
        if 'QU' in spectrum_stokes_list and ('Q' in spectrum_stokes_list or 'U' in spectrum_stokes_list):
            raise ValueError(
                "spectrum_stokes: 'QU' (linear polarization amplitude) cannot be combined "
                "with 'Q' or 'U' individually — use one or the other."
            )

        do_qu_clip = 'QU' in spectrum_stokes_list
        regular_stokes = [s for s in spectrum_stokes_list if s != 'QU']

        # Ensure 'I' is always first in regular stokes (for cumulative flagging)
        if 'I' in regular_stokes:
            regular_stokes = ['I'] + [s for s in regular_stokes if s != 'I']

        whiten = bool(getattr(config, 'spectrum_whiten_residuals', True))
        iterations_used = 0
        final_fits = {}  # Final polynomial fits for plotting, keyed by Stokes parameter (and 'QU' for the amplitude)
        total_flags_this_step = 0

        for iteration in range(int(getattr(config, 'max_iter', 0))):
            iterations_used = iteration + 1
            newly_flagged_this_iter = False

            # --- Regular per-Stokes polynomial baseline clipping ---
            for stokes in regular_stokes:
                if stokes not in data_dict or f'd{stokes}' not in data_dict:
                    if config.verbose and iteration == 0:
                        print(f"  Warning: Stokes {stokes} or d{stokes} not in data, skipping spectral clipping for {stokes}")
                    continue

                X = np.asarray(data_dict[stokes], dtype=float)
                dX = np.asarray(data_dict[f'd{stokes}'], dtype=float)

                fit_ok = (~mask) & np.isfinite(freq_hz) & np.isfinite(X) & np.isfinite(dX) & (dX > 0)

                if fit_ok.sum() < max(spectrum_deg + 2, 10):
                    continue

                current_jitter = spectrum_jitter if stokes == 'I' else 0.0

                try:
                    freq_norm = (freq_hz - np.mean(freq_hz[fit_ok])) / np.std(freq_hz[fit_ok])
                    weights = 1.0 / np.sqrt(dX[fit_ok]**2 + current_jitter**2)
                    coef = np.polyfit(freq_norm[fit_ok], X[fit_ok], deg=spectrum_deg, w=weights)
                    final_fits[stokes] = {
                        'coef': coef,
                        'freq_mean': np.mean(freq_hz[fit_ok]),
                        'freq_std': np.std(freq_hz[fit_ok])
                    }
                except Exception:
                    continue

                freq_norm_all = (freq_hz - final_fits[stokes]['freq_mean']) / final_fits[stokes]['freq_std']
                X_hat = np.polyval(coef, freq_norm_all)

                r = X - X_hat
                with np.errstate(divide='ignore', invalid='ignore'):
                    if whiten:
                        r_finite = r[fit_ok & np.isfinite(r)]
                        r_mad = _mad_sigma(r_finite) if r_finite.size > 1 else 0.0
                        denom = r_mad if r_mad > 0 else np.sqrt(dX**2 + current_jitter**2)
                    else:
                        denom = np.sqrt(dX**2 + current_jitter**2)
                    z = r / denom

                if spectrum_clip_sided == 'low':
                    new_flags = (z < -float(sigma_clip_spectrum))
                elif spectrum_clip_sided == 'high':
                    new_flags = (z > float(sigma_clip_spectrum))
                else:
                    new_flags = (np.abs(z) > float(sigma_clip_spectrum))

                valid_test = (~mask) & np.isfinite(z) & np.isfinite(denom) & (denom > 0)
                newly_flagged = new_flags & valid_test

                if newly_flagged.any():
                    mask[newly_flagged] = True
                    newly_flagged_this_iter = True

            # --- QU: polynomial baseline clipping on linear polarization amplitude P ---
            # Fits a polynomial to P = sqrt(Q²+U²) rather than Q and U individually,
            # which is more robust when high-RM wrapping makes per-parameter fitting unreliable.
            if do_qu_clip and all(k in data_dict for k in ('Q', 'U', 'dQ', 'dU')):
                Q_arr = np.asarray(data_dict['Q'], dtype=float)
                U_arr = np.asarray(data_dict['U'], dtype=float)
                dQ_arr = np.asarray(data_dict['dQ'], dtype=float)
                dU_arr = np.asarray(data_dict['dU'], dtype=float)

                P = np.sqrt(Q_arr**2 + U_arr**2)
                with np.errstate(divide='ignore', invalid='ignore'):
                    dP = np.where(P > 0,
                                  np.sqrt((Q_arr * dQ_arr)**2 + (U_arr * dU_arr)**2) / P,
                                  np.inf)

                fit_ok = (~mask) & np.isfinite(freq_hz) & np.isfinite(P) & np.isfinite(dP) & (dP > 0)

                if fit_ok.sum() >= max(spectrum_deg + 2, 10):
                    try:
                        freq_norm = (freq_hz - np.mean(freq_hz[fit_ok])) / np.std(freq_hz[fit_ok])
                        weights = 1.0 / dP[fit_ok]
                        coef = np.polyfit(freq_norm[fit_ok], P[fit_ok], deg=spectrum_deg, w=weights)
                        freq_mean_qu = np.mean(freq_hz[fit_ok])
                        freq_std_qu = np.std(freq_hz[fit_ok])
                        final_fits['QU'] = {'coef': coef, 'freq_mean': freq_mean_qu, 'freq_std': freq_std_qu}
                    except Exception:
                        coef = None

                    if coef is not None:
                        freq_norm_all = (freq_hz - freq_mean_qu) / freq_std_qu
                        P_hat = np.polyval(coef, freq_norm_all)

                        r = P - P_hat
                        with np.errstate(divide='ignore', invalid='ignore'):
                            if whiten:
                                r_finite = r[fit_ok & np.isfinite(r)]
                                r_mad = _mad_sigma(r_finite) if r_finite.size > 1 else 0.0
                                denom = r_mad if r_mad > 0 else dP
                            else:
                                denom = dP
                            z = r / denom

                        if spectrum_clip_sided == 'low':
                            new_flags = (z < -float(sigma_clip_spectrum))
                        elif spectrum_clip_sided == 'high':
                            new_flags = (z > float(sigma_clip_spectrum))
                        else:
                            new_flags = (np.abs(z) > float(sigma_clip_spectrum))

                        valid_test = (~mask) & np.isfinite(z) & np.isfinite(denom) & (denom > 0)
                        newly_flagged = new_flags & valid_test

                        if newly_flagged.any():
                            mask[newly_flagged] = True
                            newly_flagged_this_iter = True

            # Stop if no new flags in this iteration
            if not newly_flagged_this_iter:
                break

        flags_total = mask.sum() - flags_before
        if flags_total > 0:
            stokes_str = ', '.join(spectrum_stokes_list)
            qu_note = ' (QU: poly on amplitude)' if do_qu_clip else ''
            flag_counts['Spectral baseline clipping'] = {
                'count': flags_total,
                'threshold': f'{float(sigma_clip_spectrum):.1f}σ',
                'stokes': stokes_str,
                'model': f'poly(deg={spectrum_deg}){qu_note}',
                'jitter': spectrum_jitter,
                'sided': spectrum_clip_sided,
                'iterations': iterations_used,
                'fit': final_fits  # Polynomial fits shown in the flagging diagnostic plot
            }
            if config.verbose:
                whiten_str = 'whitened' if whiten else 'absolute'
                print(f"  - Spectral baseline clipping on {stokes_str} (threshold: {float(sigma_clip_spectrum):.1f}σ, "
                      f"residuals: {whiten_str}, deg: {spectrum_deg}, sided: {spectrum_clip_sided}, {iterations_used} iter): {flags_total} channels")
        else:
            if config.verbose:
                print(f"  - Spectral baseline clipping: 0 channels")
    else:
        if config.verbose:
            print(f"  - Spectral baseline clipping: Not applied (None)")

    # =========================================================================
    # Step 6: Sigma-clip Stokes V outliers (significance-based, iterative)
    # =========================================================================
    if config.sigma_clip_v is not None:
        if 'V' not in data_dict:
            if config.verbose:
                print(f"  - Stokes V clipping: Skipped (V not in data)")
        elif 'dV' not in data_dict:
            if config.verbose:
                print(f"  - Stokes V clipping: Skipped (dV errors not available)")
        else:
            flags_before = mask.sum()

            V = np.asarray(data_dict['V']).astype(float)
            dV = np.asarray(data_dict['dV']).astype(float)

            valid = (~mask) & np.isfinite(V) & np.isfinite(dV) & (dV > 0)

            if not valid.any():
                if config.verbose:
                    print(f"  - Stokes V clipping: 0 channels (no valid V/dV)")
            else:
                # Calculate threshold: auto or manual
                if config.sigma_clip_v == 'auto':
                    N_initial = int(valid.sum())
                    p_per_test = 1.0 / max(N_initial, 1)  # 1 expected false positive
                    threshold = stats.norm.ppf(1 - p_per_test / 2)

                    if config.verbose:
                        print(f"  - Stokes V auto threshold:")
                        print(f"    → N valid channels: {N_initial}")
                        print(f"    → Per-channel p-value: {p_per_test:.4f} (1/{N_initial})")
                        print(f"    → Two-tailed threshold: {threshold:.2f}σ")
                        print(f"    → Expected false positives: 1.0")
                else:
                    threshold = float(config.sigma_clip_v)

                iterations_used = 0

                for iteration in range(int(getattr(config, 'max_iter', 0))):
                    iterations_used = iteration + 1

                    good_idx = (~mask) & np.isfinite(V) & np.isfinite(dV) & (dV > 0)
                    if good_idx.sum() == 0:
                        break

                    V_good = V[good_idx]

                    # Choose reference (iteratively updated median)
                    if config.clip_v_against == 'zero':
                        ref_v = 0.0
                    else:  # 'median'
                        ref_v = np.median(V_good)

                    # Significance test: |(V - ref) / σ_V| > threshold
                    with np.errstate(divide='ignore', invalid='ignore'):
                        significance = np.abs(V - ref_v) / dV

                    new_flags = (significance > threshold)
                    newly_flagged = new_flags & good_idx & np.isfinite(significance)

                    if not newly_flagged.any():
                        break

                    mask[newly_flagged] = True

                flags_total = mask.sum() - flags_before
                if flags_total > 0:
                    flag_counts['Stokes V clipping'] = {
                        'count': flags_total,
                        'threshold': f'{threshold:.2f}σ' if config.sigma_clip_v == 'auto' else f'{threshold:.1f}σ',
                        'reference': config.clip_v_against,
                        'iterations': iterations_used
                    }
                    if config.verbose:
                        print(f"  - Stokes V clipping (threshold: {threshold:.2f}σ, "
                              f"ref: {config.clip_v_against}, {iterations_used} iter): {flags_total} channels")
                else:
                    if config.verbose:
                        print(f"  - Stokes V clipping: 0 channels")
    else:
        if config.verbose:
            print(f"  - Stokes V clipping: Not applied (None)")

    # =========================================================================
    # Compile results
    # =========================================================================
    kept_indices = np.where(~mask)[0]
    n_flagged = mask.sum()
    n_kept = len(kept_indices)

    if config.verbose:
        print(f"  Total flagged: {n_flagged}/{n} ({100*n_flagged/n:.1f}%)")
        print(f"  Total kept: {n_kept}/{n} ({100*n_kept/n:.1f}%)")

    # Build explicit flagged regions list for plot highlighting
    # Only include deterministic frequency ranges, not individual outliers
    flagged_regions = None
    if config.freq_ranges is not None:
        flagged_regions = []

        # Handle single string or list of strings
        if isinstance(config.freq_ranges, str):
            ranges_list = [config.freq_ranges]
        else:
            ranges_list = list(config.freq_ranges)

        for freq_range in ranges_list:
            if '~' in freq_range:
                try:
                    freq_min_str, freq_max_str = freq_range.split('~')
                    freq_min_ghz = float(freq_min_str.strip())
                    freq_max_ghz = float(freq_max_str.strip())

                    # Convert to Hz for plot_flagging_diagnostic
                    freq_min_hz = freq_min_ghz * 1e9
                    freq_max_hz = freq_max_ghz * 1e9

                    flagged_regions.append({
                        'freq_range': (freq_min_hz, freq_max_hz),
                        'reason': f'RFI band {freq_min_ghz}-{freq_max_ghz} GHz'
                    })
                except ValueError:
                    # Skip unparseable ranges
                    continue

    # Extract spectral fit if it was performed
    spectral_fit = None
    if 'Spectral baseline clipping' in flag_counts:
        spectral_fit = flag_counts['Spectral baseline clipping'].get('fit', None)

    flagging_info = {
        'mask': mask,
        'kept_indices': kept_indices,
        'flag_counts': flag_counts,
        'raw_data': {k: np.asarray(v).copy() for k, v in data_dict.items()},
        'n_total': n,
        'n_flagged': n_flagged,
        'n_kept': n_kept,
        'flagged_regions': flagged_regions,  # For plot_flagging_diagnostic highlighting
        'spectral_fit': spectral_fit  # Polynomial fit for plotting on diagnostic
    }

    return flagging_info


# =============================================================================
# LOADING
# =============================================================================

class DataLoader:
    """
    Load polarization data and prepare it for fitting.

    Three modes:
    - load_physical_with_fit: physical units, fit Stokes I, divide by the fit
    - load_physical_direct: physical units, divide by the measured I per channel (no fit)
    - load_fractional: already fractional (I = 1)
    """

    @staticmethod
    def load_physical_with_fit(data_source, I_model='power-law', poly_degree=3, central_freq=None,
                               columns=None, flagging: FlaggingConfig = None, load_stokes_v=False):
        """
        Load data in physical units, flag it, fit Stokes I and divide by the fit.

        q = Q / I_fit with σ_q = σ_Q / I_fit (and likewise u). The error on the
        I model isn't added per channel: it comes from a few fit parameters, so
        it's one error shared by all channels (an overall scale / tilt of q and
        u), not independent channel noise.

        Args:
            data_source: A QU text file, or a tuple of arrays (x, I, Q, U, dI,
                dQ, dU) or (x, I, Q, U, V, dI, dQ, dU, dV), where x is frequency
                (Hz) or λ² (m²), detected automatically
            I_model: 'power-law' or 'polynomial'
            poly_degree: Polynomial degree (I_model='polynomial')
            central_freq: Reference frequency (GHz) of the I power law (see IFitter)
            columns: File column indices; default freq, I, Q, U, dI, dQ, dU
                (0-6), or freq, I, Q, U, V, dI, dQ, dU, dV with load_stokes_v
            flagging: FlaggingConfig; None -> no flagging
            load_stokes_v: Also read Stokes V (used by the V flagging step)

        Returns:
            (PolarizationData, IFitter), plus flagging_info (see flag_channels)
            when flagging is used. The PolarizationData holds fractional q, u
            and the measured I.
        """
        # Load from a file, or take the arrays directly
        if isinstance(data_source, (str, Path)):
            if columns is None:
                if load_stokes_v:
                    columns = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)  # freq, I, Q, U, V, dI, dQ, dU, dV
                else:
                    columns = (0, 1, 2, 3, 4, 5, 6)  # freq, I, Q, U, dI, dQ, dU

            data = np.loadtxt(data_source)
            freq_or_lambda = data[:, columns[0]]
            I = data[:, columns[1]]
            Q = data[:, columns[2]]
            U = data[:, columns[3]]

            if load_stokes_v and len(columns) >= 9:
                V = data[:, columns[4]]
                dI = data[:, columns[5]]
                dQ = data[:, columns[6]]
                dU = data[:, columns[7]]
                dV = data[:, columns[8]] if len(columns) >= 9 else None
            else:
                V = None
                dV = None
                dI = data[:, columns[4]]
                dQ = data[:, columns[5]]
                dU = data[:, columns[6]]

        elif isinstance(data_source, tuple):
            if len(data_source) == 7:
                freq_or_lambda, I, Q, U, dI, dQ, dU = data_source
                V = None
                dV = None
            elif len(data_source) == 9:
                freq_or_lambda, I, Q, U, V, dI, dQ, dU, dV = data_source
            else:
                raise ValueError("Direct data must be tuple of 7 or 9 arrays")
        else:
            raise TypeError("data_source must be filename (str/Path) or tuple of arrays")

        # First column: frequency (Hz, ~1e8-1e10) or λ² (m², ~0.01-0.1)
        if np.median(freq_or_lambda) > 1e6:
            # Frequency in Hz
            freq_hz = freq_or_lambda
            lambda_sq = (C_LIGHT / freq_or_lambda)**2
        else:
            # Already λ² in m²
            lambda_sq = freq_or_lambda
            freq_hz = C_LIGHT / np.sqrt(lambda_sq)

        # =================================================================
        # Flagging (optional)
        # =================================================================
        flagging_info = None
        if flagging is not None:
            # Data dict for flagging
            data_dict = {
                'freq': freq_hz,
                'I': I,
                'Q': Q,
                'U': U,
                'dI': dI,
                'dQ': dQ,
                'dU': dU
            }

            if V is not None:
                data_dict['V'] = V
                if dV is not None:
                    data_dict['dV'] = dV

            # Apply the flagging
            flagging_info = flag_channels(data_dict, flagging)

            # Keep the unflagged channels
            kept_idx = flagging_info['kept_indices']
            freq_hz = freq_hz[kept_idx]
            lambda_sq = lambda_sq[kept_idx]
            I = I[kept_idx]
            Q = Q[kept_idx]
            U = U[kept_idx]
            dI = dI[kept_idx]
            dQ = dQ[kept_idx]
            dU = dU[kept_idx]

            if V is not None:
                V = V[kept_idx]
                if dV is not None:
                    dV = dV[kept_idx]

        # Fit Stokes I to the kept channels
        fitter = IFitter(model=I_model, poly_degree=poly_degree, central_freq=central_freq)
        I_fit, I_fit_err = fitter.fit(lambda_sq, I, dI)

        # Convert to fractional
        q = Q / I_fit
        u = U / I_fit

        # σ_q = σ_Q / I_fit: the I-model error is shared by all channels, so adding it
        # in quadrature per channel would mis-weight bright channels (see docstring)
        dq = dQ / I_fit
        du = dU / I_fit

        pol_data = PolarizationData(
            lambda_sq=lambda_sq,
            Q=q,
            U=u,
            Q_err=dq,
            U_err=du,
            I=I,
            I_err=dI
        )

        # Print a summary
        if isinstance(data_source, (str, Path)):
            print(f"\nLoaded data from {data_source}")
        else:
            print(f"\nLoaded data from direct arrays")
        print(f"  Mode: Physical → Fitted I → Fractional")
        print(f"  I model: {fitter}")
        print(f"  Channels: {len(lambda_sq)}")
        print(f"  λ² range: [{lambda_sq.min():.6f}, {lambda_sq.max():.6f}] m²")

        if flagging_info is not None:
            return pol_data, fitter, flagging_info
        else:
            return pol_data, fitter

    @staticmethod
    def load_physical_direct(filename, columns=None, flagging: FlaggingConfig = None, load_stokes_v=False):
        """
        Load data in physical units, flag it and divide by the measured Stokes I (no I fit).

        q = Q / I per channel, with σ_q² = (σ_Q / I)² + (Q σ_I / I²)² (likewise u).

        Args:
            filename: QU text file
            columns: File column indices; default freq, I, Q, U, dI, dQ, dU
                (0-6), or freq, I, Q, U, V, dI, dQ, dU, dV with load_stokes_v
            flagging: FlaggingConfig; None -> no flagging
            load_stokes_v: Also read Stokes V (used by the V flagging step)

        Returns:
            PolarizationData, or (PolarizationData, flagging_info) when
            flagging is used
        """
        if columns is None:
            if load_stokes_v:
                columns = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)  # freq, I, Q, U, V, dI, dQ, dU, dV
            else:
                columns = (0, 1, 2, 3, 4, 5, 6)  # freq, I, Q, U, dI, dQ, dU

        # Load the data
        data = np.loadtxt(filename)
        freq_hz = data[:, columns[0]]
        I = data[:, columns[1]]
        Q = data[:, columns[2]]
        U = data[:, columns[3]]

        if load_stokes_v and len(columns) >= 9:
            V = data[:, columns[4]]
            dI = data[:, columns[5]]
            dQ = data[:, columns[6]]
            dU = data[:, columns[7]]
            dV = data[:, columns[8]] if len(columns) >= 9 else None
        else:
            V = None
            dV = None
            dI = data[:, columns[4]]
            dQ = data[:, columns[5]]
            dU = data[:, columns[6]]

        # Frequency -> λ²
        lambda_sq = (C_LIGHT / freq_hz)**2

        # =================================================================
        # Flagging (optional)
        # =================================================================
        flagging_info = None
        if flagging is not None:
            # Data dict for flagging
            data_dict = {
                'freq': freq_hz,
                'I': I,
                'Q': Q,
                'U': U,
                'dI': dI,
                'dQ': dQ,
                'dU': dU
            }

            if V is not None:
                data_dict['V'] = V
                if dV is not None:
                    data_dict['dV'] = dV

            # Apply the flagging
            flagging_info = flag_channels(data_dict, flagging)

            # Keep the unflagged channels
            kept_idx = flagging_info['kept_indices']
            freq_hz = freq_hz[kept_idx]
            lambda_sq = lambda_sq[kept_idx]
            I = I[kept_idx]
            Q = Q[kept_idx]
            U = U[kept_idx]
            dI = dI[kept_idx]
            dQ = dQ[kept_idx]
            dU = dU[kept_idx]

            if V is not None:
                V = V[kept_idx]
                if dV is not None:
                    dV = dV[kept_idx]

        # Convert to fractional with the measured I
        q = Q / I
        u = U / I

        # Error propagation: σ_q² = (σ_Q / I)² + (Q σ_I / I²)²
        dq = np.sqrt((dQ / I)**2 + (Q * dI / I**2)**2)
        du = np.sqrt((dU / I)**2 + (U * dI / I**2)**2)

        pol_data = PolarizationData(
            lambda_sq=lambda_sq,
            Q=q,
            U=u,
            Q_err=dq,
            U_err=du,
            I=I,
            I_err=dI
        )

        # Print a summary
        print(f"\nLoaded data from {filename}")
        print(f"  Mode: Physical → Direct Fractional")
        print(f"  Channels: {len(lambda_sq)}")
        print(f"  λ² range: [{lambda_sq.min():.6f}, {lambda_sq.max():.6f}] m²")

        if flagging_info is not None:
            return pol_data, flagging_info
        else:
            return pol_data

    @staticmethod
    def load_fractional(filename, columns=None, flagging: FlaggingConfig = None, load_stokes_v=False):
        """
        Load data that are already fractional (I = 1), and flag it.

        Args:
            filename: Text file of fractional data
            columns: File column indices; default freq, q, u, dq, du (0-4), or
                freq, q, u, v, dq, du, dv (0-6) with load_stokes_v
            flagging: FlaggingConfig; None -> no flagging
            load_stokes_v: Also read Stokes v (used by the V flagging step)

        Returns:
            PolarizationData, or (PolarizationData, flagging_info) when
            flagging is used
        """
        if columns is None:
            if load_stokes_v:
                columns = (0, 1, 2, 3, 4, 5, 6)  # freq, q, u, v, dq, du, dv
            else:
                columns = (0, 1, 2, 3, 4)  # freq, q, u, dq, du

        # Load the data
        data = np.loadtxt(filename)
        freq_hz = data[:, columns[0]]
        q = data[:, columns[1]]
        u = data[:, columns[2]]

        if load_stokes_v and len(columns) >= 7:
            v = data[:, columns[3]]
            dq = data[:, columns[4]]
            du = data[:, columns[5]]
            dv = data[:, columns[6]]
        else:
            v = None
            dv = None
            dq = data[:, columns[3]]
            du = data[:, columns[4]]

        # Frequency -> λ²
        lambda_sq = (C_LIGHT / freq_hz)**2

        # =================================================================
        # Flagging (optional), with I = 1 exactly (so Q = q, dI = 0, ...)
        # =================================================================
        flagging_info = None
        if flagging is not None:
            # I = 1 with no error, for the flagging steps that use I
            I = np.ones_like(q)
            dI = np.zeros_like(q)

            Q = q * I
            U = u * I
            dQ = dq * I
            dU = du * I

            # Data dict for flagging
            data_dict = {
                'freq': freq_hz,
                'I': I,
                'Q': Q,
                'U': U,
                'dI': dI,
                'dQ': dQ,
                'dU': dU
            }

            if v is not None:
                V = v * I
                data_dict['V'] = V
                if dv is not None:
                    dV = dv * I
                    data_dict['dV'] = dV

            # Apply the flagging
            flagging_info = flag_channels(data_dict, flagging)

            # Keep the unflagged channels
            kept_idx = flagging_info['kept_indices']
            freq_hz = freq_hz[kept_idx]
            lambda_sq = lambda_sq[kept_idx]
            q = q[kept_idx]
            u = u[kept_idx]
            dq = dq[kept_idx]
            du = du[kept_idx]

            if v is not None:
                v = v[kept_idx]
                if dv is not None:
                    dv = dv[kept_idx]

        pol_data = PolarizationData(
            lambda_sq=lambda_sq,
            Q=q,
            U=u,
            Q_err=dq,
            U_err=du
        )

        # Print a summary
        print(f"\nLoaded data from {filename}")
        print(f"  Mode: Already Fractional (I=1)")
        print(f"  Channels: {len(lambda_sq)}")
        print(f"  λ² range: [{lambda_sq.min():.6f}, {lambda_sq.max():.6f}] m²")

        if flagging_info is not None:
            return pol_data, flagging_info
        else:
            return pol_data


# =============================================================================
# SAVING AND VALIDATION
# =============================================================================

def save_polarization_data(data: PolarizationData, filename, output_dir=None, include_I=True):
    """
    Save polarization data to a text file.

    Columns are freq (Hz), I, Q, U, dI, dQ, dU when include_I is set and the
    data have I, otherwise freq (Hz), Q, U, dQ, dU. Q and U are saved as they
    are held (fractional for every loading mode).

    Args:
        data: PolarizationData to save
        filename: Output file name (e.g. 'data.txt')
        output_dir: Output directory; None -> current directory
        include_I: Include the I and dI columns (when data.I is set)
    """
    if output_dir is None:
        output_dir = Path.cwd()
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    freq_hz = C_LIGHT / np.sqrt(data.lambda_sq)

    if include_I and data.I is not None:
        output = np.column_stack([freq_hz, data.I, data.Q, data.U,
                                  data.I_err, data.Q_err, data.U_err])
    else:
        output = np.column_stack([freq_hz, data.Q, data.U, data.Q_err, data.U_err])

    filepath = output_dir / filename
    np.savetxt(filepath, output, fmt='%.10e')
    print(f"Saved data: {filepath}")


def save_flagged_data(flagging_info, filename, output_dir=None):
    """
    Save the kept (unflagged) channels to a text file, with a flagging summary header.

    The file can be loaded directly in later runs to skip re-flagging. The '#'
    header lists the channel counts, the flagging steps applied and the
    columns: freq (Hz), I, Q, U, dI, dQ, dU, or freq (Hz), I, Q, U, V, dI, dQ,
    dU, dV when the data have V.

    Args:
        flagging_info: Dict from flag_channels
        filename: Output file name (e.g. 'data_flagged.txt')
        output_dir: Output directory; None -> current directory
    """
    if output_dir is None:
        output_dir = Path.cwd()
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract the data
    raw_data = flagging_info['raw_data']
    kept_idx = flagging_info['kept_indices']
    n_total = flagging_info['n_total']
    n_flagged = flagging_info['n_flagged']
    n_kept = flagging_info['n_kept']
    flag_counts = flagging_info['flag_counts']

    # Header with the flagging information
    header_lines = []
    header_lines.append("="*70)
    header_lines.append("FLAGGED DATA - KEPT CHANNELS ONLY")
    header_lines.append("="*70)
    header_lines.append("")
    header_lines.append("FLAGGING SUMMARY:")
    header_lines.append(f"  Total channels: {n_total}")
    header_lines.append(f"  Flagged: {n_flagged} ({100*n_flagged/n_total:.1f}%)")
    header_lines.append(f"  Kept: {n_kept} ({100*n_kept/n_total:.1f}%)")
    header_lines.append("")

    if flag_counts:
        header_lines.append("FLAGGING CRITERIA APPLIED:")
        for criterion, info in flag_counts.items():
            count = info['count']
            header_lines.append(f"  - {criterion}: {count} channels")

            # Step-specific details
            if criterion == 'Stokes I clipping':
                header_lines.append(f"      Specification: {info['spec']}")
            elif criterion == 'Frequency ranges':
                header_lines.append(f"      Ranges: {info['ranges']}")
            elif criterion == 'Error outliers':
                header_lines.append(f"      Threshold: {info['threshold']}")
                header_lines.append(f"      Iterations: {info['iterations']}")
            elif criterion == 'Stokes V clipping':
                header_lines.append(f"      Threshold: {info['threshold']}")
                header_lines.append(f"      Reference: {info['reference']}")
                header_lines.append(f"      Iterations: {info['iterations']}")
        header_lines.append("")
    else:
        header_lines.append("FLAGGING CRITERIA APPLIED: None")
        header_lines.append("")

    # Column format from the raw_data keys
    has_V = 'V' in raw_data
    if has_V:
        header_lines.append("COLUMN FORMAT: freq(Hz) I Q U V dI dQ dU dV")
        columns_to_save = ['freq', 'I', 'Q', 'U', 'V', 'dI', 'dQ', 'dU', 'dV']
    else:
        header_lines.append("COLUMN FORMAT: freq(Hz) I Q U dI dQ dU")
        columns_to_save = ['freq', 'I', 'Q', 'U', 'dI', 'dQ', 'dU']

    header_lines.append("="*70)
    header = "\n".join(header_lines)

    # Kept channels of each column
    data_arrays = []
    for col in columns_to_save:
        if col in raw_data:
            data_arrays.append(np.asarray(raw_data[col])[kept_idx])
        else:
            if col == 'V' or col == 'dV':
                continue  # V columns are optional
            else:
                raise KeyError(f"Required column '{col}' not in raw_data")

    # Stack and save
    output = np.column_stack(data_arrays)
    filepath = output_dir / filename
    np.savetxt(filepath, output, header=header, fmt='%.10e')

    print(f"Saved flagged data: {filepath}")
    print(f"  Kept {n_kept}/{n_total} channels ({100*n_kept/n_total:.1f}%)")


def validate_data(data: PolarizationData):
    """
    Check the data are fit for fitting.

    Raises if any λ², Q, U or error is NaN / Inf or an error is ≤ 0; warns
    (without raising) if any channel has p > 1.5.

    Args:
        data: PolarizationData

    Returns:
        True if the data pass

    Raises:
        ValueError: On non-finite values or non-positive errors
    """
    # Check for NaN / Inf
    for name, arr in [('lambda_sq', data.lambda_sq), ('Q', data.Q), ('U', data.U),
                      ('Q_err', data.Q_err), ('U_err', data.U_err)]:
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values")

    # Check the errors are positive
    if np.any(data.Q_err <= 0):
        raise ValueError("Q_err must be positive")
    if np.any(data.U_err <= 0):
        raise ValueError("U_err must be positive")

    # p > 1 is possible from noise alone, so only warn well above it
    p = data.p
    if np.any(p > 1.5):
        n_bad = np.sum(p > 1.5)
        print(f"Warning: {n_bad} channels have p > 1.5 (possibly noisy)")

    return True
