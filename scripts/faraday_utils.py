"""
faraday_utils: Faraday model components and spectral utilities.

The phenomenological components fitted to P(λ²) = Q + iU: Faraday-thin screens
(ThinComponent), thin screens with a power-law p(ν) (ThinPowerLawComponent) and
super-Gaussian Faraday-thick screens (ThickComponent; Anderson et al. 2016),
summed in a CompositeModel. Also RM synthesis, the RMTF, polarization
quantities, and the spinifex ionospheric RM loader.

Conventions:
- Complex polarization P = Q + iU = p I exp(2iψ)
- Faraday depth φ in rad/m², wavelength squared λ² in m², angles in radians
"""

import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from astropy.time import Time
from scipy.special import gamma

from source_config import THICK_NSIG_FIT, THICK_NPHI_FIT, RMSYNTH_SUPER_RESOLUTION

if TYPE_CHECKING:   # lets editors resolve the PolarizationData hint (a real import would be circular)
    from faraday_data import PolarizationData

C_LIGHT = 299792458.0  # speed of light, m/s

try:
    import numba
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    warnings.warn("numba not available - computation will be slower", RuntimeWarning)


# =============================================================================
# MEERKAT BANDS
# =============================================================================

MEERKAT_BAND_GHZ = {   # band: (lower edge, upper edge), GHz
    'UHF': (0.544, 1.088), 'L': (0.856, 1.712),
    'S0': (1.75, 2.625), 'S1': (1.96875, 2.84375), 'S2': (2.1875, 3.0625),
    'S3': (2.40625, 3.28125), 'S4': (2.625, 3.5),
}


def meerkat_channels_ghz(bands, n_chan):
    """Channel centres (GHz) of MeerKAT bands, n_chan equal channels per band, sorted. Channels inside a
    band earlier in the list are dropped, so overlaps (UHF/L, S0-S4) count once."""
    freqs = []
    for i, band in enumerate(bands):
        lo, hi = MEERKAT_BAND_GHZ[band]
        f = lo + (hi - lo) / n_chan * (np.arange(n_chan) + 0.5)
        for lo_prev, hi_prev in (MEERKAT_BAND_GHZ[b] for b in bands[:i]):
            f = f[(f < lo_prev) | (f > hi_prev)]
        freqs.append(f)
    return np.sort(np.concatenate(freqs))


# =============================================================================
# EPOCH AND IONOSPHERE
# =============================================================================

def read_epoch_isot(data_file):
    """
    Read the epoch from the 'Date (ISO):' line of a QU text file's '#' header.

    Args:
        data_file: Path to the QU text file

    Returns:
        The ISO date string, e.g. '2024-02-04T12:00:00.000'
    """
    with open(data_file) as fh:
        for line in fh:
            if not line.startswith('#'):
                break
            m = re.search(r'Date \(ISO\):\s*(\S+)', line)
            if m:
                return m.group(1)
    raise ValueError(f"No 'Date (ISO):' found in the header of {data_file}")


def load_iono_rm(iono_loc, source_name, data_file, half_window_min):
    """
    Mean spinifex ionospheric RM for the source around the epoch of a QU text file.

    Rows are matched on their first column (case-insensitive substring of
    source_name), and their last three columns must be (Time_MJD, iono_rm,
    iono_err). Rows repeated across files (same source and time, to 1 s) are
    counted once.

    Args:
        iono_loc: A spinifex file, or a directory whose *.txt files are all
            searched (so your own spinifex files are used as well as
            run_spinifex.py's)
        source_name: Source name to match
        data_file: QU text file whose header epoch is used
        half_window_min: Average rows within ± this many minutes of the epoch

    Returns:
        (mean iono RM, mean iono RM error), rad/m²
    """
    epoch_mjd = Time(read_epoch_isot(data_file), format='isot', scale='utc').mjd
    half_window_days = half_window_min / 1440.0

    iono_path = Path(iono_loc)
    iono_files = sorted(iono_path.glob('*.txt')) if iono_path.is_dir() else [iono_path]
    source_lower = source_name.lower()

    rows = {}   # (source, time in s) -> (rm, err); a dict so that duplicates are skipped
    for f in iono_files:
        with open(f) as fh:
            for line in fh:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.split()
                if source_lower not in parts[0].lower():
                    continue
                try:
                    mjd, rm, err = (float(p) for p in parts[-3:])
                except ValueError:
                    continue
                if abs(mjd - epoch_mjd) <= half_window_days:
                    rows.setdefault((parts[0], round(mjd * 86400.0)), (rm, err))

    if not rows:
        raise ValueError(
            f"No ionospheric RM found for source matching '{source_name}' within "
            f"±{half_window_min} min of {read_epoch_isot(data_file)} in {iono_path}"
        )
    print(f"Iono RM: averaging {len(rows)} spinifex rows within ±{half_window_min} min "
          f"of epoch (MJD {epoch_mjd:.4f}) from {len(iono_files)} file(s)")

    rms, errs = np.array(list(rows.values())).T
    return float(np.mean(rms)), float(np.mean(errs))


# =============================================================================
# MODEL COMPONENTS
# =============================================================================

def cartesian_to_polar(a, b):
    """
    Convert Cartesian (a, b) to polar (p0, psi_0).

    Args:
        a: Q part of the intrinsic polarization
        b: U part of the intrinsic polarization

    Returns:
        (p0, psi_0): polarization amplitude and intrinsic angle (rad)
    """
    p0 = np.sqrt(a**2 + b**2)
    psi_0 = 0.5 * np.arctan2(b, a)
    return p0, psi_0


def polar_to_cartesian(p0, psi_0):
    """
    Convert polar (p0, psi_0) to Cartesian (a, b), the inverse of cartesian_to_polar.

    Args:
        p0: Polarization amplitude
        psi_0: Intrinsic polarization angle (rad)

    Returns:
        (a, b): Q and U parts of the intrinsic polarization
    """
    a = p0 * np.cos(2 * psi_0)
    b = p0 * np.sin(2 * psi_0)
    return a, b


class ThinComponent:
    """
    Faraday-thin component: a delta function in Faraday depth.

    A single Faraday depth with no internal depolarization:
    P(λ²) = (a + ib) exp(2i φ_rm λ²).

    Args:
        a: Q part of the intrinsic polarization
        b: U part of the intrinsic polarization
        phi_rm: Rotation measure (rad/m²)
        name: Optional label, e.g. 'S1' or 'ISM'
    """

    def __init__(self, a, b, phi_rm, name=None):
        self.a = a
        self.b = b
        self.phi_rm = phi_rm
        self.name = name

    def compute_fdf(self, phi_grid):
        """
        Faraday dispersion function on a Faraday depth grid.

        A delta function at phi_rm: the full amplitude a + ib at the nearest
        grid point, zero elsewhere.

        Args:
            phi_grid: Faraday depth grid (rad/m²)

        Returns:
            Complex FDF on phi_grid
        """
        # Delta function on the discrete grid
        fdf = np.zeros(len(phi_grid), dtype=complex)

        # Find the nearest grid point to phi_rm
        idx = np.argmin(np.abs(phi_grid - self.phi_rm))

        # Place the amplitude at the nearest grid point (no scaling)
        fdf[idx] = self.a + 1j * self.b
        return fdf

    def compute_polarization(self, lambda_sq):
        """
        Complex polarization P(λ²) = Q + iU = (a + ib) exp(2i φ_rm λ²).

        Args:
            lambda_sq: Wavelength squared (m²)

        Returns:
            Complex P(λ²)
        """
        return (self.a + 1j * self.b) * np.exp(2j * self.phi_rm * lambda_sq)

    def compute_frame_rotation(self, lambda_sq_ref):
        """
        Faraday rotation to the reference band, R = exp(2i φ_rm λ²_ref).

        The amplitude sampled in the reference frame is A_ref = A R. Since
        |R| = 1 this only shifts ψ₀ (decorrelating it from φ_rm); p₀ and its
        prior are unchanged.

        Args:
            lambda_sq_ref: Reference wavelength squared (m²)

        Returns:
            Complex R
        """
        return np.exp(2j * self.phi_rm * lambda_sq_ref)

    def __repr__(self):
        name_str = f"'{self.name}'" if self.name else "unnamed"
        p0, psi_0 = cartesian_to_polar(self.a, self.b)
        return f"ThinComponent({name_str}: a={self.a:.4f}, b={self.b:.4f}, RM={self.phi_rm:.1f} rad/m² | p₀={p0:.4f}, ψ₀={psi_0:.3f} rad)"


class ThinPowerLawComponent:
    """
    Faraday-thin component with a power-law fractional polarization spectrum.

    A single Faraday depth whose fractional polarization varies as p(ν) ∝ ν^β:
        P(ν)  = (a + ib) (ν/ν₀)^β exp(2i φ_rm (c/ν)²)
        P(λ²) = (a + ib) (λ²/λ²₀)^(-β/2) exp(2i φ_rm λ²)
    There is no analytic FDF, so compute_fdf integrates numerically.

    Unlike ThinComponent, (a, b) and p0 = √(a² + b²) are the polarization at the
    reference λ²₀ (ν₀), not at λ² = 0, where the power law diverges (β < 0) or
    vanishes (β > 0). If lambda_sq_0 isn't given here it must be set before
    compute_polarization() or compute_fdf() is called; FitSetup sets it to the
    fit's reference λ².

    Args:
        a: Q part of the polarization at λ²₀
        b: U part of the polarization at λ²₀
        phi_rm: Rotation measure (rad/m²)
        beta: Spectral index of the fractional polarization, p(ν) ∝ ν^β
            (typically -2 to +2)
        lambda_sq_0: Reference wavelength squared (m²)
        name: Optional label, e.g. 'P1' or 'Jet'
    """

    def __init__(self, a, b, phi_rm, beta, lambda_sq_0=None, name=None):
        self.a = a
        self.b = b
        self.phi_rm = phi_rm
        self.beta = beta
        self.lambda_sq_0 = lambda_sq_0
        self.name = name

    def compute_fdf(self, phi_grid, lambda_sq_min=None, lambda_sq_max=None, n_lambda_sq=2000):
        """
        Faraday dispersion function on a Faraday depth grid, by numerical integration.

        F(φ) = ∫ P(λ²) exp(-2iφλ²) dλ², integrated over a dense λ² grid
        (0.1-3 GHz unless lambda_sq_min / lambda_sq_max are given).

        Args:
            phi_grid: Faraday depth grid (rad/m²)
            lambda_sq_min: Lower λ² limit of the integral (m²)
            lambda_sq_max: Upper λ² limit of the integral (m²)
            n_lambda_sq: Number of λ² points in the integral

        Returns:
            Complex FDF on phi_grid

        Raises:
            ValueError: If lambda_sq_0 has not been set
        """
        if self.lambda_sq_0 is None:
            raise ValueError(
                "lambda_sq_0 must be set before computing FDF. "
                "Set via component.lambda_sq_0 = value or provide during initialization."
            )

        # Default integration range: 0.1-3 GHz (covers most radio observations)
        if lambda_sq_min is None:
            freq_max = 3e9  # Hz
            lambda_sq_min = (C_LIGHT / freq_max)**2
        if lambda_sq_max is None:
            freq_min = 0.1e9  # Hz
            lambda_sq_max = (C_LIGHT / freq_min)**2

        # Dense λ² grid for the numerical integration
        lambda_sq_grid = np.linspace(lambda_sq_min, lambda_sq_max, n_lambda_sq)

        # Polarization on this grid
        P_lsq = self.compute_polarization(lambda_sq_grid)

        # Inverse Fourier transform to the FDF: F(φ) = ∫ P(λ²) exp(-2iφλ²) dλ²
        # (numba, parallel when available)
        fdf = inverse_transform_fdf_numba(P_lsq, lambda_sq_grid, phi_grid)
        return fdf

    def compute_polarization(self, lambda_sq):
        """
        Complex polarization P(λ²) = (a + ib) (λ²/λ²₀)^(-β/2) exp(2i φ_rm λ²).

        The exponent is -β/2 because λ² ∝ 1/ν², so p(ν) ∝ ν^β becomes
        p(λ²) ∝ (λ²)^(-β/2).

        Args:
            lambda_sq: Wavelength squared (m²)

        Returns:
            Complex P(λ²)

        Raises:
            ValueError: If lambda_sq_0 has not been set
        """
        if self.lambda_sq_0 is None:
            raise ValueError(
                "lambda_sq_0 must be set before computing polarization. "
                "Set via component.lambda_sq_0 = value or provide during initialization."
            )

        # Power-law spectral dependence: (λ²/λ²₀)^(-β/2)
        spectral_factor = (lambda_sq / self.lambda_sq_0)**(-self.beta / 2.0)

        # Full polarization with Faraday rotation
        return (self.a + 1j * self.b) * spectral_factor * np.exp(2j * self.phi_rm * lambda_sq)

    def compute_frame_rotation(self, lambda_sq_ref):
        """
        Faraday rotation to the reference band, R = exp(2i φ_rm λ²_ref).

        The amplitude sampled in the reference frame is A_ref = A R, where A is
        the amplitude at λ²₀. Since |R| = 1 only ψ₀ shifts; p₀ and its prior stay
        at λ²₀ for any λ²₀, with no β-dependent rescaling.

        Args:
            lambda_sq_ref: Reference wavelength squared (m²)

        Returns:
            Complex R
        """
        return np.exp(2j * self.phi_rm * lambda_sq_ref)

    def __repr__(self):
        name_str = f"'{self.name}'" if self.name else "unnamed"
        p0, psi_0 = cartesian_to_polar(self.a, self.b)
        if self.lambda_sq_0 is not None:
            lambda_sq_0_str = f"{self.lambda_sq_0:.6f} m²"
            nu_0_hz = C_LIGHT / np.sqrt(self.lambda_sq_0)   # ν₀ = c / √λ²₀
            nu_0_ghz = nu_0_hz / 1e9
            nu_0_str = f"{nu_0_ghz:.3f} GHz"
        else:
            lambda_sq_0_str = "not set"
            nu_0_str = "not set"
        return (f"ThinPowerLawComponent({name_str}: a={self.a:.4f}, b={self.b:.4f}, "
                f"RM={self.phi_rm:.1f} rad/m², β={self.beta:.2f}, λ²₀={lambda_sq_0_str}, ν₀={nu_0_str} | "
                f"p₀={p0:.4f}, ψ₀={psi_0:.3f} rad)")


class ThickComponent:
    """
    Faraday-thick component: a super-Gaussian in Faraday depth (Anderson et al. 2016).

    Emission with internal Faraday dispersion. The shape parameter N covers a
    range of depolarization scenarios:
    - N = 2: Burn foreground screen (turbulent cells), a Gaussian
    - N >> 2: Burn slab (mixed emission and rotation), a top hat
    - In between: RM gradients and more complex structure

    Args:
        a: Q part of the intrinsic polarization
        b: U part of the intrinsic polarization
        phi_peak: Central Faraday depth (rad/m²)
        sigma_phi: Faraday dispersion width (rad/m²)
        N: Shape parameter (N = 2 is Gaussian)
        name: Optional label, e.g. 'T1' or 'Halo'
    """

    def __init__(self, a, b, phi_peak, sigma_phi, N, name=None):
        # Validate the N parameter
        if N <= 0:
            raise ValueError(f"Shape parameter N must be positive, got N={N}")

        # Warn for unusually large N values
        if N > 50:
            warnings.warn(
                f"ThickComponent initialized with N={N:.1f} (>50). "
                f"Such large N values produce very sharp box-like profiles and approach "
                f"numerical overflow regions. While our log-space implementation handles "
                f"this stably, N>50 is unneeded. Anderson et al. (2016) typically "
                f"uses N=2 (Gaussian) to N~30 (sharp slab).",
                UserWarning,
                stacklevel=2
            )

        self.a = a
        self.b = b
        self.phi_peak = phi_peak
        self.sigma_phi = sigma_phi
        self.N = N
        self.name = name

    def compute_fdf(self, phi_grid):
        """
        Normalized super-Gaussian FDF on a Faraday depth grid.

        F(φ) = (a + ib) exp(-|φ - φ_peak|^N / (2 σ_φ^N)) / C_norm, with
        C_norm = 2^(1+1/N) σ_φ Γ(1/N) / N so that ∫|F(φ)| dφ = √(a² + b²).
        (|φ - φ_peak| / σ_φ)^N is evaluated in log space, so large N can't overflow.

        Args:
            phi_grid: Faraday depth grid (rad/m²)

        Returns:
            Complex FDF on phi_grid
        """
        # Normalization: C_norm makes ∫|F(φ)| dφ = √(a² + b²)
        C_norm = 2**(1 + 1/self.N) * self.sigma_phi * gamma(1/self.N) / self.N

        # Distance from the peak
        delta = np.abs(phi_grid - self.phi_peak)
        ratio = delta / self.sigma_phi

        # (delta/sigma)^N in log space; log(0) at the peak is handled below
        with np.errstate(divide='ignore', invalid='ignore'):
            log_ratio_N = self.N * np.log(ratio)
        log_ratio_N_clipped = np.clip(log_ratio_N, -np.inf, 700.0)   # keeps the exp() below finite

        exponent = -0.5 * np.exp(log_ratio_N_clipped)   # -0.5 (delta/sigma)^N
        exponent = np.where(delta > 0, exponent, 0.0)   # profile = 1 at the peak
        profile = np.exp(exponent)                      # underflows safely to 0 far from the peak

        # Apply the normalization and the complex amplitude a + ib
        fdf = (profile / C_norm) * (self.a + 1j * self.b)
        return fdf

    def compute_polarization(self, lambda_sq):
        """
        Complex polarization P(λ²) = ∫ F(φ) exp(2iφλ²) dφ.

        Analytic for N = 2 (Gaussian); otherwise integrated numerically on a
        Faraday depth grid set by THICK_NSIG_FIT / THICK_NPHI_FIT.

        Args:
            lambda_sq: Wavelength squared (m²)

        Returns:
            Complex P(λ²)
        """
        # Gaussian (N = 2): P(λ²) = (a + ib) exp(2i φ_peak λ²) exp(-2 σ_φ² λ⁴)
        if np.abs(self.N - 2.0) < 1e-5:
            phase = np.exp(2j * self.phi_peak * lambda_sq)
            depol = np.exp(-2 * self.sigma_phi**2 * lambda_sq**2)
            pol = (self.a + 1j * self.b) * phase * depol
            return pol

        # Other N: numerical integral. Grid half-width (in σ_φ) and point count follow
        # f(N) = a * N^b + c, with (a, b, c) = THICK_NSIG_FIT and THICK_NPHI_FIT from
        # source_config.py (calibrated by scripts/setup_lambda_sq_properties.py).
        _nsig_a, _nsig_b, _nsig_c = THICK_NSIG_FIT
        _nphi_a, _nphi_b, _nphi_c = THICK_NPHI_FIT

        n_sigma   = _nsig_a * self.N ** _nsig_b + _nsig_c
        phi_range = n_sigma * self.sigma_phi

        _nphi_raw = _nphi_a * self.N ** _nphi_b + _nphi_c
        _nphi_int = max(int(round(_nphi_raw)), 3)
        n_phi     = _nphi_int if _nphi_int % 2 == 1 else _nphi_int + 1

        phi_grid = np.linspace(self.phi_peak - phi_range,
                               self.phi_peak + phi_range, n_phi)
        dphi = phi_grid[1] - phi_grid[0]

        # The FDF is symmetric about phi_peak and the grid has a node there (n_phi is odd),
        # so the trapezoid sum over the full grid factors exactly into
        # exp(2i φ_peak λ²) x a cosine sum over the upper half: same result, ~8x faster
        fdf_half = self.compute_fdf(phi_grid[n_phi // 2:])   # φ_peak ... φ_peak + phi_range
        half_sum = symmetric_fdf_transform_numba(fdf_half, dphi, lambda_sq)
        return np.exp(2j * self.phi_peak * lambda_sq) * half_sum

    def compute_frame_rotation(self, lambda_sq_ref):
        """
        Faraday rotation of the FDF centre to the reference band, R = exp(2i φ_peak λ²_ref).

        The amplitude sampled in the reference frame is A_ref = A_int R. Since
        |R| = 1, p₀ stays the intrinsic amplitude and only ψ₀ shifts. The full
        depolarized response P(λ²_ref) / A_int isn't used as the frame factor
        because it can be ≪ 1 or exactly zero (super-Gaussians with N > 2 change
        sign), which would make the conversion singular.

        Args:
            lambda_sq_ref: Reference wavelength squared (m²)

        Returns:
            Complex R
        """
        return np.exp(2j * self.phi_peak * lambda_sq_ref)

    def __repr__(self):
        name_str = f"'{self.name}'" if self.name else "unnamed"
        p0, psi_0 = cartesian_to_polar(self.a, self.b)
        return (f"ThickComponent({name_str}: a={self.a:.4f}, b={self.b:.4f}, φ_peak={self.phi_peak:.1f} rad/m², "
                f"σ_φ={self.sigma_phi:.1f} rad/m², N={self.N:.2f} | p₀={p0:.4f}, ψ₀={psi_0:.3f} rad)")


def thick_response_derivative_table(N_nodes, x_max, n_x=4096):
    """
    Derivative g'_N(x) of the unit-width super-Gaussian response, tabulated on (N, x).

    With ∫|F(φ)| dφ = p₀ the ThickComponent polarization is
    P(λ²) = p₀ exp(2i(ψ₀ + φ_peak λ²)) g_N(σ_φ λ²), where
    g_N(x) = ∫ f_N(t) cos(2tx) dt and f_N(t) = exp(-|t|^N / 2) / C_N has unit
    integral. Hence g'_N(x) = -4 ∫₀^∞ t f_N(t) sin(2tx) dt, which depends on N
    and x only, not on the band. For N = 2, g'(x) = -4x exp(-2x²).

    Args:
        N_nodes: Shape parameters N (> 0)
        x_max: Largest σ_φ λ² needed
        n_x: Number of x nodes, evenly spaced on [0, x_max]

    Returns:
        (x, dg): x of shape (n_x,), g'_N(x) of shape (len(N_nodes), n_x)
    """
    N_nodes = np.atleast_1d(np.asarray(N_nodes, dtype=float))
    if np.any(N_nodes <= 0):
        raise ValueError(f"N must be positive, got {N_nodes}")
    if x_max <= 0:
        raise ValueError(f"x_max must be positive, got {x_max}")

    x = np.linspace(0.0, x_max, n_x)

    # One t grid for every N: out to exp(-t^N / 2) < e^-40 for the smallest N, and
    # fine enough for sin(2tx) at x_max and for the profile edge of the largest N
    t_max = 80.0 ** (1.0 / N_nodes.min())
    dt = min(np.pi / (16.0 * x_max), 1.0 / (40.0 * N_nodes.max()))
    n_t = int(np.ceil(t_max / dt)) + 1
    t = np.linspace(0.0, t_max, n_t)
    w = np.full(n_t, t[1] - t[0])
    w[0] *= 0.5
    w[-1] *= 0.5

    C_N = 2.0 ** (1.0 + 1.0 / N_nodes) * gamma(1.0 / N_nodes) / N_nodes
    with np.errstate(over='ignore'):
        profile = np.exp(-0.5 * t[:, None] ** N_nodes[None, :]) / C_N[None, :]
    kernel = (t * w)[:, None] * profile   # (n_t, n_N)

    dg = np.empty((len(N_nodes), n_x))
    chunk = max(1, int(4e6 // n_t))   # rows of sin(2tx) held in memory at once
    for start in range(0, n_x, chunk):
        stop = min(start + chunk, n_x)
        dg[:, start:stop] = -4.0 * (np.sin(2.0 * np.outer(x[start:stop], t)) @ kernel).T
    return x, dg


class CompositeModel:
    """
    Sum of thin, power-law and thick components.

    The total emission is the sum of its components:
    F(φ) = Σ F_i(φ) and P(λ²) = Σ P_i(λ²).

    Example:
        model = CompositeModel()
        model.add_component(ThinComponent(a=0.04, b=0.03, phi_rm=50))
        model.add_component(ThickComponent(a=0.02, b=-0.02, phi_peak=120, sigma_phi=80, N=2))
        model.add_component(ThinPowerLawComponent(a=0.03, b=0.02, phi_rm=80, beta=-0.7))
    """

    def __init__(self):
        self.components = []

    def add_component(self, component: ThinComponent | ThinPowerLawComponent | ThickComponent):
        """
        Add a component to the model.

        Args:
            component: ThinComponent, ThinPowerLawComponent or ThickComponent
        """
        self.components.append(component)

    @property
    def n_components(self):
        """Number of components in the model."""
        return len(self.components)

    @property
    def model_type(self):
        """Model type string, one letter per component, e.g. 'ST' or 'SSP'."""
        type_str = ""
        for comp in self.components:
            if isinstance(comp, ThinPowerLawComponent):
                type_str += "P"
            elif isinstance(comp, ThinComponent):
                type_str += "S"
            elif isinstance(comp, ThickComponent):
                type_str += "T"
        return type_str

    def compute_fdf(self, phi_grid):
        """
        Total Faraday dispersion function, F(φ) = Σ F_i(φ).

        Args:
            phi_grid: Faraday depth grid (rad/m²)

        Returns:
            Complex FDF on phi_grid
        """
        fdf_total = np.zeros(len(phi_grid), dtype=complex)
        for component in self.components:
            fdf_total += component.compute_fdf(phi_grid)
        return fdf_total

    def compute_polarization(self, lambda_sq):
        """
        Total complex polarization, P(λ²) = Σ P_i(λ²).

        Args:
            lambda_sq: Wavelength squared (m²)

        Returns:
            Complex P(λ²)
        """
        pol_total = np.zeros(len(lambda_sq), dtype=complex)
        for component in self.components:
            pol_total += component.compute_polarization(lambda_sq)
        return pol_total

    def simulate_data(self, lambda_sq, significance=10.0, I_spectrum=None, seed=None):
        """
        Simulate a noisy observation of this model.

        The same Gaussian noise is added to Stokes I, Q and U (receiver noise is
        independent of the Stokes parameter), at a level set by the peak
        polarization S/N: sigma = max|P| / significance, with P in absolute units.

        Args:
            lambda_sq: Wavelength squared (m²)
            significance: S/N of the peak polarized channel
            I_spectrum: Noiseless Stokes I spectrum; None -> I = 1
            seed: Random seed, for reproducibility

        Returns:
            PolarizationData with fractional Q, U and absolute I
        """
        if seed is not None:
            np.random.seed(seed)

        # Noiseless I spectrum
        if I_spectrum is None:
            I_true = np.ones_like(lambda_sq)
        else:
            I_true = np.asarray(I_spectrum, dtype=float)

        # Noiseless polarization, fractional then absolute
        P_frac = self.compute_polarization(lambda_sq)
        P_abs = P_frac * I_true

        # Noise level from the peak polarization
        P_peak = np.max(np.abs(P_abs))
        sigma_abs = P_peak / significance

        # Same noise on I, Q, U
        I_obs = I_true + np.random.normal(0, sigma_abs, len(lambda_sq))
        Q_abs = np.real(P_abs) + np.random.normal(0, sigma_abs, len(lambda_sq))
        U_abs = np.imag(P_abs) + np.random.normal(0, sigma_abs, len(lambda_sq))

        # Convert to fractional
        Q_frac = Q_abs / I_obs
        U_frac = U_abs / I_obs

        # Fractional errors (the absolute noise divided by the observed I)
        Q_err_frac = sigma_abs / I_obs
        U_err_frac = sigma_abs / I_obs
        I_err = np.full_like(lambda_sq, sigma_abs)

        # Local import avoids a circular import at module load time
        from faraday_data import PolarizationData

        return PolarizationData(lambda_sq, Q_frac, U_frac, Q_err_frac, U_err_frac,
                                I=I_obs, I_err=I_err)

    def __repr__(self):
        if len(self.components) == 0:
            return f"CompositeModel (type: {self.model_type}, no components)"

        comp_reprs = []
        for i, comp in enumerate(self.components, 1):
            comp_reprs.append(f"  [{i}] {repr(comp)}")

        comp_list = "\n".join(comp_reprs)
        return f"CompositeModel (type: {self.model_type}, {len(self.components)} components):\n{comp_list}"


# =============================================================================
# SPECTRAL UTILITIES
# =============================================================================

def freq_to_lambda_sq(freq_ghz):
    """
    Convert frequency to wavelength squared.

    Args:
        freq_ghz: Frequency (GHz)

    Returns:
        Wavelength squared (m²)
    """
    lambda_m = C_LIGHT / (freq_ghz * 1e9)
    return lambda_m**2


def create_lambda_sq_grid(freq_min, freq_max, n_channels, gap=None):
    """
    Wavelength-squared grid of evenly spaced frequency channels.

    Args:
        freq_min: Lowest frequency (GHz)
        freq_max: Highest frequency (GHz)
        n_channels: Number of channels
        gap: Optional (gap_start, gap_end) in GHz left without channels; the
             channels are split between the two sides in proportion to their bandwidth

    Returns:
        Wavelength squared (m²)
    """
    if gap is None:
        # Contiguous coverage
        freq_hz = np.linspace(freq_min * 1e9, freq_max * 1e9, n_channels)
    else:
        # Two sub-bands either side of the gap
        gap_start, gap_end = gap
        low_bandwidth = gap_start - freq_min
        high_bandwidth = freq_max - gap_end
        n_low = int(np.round(n_channels * low_bandwidth / (low_bandwidth + high_bandwidth)))
        n_high = n_channels - n_low

        freq_low = np.linspace(freq_min * 1e9, gap_start * 1e9, n_low)
        freq_high = np.linspace(gap_end * 1e9, freq_max * 1e9, n_high)
        freq_hz = np.concatenate([freq_low, freq_high])

    lambda_m = C_LIGHT / freq_hz
    return lambda_m**2


def reference_lambda_sq(lambda_sq, weights):
    """
    λ₀² for the RM synthesis, set by RMSYNTH_SUPER_RESOLUTION in source_config.py.

    With super-resolution λ₀² = 0, as RM-Tools' --super-resolution (Rudnick &
    Cotton 2023); otherwise the weighted mean λ² (Brentjens & de Bruyn 2005),
    which keeps the real and imaginary parts compact. |R(φ)| and |F(φ)| don't
    depend on λ₀², only their phase does.

    Args:
        lambda_sq: Wavelength squared of the channels (m²)
        weights: Per-channel weights

    Returns:
        λ₀² (m²)
    """
    if RMSYNTH_SUPER_RESOLUTION:
        return 0.0
    return np.sum(weights * lambda_sq) / np.sum(weights)


def compute_rmtf(lambda_sq, phi_grid, weights=None, weight_type='uniform', Q_err=None, U_err=None):
    """
    Rotation measure transfer function, R(φ) = K Σ w_i exp(-2iφ(λ_i² - λ₀²)).

    λ₀² is 0 with super-resolution, else the weighted mean λ² (see
    reference_lambda_sq). The expected FWHMs returned in the properties follow
    Rudnick & Cotton (2023).

    Args:
        lambda_sq: Wavelength squared of the channels (m²)
        phi_grid: Faraday depth grid (rad/m²)
        weights: Per-channel weights; None -> set by weight_type
        weight_type: 'uniform', or 'variance' (inverse variance, needs Q_err and U_err)
        Q_err: Stokes Q errors, for variance weighting
        U_err: Stokes U errors, for variance weighting

    Returns:
        (rmtf, props): the complex RMTF on phi_grid, and a dict of its properties
        (lambda_0_sq, lambda_min_sq, lambda_max_sq, delta_lambda_sq,
        expected_fwhm_nominal = 3.8/Δλ², expected_fwhm_full = 2/(λ²_max + λ²_min),
        max_scale = π/λ²_min, K)
    """
    if weights is None:
        if weight_type == 'uniform':
            weights = np.ones(len(lambda_sq))
        elif weight_type == 'variance':
            if Q_err is None or U_err is None:
                raise ValueError("weight_type='variance' requires Q_err and U_err")
            var_Q = Q_err**2
            var_U = U_err**2
            weights = 1.0 / (var_Q + var_U)
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

    K = 1.0 / np.sum(weights)   # normalization (Brentjens & de Bruyn 2005, eq. 38)

    # λ₀²: 0 with super-resolution, else the weighted mean (doesn't change |R(φ)|)
    lambda_0_sq = reference_lambda_sq(lambda_sq, weights)

    # Compute the RMTF, vectorized (-2i: the inverse transform)
    a = -2.0j * phi_grid          # (n_phi,)
    b = lambda_sq - lambda_0_sq   # (n_lambda,)
    rmtf = K * np.sum(weights * np.exp(np.outer(a, b)), axis=1)

    # RMTF properties
    lambda_max_sq = np.max(lambda_sq)
    lambda_min_sq = np.min(lambda_sq)
    delta_lambda_sq = lambda_max_sq - lambda_min_sq

    # Expected FWHMs (Rudnick & Cotton 2023): nominal, and full resolution (super-resolution)
    expected_fwhm_nominal = 3.8 / delta_lambda_sq
    expected_fwhm_full = 2.0 / (lambda_max_sq + lambda_min_sq)

    max_scale = np.pi / lambda_min_sq   # largest Faraday-depth scale the band is sensitive to

    rmtf_props = {
        'lambda_0_sq': lambda_0_sq,
        'lambda_min_sq': lambda_min_sq,
        'lambda_max_sq': lambda_max_sq,
        'delta_lambda_sq': delta_lambda_sq,
        'expected_fwhm_nominal': expected_fwhm_nominal,
        'expected_fwhm_full': expected_fwhm_full,
        'max_scale': max_scale,
        'K': K
    }

    return rmtf, rmtf_props


def rm_synthesis(data: 'PolarizationData', phi_grid, weights=None, weight_type='uniform'):
    """
    RM synthesis of the data: F̃(φ) = K Σ w_i P(λ_i²) exp(-2iφ(λ_i² - λ₀²)).

    λ₀² is 0 with super-resolution, else the weighted mean λ², as in
    compute_rmtf (see reference_lambda_sq).

    Args:
        data: PolarizationData with Q and U (and their errors, for variance weighting)
        phi_grid: Faraday depth grid (rad/m²)
        weights: Per-channel weights; None -> set by weight_type
        weight_type: 'uniform', or 'variance' (inverse variance; uniform if the
            data have no errors)

    Returns:
        Complex FDF of the data on phi_grid
    """
    lambda_sq = data.lambda_sq

    # Complex polarization P = Q + iU (including the noise)
    P_obs = data.Q + 1j * data.U

    if weights is None:
        if weight_type == 'uniform':
            weights = np.ones(len(lambda_sq))
        elif weight_type == 'variance':
            # Inverse-variance weighting
            if data.Q_err is not None and data.U_err is not None:
                var_Q = data.Q_err**2
                var_U = data.U_err**2
                weights = 1.0 / (var_Q + var_U)
            else:
                weights = np.ones(len(lambda_sq))
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

    K = 1.0 / np.sum(weights)   # normalization (Brentjens & de Bruyn 2005, eq. 38)
    lambda_0_sq = reference_lambda_sq(lambda_sq, weights)   # 0 with super-resolution, else weighted mean

    # RM synthesis, vectorized
    a = -2.0j * phi_grid          # (n_phi,)
    b = lambda_sq - lambda_0_sq   # (n_lambda,)
    fdf_obs = K * np.sum(weights * P_obs * np.exp(np.outer(a, b)), axis=1)

    return fdf_obs


def compute_polarization_quantities(Q, U, dQ, dU, method='mc', n_samples=100, debias=True):
    """
    Polarization amplitude P and angle χ per channel, with errors.

    'mc' draws Monte Carlo samples of Q and U, which handles the non-linear
    transform and gives asymmetric errors (important at low S/N, where the
    Rice bias matters). 'analytic' is faster but assumes Gaussian errors.

    With debias, P is Rice-debiased with the Hales (2012) estimator,
    P0 = √max(P² - σ_QU², 0), where σ_QU² = 0.8 σ_max² + 0.2 σ_min² and
    σ_max = max(σ_Q, σ_U) per channel. χ is unaffected.

    Args:
        Q: Stokes Q
        U: Stokes U
        dQ: Error on Q
        dU: Error on U
        method: 'mc' (Monte Carlo) or 'analytic' (Gaussian error propagation)
        n_samples: Number of Monte Carlo samples ('mc' only)
        debias: Rice-debias P

    Returns:
        (P, P_err, chi, chi_err): P is ≥ 0 (zero where the debiased value would
        be negative) and chi is in radians, in [-π/2, π/2]. For 'mc' the errors
        are (lower, upper) tuples from the 16th/84th percentiles; for
        'analytic' they are symmetric arrays.
    """
    # Hales (2012) noise estimator, weighted towards the noisier of Q and U
    if debias:
        sigma_max2 = np.maximum(dQ**2, dU**2)
        sigma_min2 = np.minimum(dQ**2, dU**2)
        sigma_QU2 = 0.8 * sigma_max2 + 0.2 * sigma_min2  # (n_channels,)

    if method == 'mc':
        # Monte Carlo samples of Q and U, shape (n_channels, n_samples)
        Q_samples = np.random.normal(Q[:, np.newaxis], dQ[:, np.newaxis],
                                     (len(Q), n_samples))
        U_samples = np.random.normal(U[:, np.newaxis], dU[:, np.newaxis],
                                     (len(U), n_samples))

        # P and chi for all samples (vectorized)
        P_samples = np.sqrt(Q_samples**2 + U_samples**2)
        chi_samples = 0.5 * np.arctan2(U_samples, Q_samples)

        # Debias each sample; channels with P² < σ_QU² are consistent with zero and clamp to 0
        if debias:
            P_sq_debiased = np.maximum(P_samples**2 - sigma_QU2[:, np.newaxis], 0.0)
            P_samples = np.sqrt(P_sq_debiased)

        # Median and 16th/84th percentiles (1σ equivalent)
        P = np.percentile(P_samples, 50, axis=1)
        P_lower = P - np.percentile(P_samples, 16, axis=1)
        P_upper = np.percentile(P_samples, 84, axis=1) - P

        chi = np.percentile(chi_samples, 50, axis=1)
        chi_lower = chi - np.percentile(chi_samples, 16, axis=1)
        chi_upper = np.percentile(chi_samples, 84, axis=1) - chi

        return P, (P_lower, P_upper), chi, (chi_lower, chi_upper)

    elif method == 'analytic':
        # Analytic error propagation (Gaussian approximation)
        P_biased = np.sqrt(Q**2 + U**2)

        P_safe = np.where(P_biased > 0, P_biased, 1.0)   # avoids dividing by zero
        dP = np.sqrt((Q*dQ)**2 + (U*dU)**2) / P_safe
        dP = np.where(P_biased > 0, dP, 0.0)

        if debias:
            # P0 = √max(P² - σ_QU², 0), with dP0 ≈ dP P_biased / P0
            P_sq_debiased = np.maximum(P_biased**2 - sigma_QU2, 0.0)
            P = np.sqrt(P_sq_debiased)
            P0_safe = np.where(P > 0, P, 1.0)
            dP = np.where(P > 0, dP * P_biased / P0_safe, dP)
        else:
            P = P_biased

        chi = 0.5 * np.arctan2(U, Q)

        # Error on chi (zero where P = 0)
        P_sq = Q**2 + U**2
        P_sq_safe = np.where(P_sq > 0, P_sq, 1.0)
        dchi = 0.5 * np.sqrt((Q*dU)**2 + (U*dQ)**2) / P_sq_safe
        dchi = np.where(P_sq > 0, dchi, 0.0)

        return P, dP, chi, dchi

    else:
        raise ValueError(f"Unknown method '{method}'. Use 'mc' or 'analytic'.")


# =============================================================================
# NUMBA KERNELS (pure numpy fallbacks below if numba isn't installed)
# =============================================================================

if NUMBA_AVAILABLE:
    @numba.jit(nopython=True, parallel=True)
    def inverse_transform_fdf_numba(P_lsq, lambda_sq_grid, phi_grid):
        """
        F(φ) = ∫ P(λ²) exp(-2iφλ²) dλ², by the trapezoid rule on a uniform λ² grid.

        Used by ThinPowerLawComponent.compute_fdf; parallel over Faraday depth.

        Args:
            P_lsq: Complex P(λ²) on lambda_sq_grid
            lambda_sq_grid: Uniform wavelength-squared grid (m²)
            phi_grid: Faraday depths (rad/m²)

        Returns:
            Complex F(φ) on phi_grid
        """
        n_phi = len(phi_grid)
        d_lambda_sq = lambda_sq_grid[1] - lambda_sq_grid[0]

        fdf = np.zeros(n_phi, dtype=np.complex128)

        for i in numba.prange(n_phi):   # parallel over Faraday depth
            phi = phi_grid[i]

            # Integrand P(λ²) exp(-2iφλ²)
            integrand = P_lsq * np.exp(-2j * phi * lambda_sq_grid)

            # Trapezoid rule: end points once, interior points twice
            integral = integrand[0] + integrand[-1]
            integral += 2.0 * np.sum(integrand[1:-1])
            integral *= d_lambda_sq / 2.0

            fdf[i] = integral

        return fdf

    @numba.jit(nopython=True, parallel=False)
    def fourier_transform_fdf_numba(fdf, phi_grid, lambda_sq):
        """
        P(λ²) = ∫ F(φ) exp(2iφλ²) dφ, by the trapezoid rule on a uniform φ grid.

        General version for any FDF. ThickComponent uses the faster
        symmetric_fdf_transform_numba instead (its FDF is symmetric about φ_peak).

        Args:
            fdf: Complex F(φ) on phi_grid
            phi_grid: Uniform Faraday depth grid (rad/m²)
            lambda_sq: Wavelengths squared (m²)

        Returns:
            Complex P(λ²) at lambda_sq
        """
        n_lambda = len(lambda_sq)
        dphi = phi_grid[1] - phi_grid[0]

        pol = np.zeros(n_lambda, dtype=np.complex128)

        for i in numba.prange(n_lambda):
            lsq = lambda_sq[i]

            # Integrand F(φ) exp(2iφλ²)
            integrand = fdf * np.exp(2j * phi_grid * lsq)

            # Trapezoid rule: end points once, interior points twice
            integral = integrand[0] + integrand[-1]
            integral += 2.0 * np.sum(integrand[1:-1])
            integral *= dphi / 2.0

            pol[i] = integral

        return pol

    @numba.jit(nopython=True, parallel=False)
    def symmetric_fdf_transform_numba(fdf_half, dphi, lambda_sq):
        """
        Trapezoid-rule ∫ F(φ) exp(2i(φ - φ_peak)λ²) dφ for an FDF symmetric about φ_peak.

        Used by ThickComponent. The sine terms cancel in pairs, leaving
        F_0 + 2 Σ w_k F_k cos(2kλ²dφ); cos(kx) is stepped by a rotation rather
        than a cos call per point (adds ~1e-13 rounding).

        Args:
            fdf_half: Upper half of the FDF, F(φ_peak + k dφ) for k = 0..m-1
                (the last node is the grid edge)
            dphi: Grid spacing (rad/m²)
            lambda_sq: Wavelengths squared (m²)

        Returns:
            Complex integral at lambda_sq (multiply by exp(2i φ_peak λ²) for P(λ²))
        """
        m = len(fdf_half)
        pol = np.zeros(len(lambda_sq), dtype=np.complex128)

        for i in range(len(lambda_sq)):
            x = 2.0 * lambda_sq[i] * dphi
            dc, ds = np.cos(x), np.sin(x)          # rotation per grid step
            c, s = dc, ds                          # cos(kx), sin(kx) at k = 1
            acc = 0.0 + 0.0j
            for k in range(1, m):
                w = 0.5 if k == m - 1 else 1.0     # trapezoid half-weight at the grid edge
                acc += w * fdf_half[k] * c
                c, s = c * dc - s * ds, s * dc + c * ds
            pol[i] = dphi * (fdf_half[0] + 2.0 * acc)

        return pol
else:
    # Pure numpy versions of the kernels above (slower, same results)
    def inverse_transform_fdf_numba(P_lsq, lambda_sq_grid, phi_grid):
        """Numpy version of inverse_transform_fdf_numba."""
        d_lambda_sq = lambda_sq_grid[1] - lambda_sq_grid[0]
        fdf = np.zeros(len(phi_grid), dtype=complex)
        for i, phi in enumerate(phi_grid):
            integrand = P_lsq * np.exp(-2j * phi * lambda_sq_grid)
            fdf[i] = np.trapz(integrand, dx=d_lambda_sq)
        return fdf

    def fourier_transform_fdf_numba(fdf, phi_grid, lambda_sq):
        """Numpy version of fourier_transform_fdf_numba."""
        dphi = phi_grid[1] - phi_grid[0]
        pol = np.zeros(len(lambda_sq), dtype=complex)
        for i, lsq in enumerate(lambda_sq):
            integrand = fdf * np.exp(2j * phi_grid * lsq)
            pol[i] = np.trapz(integrand, dx=dphi)
        return pol

    def symmetric_fdf_transform_numba(fdf_half, dphi, lambda_sq):
        """Numpy version of symmetric_fdf_transform_numba."""
        weights = np.full(len(fdf_half), 2.0)   # interior nodes count once per half
        weights[0], weights[-1] = 1.0, 1.0      # centre node once; edge nodes 2 x 0.5
        cos_kx = np.cos(2.0 * dphi * np.outer(lambda_sq, np.arange(len(fdf_half))))
        return dphi * (cos_kx @ (weights * fdf_half))