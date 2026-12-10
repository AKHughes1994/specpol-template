"""
faraday_model: Bayesian fitting of the Faraday models with dynesty.

FitSetup combines a CompositeModel, its priors and the data. Priors are given
per component, either in Cartesian (a, b) or as polar (p0, psi_0) bounds
converted internally, and same-type components with identical priors can be
ordered in Faraday depth. FaradayFitter runs the nested sampling and holds
the results: posterior samples, evidence, χ², information criteria and
parameter summaries, saved as pickle and JSON.
"""

import contextlib
import copy
import hashlib
import json
import multiprocessing
import pickle
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import dynesty
from dynesty import utils as dyfunc
from scipy import stats

from faraday_utils import (ThinComponent, ThinPowerLawComponent, ThickComponent,
                           CompositeModel, C_LIGHT, thick_response_derivative_table)
from faraday_data import IFitter, PolarizationData, validate_data
from faraday_processing import convert_ref_samples_to_intrinsic
from source_config import JEFFREYS_N_NODES, JEFFREYS_SIG_NODES

try:
    import numba
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    warnings.warn("numba not available - chi-squared computation will be slower", RuntimeWarning)


# =============================================================================
# PRIOR SETUP & VALIDATION
# =============================================================================

SUPPORTED_PRIOR_TYPES = ['uniform', 'log_uniform', 'gaussian', 'truncated_gaussian', 'fixed',
                         'jeffreys']
PSI_0_PEAKED_K = 1.0


def _psi_range_is_full(psi_0_bounds):
    """
    Whether psi_0 bounds cover the whole π period.

    Full bounds are sampled on the circle (periodic boundary, optional 'peaked'
    prior); narrower bounds are sampled as the wedge given, never widened.

    Args:
        psi_0_bounds: (low, high, ...) in radians

    Returns:
        True for the full circle
    """
    return (psi_0_bounds[1] - psi_0_bounds[0]) >= np.pi - 1e-6


def validate_prior_spec(prior_spec):
    """
    Check a single prior specification.

    Args:
        prior_spec: (type, param1, param2, ...), e.g. ('uniform', -100, 100);
            types are those in SUPPORTED_PRIOR_TYPES

    Returns:
        (prior_type, params)

    Raises:
        ValueError: If the specification is invalid
    """
    if not isinstance(prior_spec, tuple) or len(prior_spec) < 2:
        raise ValueError(f"Prior must be tuple (type, params...), got: {prior_spec}")

    prior_type = prior_spec[0]
    params = prior_spec[1:]

    if prior_type not in SUPPORTED_PRIOR_TYPES:
        raise ValueError(
            f"Unknown prior type '{prior_type}'. "
            f"Supported types: {SUPPORTED_PRIOR_TYPES}"
        )

    # Validate parameter counts and values
    if prior_type == 'uniform':
        if len(params) != 2:
            raise ValueError(f"uniform prior needs (min, max), got {len(params)} params")
        if params[0] >= params[1]:
            raise ValueError(f"uniform prior: min={params[0]} >= max={params[1]}")

    elif prior_type == 'log_uniform':
        if len(params) != 2:
            raise ValueError(f"log_uniform prior needs (min, max), got {len(params)} params")
        if params[0] <= 0 or params[1] <= 0:
            raise ValueError(f"log_uniform prior: both min and max must be > 0")
        if params[0] >= params[1]:
            raise ValueError(f"log_uniform prior: min={params[0]} >= max={params[1]}")

    elif prior_type == 'gaussian':
        if len(params) != 2:
            raise ValueError(f"gaussian prior needs (mean, std), got {len(params)} params")
        if params[1] <= 0:
            raise ValueError(f"gaussian prior: std={params[1]} must be > 0")

    elif prior_type == 'truncated_gaussian':
        if len(params) != 4:
            raise ValueError(
                f"truncated_gaussian prior needs (mean, std, min, max), got {len(params)} params"
            )
        if params[1] <= 0:
            raise ValueError(f"truncated_gaussian prior: std={params[1]} must be > 0")
        if params[2] >= params[3]:
            raise ValueError(
                f"truncated_gaussian prior: min={params[2]} >= max={params[3]}"
            )

    elif prior_type == 'fixed':
        if len(params) != 1:
            raise ValueError(f"fixed prior needs (value,), got {len(params)} params")

    elif prior_type == 'jeffreys':
        if len(params) != 2:
            raise ValueError(
                f"jeffreys prior needs (sigma_max, channels), got {len(params)} params"
            )
        if params[0] <= 0:
            raise ValueError(f"jeffreys prior: sigma_max={params[0]} must be > 0")
        if not isinstance(params[1], (str, Path)):
            raise ValueError(
                f"jeffreys prior: channels must be 'observation' or a grid file path, "
                f"got {params[1]!r}"
            )

    return prior_type, params


def load_lambda_sq_grid(path):
    """
    Read a λ² channel grid file (columns freq_Hz, lambda_sq, weight; '#' comments).

    Args:
        path: Grid file path

    Returns:
        (lambda_sq, weights) arrays
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"λ² grid file not found: {path}. Create it with tools/setup_lambda_sq_properties.py, "
            f"or set JEFFREYS_CHANNELS = 'observation' in source_config.py"
        )
    table = np.loadtxt(path, comments='#', ndmin=2)
    if table.shape[1] < 3:
        raise ValueError(f"{path}: expected columns freq_Hz, lambda_sq, weight")
    return table[:, 1], table[:, 2]


def _priors_to_json(value):
    """A priors dict in JSON-serialisable form (tuples as lists, paths as strings)."""
    if isinstance(value, dict):
        return {str(k): _priors_to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_priors_to_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _file_sha256(path):
    """SHA-256 hex digest of a file."""
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class JeffreysSigmaPrior:
    """
    Conditional Jeffreys prior on a ThickComponent's sigma_phi given N.

    π(σ_φ | N) ∝ [Σᵢ wᵢ λᵢ⁴ g'_N(σ_φ λᵢ²)²]^½ on [0, sigma_max], with g'_N from
    thick_response_derivative_table. The intrinsic p₀ cancels on normalisation.
    The density goes to zero linearly as σ_φ → 0, where the model depends on
    σ_φ² only, and falls off where the component is fully depolarized across
    the band; for slab-like N the tail falls only as 1/σ_φ, so sigma_max
    sets its normalisation. Each N node is normalised separately, so the N
    prior is unchanged. Draws interpolate the inverse CDF linearly in log N
    between neighbouring nodes.

    Args:
        lambda_sq: Channel λ² (m²)
        weights: Channel weights (inverse variance; only their shape matters)
        N_bounds: (N_min, N_max) of the N prior, or (N, N) for a fixed N
        sigma_max: Upper bound of sigma_phi (rad/m²)
        channels: 'observation' or the grid file path, recorded in describe()
        n_N: Number of N nodes, log-spaced over N_bounds
        n_sigma: Number of sigma_phi nodes, evenly spaced on [0, sigma_max]
    """

    SIGMA_FLOOR_FRAC = 1e-6   # draws are floored at this fraction of sigma_max (σ_φ = 0 is singular)

    def __init__(self, lambda_sq, weights, N_bounds, sigma_max, channels='observation',
                 n_N=JEFFREYS_N_NODES, n_sigma=JEFFREYS_SIG_NODES):
        lambda_sq = np.asarray(lambda_sq, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if lambda_sq.ndim != 1 or lambda_sq.shape != weights.shape or len(lambda_sq) == 0:
            raise ValueError("lambda_sq and weights must be 1D arrays of the same length")
        if np.any(~np.isfinite(lambda_sq)) or np.any(lambda_sq <= 0):
            raise ValueError("lambda_sq must be finite and > 0")
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("Jeffreys channel weights must be finite and > 0")

        N_lo, N_hi = float(N_bounds[0]), float(N_bounds[1])
        if N_lo <= 0 or N_hi < N_lo:
            raise ValueError(f"Invalid N bounds {N_bounds}")
        self.N_nodes = np.array([N_lo]) if N_hi == N_lo else np.geomspace(N_lo, N_hi, n_N)
        self.log_N_nodes = np.log(self.N_nodes)
        self.sigma_max = float(sigma_max)
        self.sigma_grid = np.linspace(0.0, self.sigma_max, n_sigma)
        self.sigma_floor = self.SIGMA_FLOOR_FRAC * self.sigma_max

        x, dg = thick_response_derivative_table(self.N_nodes, self.sigma_max * lambda_sq.max())
        xs = np.outer(self.sigma_grid, lambda_sq)
        chan_w = weights * lambda_sq**2

        self.pdf_nodes = np.empty((len(self.N_nodes), n_sigma))
        self.cdf_nodes = np.empty((len(self.N_nodes), n_sigma))
        dsig = self.sigma_grid[1] - self.sigma_grid[0]
        for j in range(len(self.N_nodes)):
            g = np.interp(xs, x, dg[j])
            density = np.sqrt((chan_w * g**2).sum(axis=1))
            cdf = np.concatenate(([0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * dsig)))
            self.pdf_nodes[j] = density / cdf[-1]
            self.cdf_nodes[j] = cdf / cdf[-1]

        self.channels = str(channels)
        self.n_chan = len(lambda_sq)
        self.lambda_sq_range = (float(lambda_sq.min()), float(lambda_sq.max()))
        self.grid_sha256 = None if self.channels == 'observation' else _file_sha256(self.channels)

    def _bracket(self, N):
        """Neighbouring N nodes (j, j + 1) and the log-N interpolation weight."""
        if len(self.N_nodes) == 1:
            return 0, 0, 0.0
        logN = np.clip(np.log(N), self.log_N_nodes[0], self.log_N_nodes[-1])
        j = int(np.clip(np.searchsorted(self.log_N_nodes, logN) - 1, 0, len(self.N_nodes) - 2))
        wt = (logN - self.log_N_nodes[j]) / (self.log_N_nodes[j + 1] - self.log_N_nodes[j])
        return j, j + 1, wt

    def ppf(self, u, N):
        """
        sigma_phi at unit-interval value u, given N.

        Args:
            u: Value in [0, 1]
            N: Shape parameter

        Returns:
            sigma_phi (rad/m²)
        """
        j, k, wt = self._bracket(N)
        s_j = np.interp(u, self.cdf_nodes[j], self.sigma_grid)
        s_k = np.interp(u, self.cdf_nodes[k], self.sigma_grid)
        return max((1.0 - wt) * s_j + wt * s_k, self.sigma_floor)

    def pdf(self, sigma_phi, N):
        """
        Prior density of sigma_phi given N (interpolated in log N between nodes).

        Args:
            sigma_phi: Values (rad/m²)
            N: Shape parameter

        Returns:
            Density at sigma_phi (zero outside [0, sigma_max])
        """
        j, k, wt = self._bracket(N)
        d_j = np.interp(sigma_phi, self.sigma_grid, self.pdf_nodes[j], left=0.0, right=0.0)
        d_k = np.interp(sigma_phi, self.sigma_grid, self.pdf_nodes[k], left=0.0, right=0.0)
        return (1.0 - wt) * d_j + wt * d_k

    def describe(self):
        """Settings that define this prior, for the results JSON."""
        return {
            'channels': self.channels,
            'grid_sha256': self.grid_sha256,
            'n_chan': self.n_chan,
            'lambda_sq_range': list(self.lambda_sq_range),
            'sigma_max': self.sigma_max,
            'N_range': [float(self.N_nodes[0]), float(self.N_nodes[-1])],
            'n_N_nodes': len(self.N_nodes),
            'n_sigma_nodes': len(self.sigma_grid),
        }


def generate_prior_template(model: CompositeModel):
    """
    Starting-point priors for a model, to customise.

    Args:
        model: CompositeModel

    Returns:
        Priors dict, keyed 'component_0', 'component_1', ...
    """
    priors = {}

    for i, comp in enumerate(model.components):
        comp_key = f'component_{i}'

        if isinstance(comp, ThinPowerLawComponent):
            priors[comp_key] = {
                'type': 'ThinPowerLawComponent',
                'polar_conversion': {
                    'p0_bounds': (0.0, 0.7, 'radial_uniform'),
                    'psi_0_bounds': (-np.pi/2, np.pi/2, 'uniform')
                },
                'phi_rm': ('uniform', -500.0, 500.0),
                'beta': ('uniform', -2.0, 2.0)
            }

        elif isinstance(comp, ThinComponent):
            priors[comp_key] = {
                'type': 'ThinComponent',
                'polar_conversion': {
                    'p0_bounds': (0.0, 0.7, 'radial_uniform'),
                    'psi_0_bounds': (-np.pi/2, np.pi/2, 'uniform')
                },
                'phi_rm': ('uniform', -500.0, 500.0)
            }

        elif isinstance(comp, ThickComponent):
            priors[comp_key] = {
                'type': 'ThickComponent',
                'polar_conversion': {
                    'p0_bounds': (0.0, 0.7, 'radial_uniform'),
                    'psi_0_bounds': (-np.pi/2, np.pi/2, 'uniform')
                },
                'phi_peak': ('uniform', -500.0, 500.0),
                'sigma_phi': ('log_uniform', 1.0, 200.0),
                'N': ('uniform', 2.0, 30.0)
            }

    return priors


def validate_priors(model: CompositeModel, priors, p0_physical_max=0.7, tie_phi_rm=False):
    """
    Check the priors match the model, and print them.

    Each component's amplitude prior is given in one of two styles (not both):
    - Cartesian: priors on 'a' and 'b'
    - Polar: 'polar_conversion' bounds on (p0, psi_0), converted internally to
      (a, b). p0_bounds = (min, max, dist), with dist 'radial_uniform'
      (p(p0) = const), 'log_uniform' (p(p0) ∝ 1/p0, favours small p0) or
      'area_uniform' (p(p0) ∝ p0: uniform in the Q-U plane)

    Example:
        priors = {
            'T1': {
                'type': 'ThickComponent',
                'polar_conversion': {
                    'p0_bounds': (0.01, 0.5, 'area_uniform'),
                    'psi_0_bounds': (-np.pi/2, np.pi/2)
                },
                ...
            }
        }

    Checks the number and types of components, that every parameter has a
    valid prior, that p0 can't exceed p0_physical_max, and that each
    component uses one style.

    Args:
        model: CompositeModel to fit
        priors: Priors dict, one entry per component (plus 'tied_phi_rm')
        p0_physical_max: Largest p0 the priors may allow
        tie_phi_rm: Whether the S/P components share one phi_rm ('tied_phi_rm')

    Returns:
        True if the priors are valid

    Raises:
        ValueError: Describing the first problem found
    """
    n_components = len(model.components)

    special_keys = {'tied_phi_rm'}
    component_keys = [k for k in priors.keys() if k not in special_keys]
    n_priors = len(component_keys)

    # Header, then the priors as given
    print("\nValidating priors...")

    print("\n" + "="*70)
    print("PRIOR SPECIFICATION")
    print("="*70)
    for key, value in priors.items():
        if key in special_keys:
            print(f"\n{key}: {value}")
        else:
            print(f"\n{key}:")
            for param, prior_spec in value.items():
                if param == 'polar_conversion':
                    print(f"  {param}:")
                    for sub_param, sub_spec in prior_spec.items():
                        print(f"    {sub_param}: {sub_spec}")
                else:
                    print(f"  {param}: {prior_spec}")
    print("="*70)

    # Check number of components
    if n_priors != n_components:
        template = generate_prior_template(model)
        raise ValueError(
            f"Prior dictionary has {n_priors} components but model has {n_components}.\n\n"
            f"Expected prior template:\n{_format_prior_dict(template)}"
        )

    # Validate each component
    print("\n" + "="*70)
    print("VALIDATING COMPONENT PRIORS")
    print("="*70)

    for i, comp in enumerate(model.components):
        # Check for component name first, fall back to indexed name
        comp_name = comp.name if comp.name else f'component_{i}'
        indexed_name = f'component_{i}'

        # Try both possible keys
        if comp_name in priors:
            comp_key = comp_name
        elif indexed_name in priors:
            comp_key = indexed_name
        else:
            raise ValueError(
                f"Missing prior for component {i} (name='{comp.name}'). "
                f"Expected key '{comp_name}' or '{indexed_name}'"
            )

        comp_priors = priors[comp_key]

        print(f"\n• Component: {comp_key} (index {i})")

        # Check component type specified
        if 'type' not in comp_priors:
            raise ValueError(f"Prior for '{comp_key}' must specify 'type'")

        # Determine expected type
        if isinstance(comp, ThinPowerLawComponent):
            expected_type = 'ThinPowerLawComponent'
        elif isinstance(comp, ThinComponent):
            expected_type = 'ThinComponent'
        elif isinstance(comp, ThickComponent):
            expected_type = 'ThickComponent'
        else:
            raise ValueError(f"Unknown component type: {type(comp)}")

        if comp_priors['type'] != expected_type:
            raise ValueError(
                f"Prior '{comp_key}' has type '{comp_priors['type']}' but "
                f"model component is {expected_type}"
            )

        # Detect prior style
        has_cartesian = ('a' in comp_priors and 'b' in comp_priors)
        has_polar = 'polar_conversion' in comp_priors

        # Check mutual exclusivity
        if has_cartesian and has_polar:
            raise ValueError(
                f"Component '{comp_key}': specify EITHER (a, b) OR polar_conversion, not both"
            )

        if not has_cartesian and not has_polar:
            raise ValueError(
                f"Component '{comp_key}': must specify EITHER (a, b) OR polar_conversion"
            )

        # Validate style-specific requirements
        if has_cartesian:
            # Cartesian style validation
            if 'a' not in comp_priors or 'b' not in comp_priors:
                raise ValueError(
                    f"Component '{comp_key}': must specify both 'a' AND 'b' for Cartesian priors"
                )

            # Validate prior specifications
            validate_prior_spec(comp_priors['a'])
            validate_prior_spec(comp_priors['b'])

            # Check physical constraint
            a_bounds = _get_prior_bounds(comp_priors['a'])
            b_bounds = _get_prior_bounds(comp_priors['b'])

            if a_bounds is not None and b_bounds is not None:
                # Maximum p0 is achieved at the bounds with largest absolute values
                # For asymmetric bounds like a ∈ [-0.9, 0.2], need to check both ends
                max_abs_a = max(abs(a_bounds[0]), abs(a_bounds[1]))
                max_abs_b = max(abs(b_bounds[0]), abs(b_bounds[1]))
                max_possible_p0 = np.sqrt(max_abs_a**2 + max_abs_b**2)

                if max_possible_p0 > p0_physical_max:
                    warnings.warn(
                        f"Component '{comp_key}': Cartesian bounds allow p0 up to {max_possible_p0:.2f} > {p0_physical_max:.2f}. "
                        f"Samples with p0 > {p0_physical_max:.2f} will be rejected during sampling. "
                        f"This can cause boundary pile-ups that masquerade as modes.",
                        UserWarning
                    )

                # Print confirmation of Cartesian style
                print(f"   {comp_key}: Using Cartesian priors")
                print(f"      a: [{a_bounds[0]:.4f}, {a_bounds[1]:.4f}]")
                print(f"      b: [{b_bounds[0]:.4f}, {b_bounds[1]:.4f}]")
                print(f"      (max p0: {max_possible_p0:.3f})")
                print(f"      Note: p(p0) ∝ p0 → favors higher polarizations")

        elif has_polar:
            # Polar conversion style validation
            polar_spec = comp_priors['polar_conversion']

            if 'p0_bounds' not in polar_spec:
                raise ValueError(
                    f"Component '{comp_key}': polar_conversion must include 'p0_bounds'"
                )

            if 'psi_0_bounds' not in polar_spec:
                raise ValueError(
                    f"Component '{comp_key}': polar_conversion must include 'psi_0_bounds'"
                )

            p0_bounds = polar_spec['p0_bounds']
            psi_0_bounds = polar_spec['psi_0_bounds']

            # Validate p0_bounds format
            if not isinstance(p0_bounds, tuple) or len(p0_bounds) < 2:
                raise ValueError(
                    f"Component '{comp_key}': p0_bounds must be tuple of (min, max) or (min, max, distribution)"
                )

            p0_min, p0_max = p0_bounds[0], p0_bounds[1]
            distribution = p0_bounds[2] if len(p0_bounds) == 3 else 'radial_uniform'

            # Validate distribution type
            valid_distributions = ['radial_uniform', 'log_uniform', 'area_uniform']
            if distribution not in valid_distributions:
                raise ValueError(
                    f"Component '{comp_key}': distribution must be one of {valid_distributions}, got '{distribution}'"
                )

            # Check p0 bounds
            if p0_min < 0:
                raise ValueError(
                    f"Component '{comp_key}': p0_min must be >= 0, got {p0_min}"
                )

            if p0_min >= p0_max:
                raise ValueError(
                    f"Component '{comp_key}': p0_min ({p0_min}) must be < p0_max ({p0_max})"
                )

            # Log-uniform requires p0_min > 0
            if distribution == 'log_uniform' and p0_min <= 0:
                raise ValueError(
                    f"Component '{comp_key}': log_uniform distribution requires p0_min > 0, got {p0_min}"
                )

            # Check physical constraint
            if p0_max > p0_physical_max:
                warnings.warn(
                    f"Component '{comp_key}': p0_max ({p0_max:.2f}) > physical maximum ({p0_physical_max:.2f}). "
                    f"Samples with p0 > {p0_physical_max:.2f} will be rejected during sampling.",
                    UserWarning
                )

            # Validate psi_0_bounds format
            if not isinstance(psi_0_bounds, tuple) or len(psi_0_bounds) not in (2, 3):
                raise ValueError(
                    f"Component '{comp_key}': psi_0_bounds must be tuple of (min, max) "
                    f"or (min, max, angle_prior)"
                )

            # Validate optional angle prior type
            _valid_angle_priors = ('uniform', 'peaked')
            angle_prior = psi_0_bounds[2] if len(psi_0_bounds) == 3 else 'uniform'
            if angle_prior not in _valid_angle_priors:
                raise ValueError(
                    f"Component '{comp_key}': psi_0_bounds angle_prior must be one of "
                    f"{_valid_angle_priors}, got '{angle_prior}'"
                )
            if psi_0_bounds[0] >= psi_0_bounds[1]:
                raise ValueError(
                    f"Component '{comp_key}': psi_0_bounds min ({psi_0_bounds[0]}) "
                    f"must be < max ({psi_0_bounds[1]})"
                )
            psi_full_range = _psi_range_is_full(psi_0_bounds)
            if angle_prior == 'peaked' and not psi_full_range:
                raise ValueError(
                    f"Component '{comp_key}': the 'peaked' psi_0 prior needs the full "
                    f"range (-pi/2, pi/2), got a "
                    f"{np.degrees(psi_0_bounds[1] - psi_0_bounds[0]):.1f} deg wedge"
                )
            if angle_prior == 'peaked':
                _pk  = polar_spec.get('peaked_k', PSI_0_PEAKED_K)
                _pa  = polar_spec.get('peaked_angle_deg', 0.0)
                print(f"      psi_0 angle prior: peaked  (k={_pk}, peak_angle={_pa}°, also {_pa + 90.0}°)")
            else:
                print(f"      psi_0 angle prior: {angle_prior}")

            # Print confirmation of polar conversion style
            print(f"   {comp_key}: Using polar conversion priors → converting to Cartesian (a, b)")
            print(f"      p0: [{p0_min:.3f}, {p0_max:.3f}] ({distribution})")

            # Add note about distribution properties
            if distribution == 'radial_uniform':
                print(f"      Note: Uniform in radius; any p0 is equally likely")
            elif distribution == 'log_uniform':
                print(f"      Note: Log uniform in radius; smaller p0 values are more likely")
            elif distribution == 'area_uniform':
                print(f"      Note: Uniform in area; any (Q, U) is equally likely")

            unbounded_str = " (full range, periodic)" if psi_full_range else " (bounded wedge)"
            print(f"      ψ0: [{psi_0_bounds[0]:.2f}, {psi_0_bounds[1]:.2f}] rad{unbounded_str}")

            # Compute resulting a, b ranges
            # a = p0 * cos(2*psi_0), b = p0 * sin(2*psi_0)
            if psi_full_range:
                # Unbounded angle → a, b can reach full ±p0_max
                a_min, a_max = -p0_max, p0_max
                b_min, b_max = -p0_max, p0_max
                print(f"      → a: [{a_min:.4f}, {a_max:.4f}]")
                print(f"      → b: [{b_min:.4f}, {b_max:.4f}]")
            else:
                # Bounded angle → compute actual ranges
                psi_vals = np.linspace(psi_0_bounds[0], psi_0_bounds[1], 1000)
                a_vals_min = p0_min * np.cos(2 * psi_vals)
                a_vals_max = p0_max * np.cos(2 * psi_vals)
                b_vals_min = p0_min * np.sin(2 * psi_vals)
                b_vals_max = p0_max * np.sin(2 * psi_vals)

                a_min = min(a_vals_min.min(), a_vals_max.min())
                a_max = max(a_vals_min.max(), a_vals_max.max())
                b_min = min(b_vals_min.min(), b_vals_max.min())
                b_max = max(b_vals_min.max(), b_vals_max.max())

                print(f"      → a: [{a_min:.4f}, {a_max:.4f}]")
                print(f"      → b: [{b_min:.4f}, {b_max:.4f}]")

        # Validate other component-specific parameters
        if isinstance(comp, ThinPowerLawComponent):
            # beta always required
            if 'beta' not in comp_priors:
                raise ValueError(f"Component '{comp_key}': missing required parameter 'beta'")
            validate_prior_spec(comp_priors['beta'])

            # phi_rm: only validate if not tying (if tying, we use 'tied_phi_rm' instead)
            if not tie_phi_rm:
                if 'phi_rm' not in comp_priors:
                    raise ValueError(f"Component '{comp_key}': missing required parameter 'phi_rm'")
                validate_prior_spec(comp_priors['phi_rm'])
            elif 'phi_rm' in comp_priors:
                print(f"WARNING: Component '{comp_key}' phi_rm prior will be IGNORED (using 'tied_phi_rm' instead)")

        elif isinstance(comp, ThinComponent):
            # phi_rm: only validate if not tying (if tying, we use 'tied_phi_rm' instead)
            if not tie_phi_rm:
                if 'phi_rm' not in comp_priors:
                    raise ValueError(f"Component '{comp_key}': missing required parameter 'phi_rm'")
                validate_prior_spec(comp_priors['phi_rm'])
            elif 'phi_rm' in comp_priors:
                print(f"WARNING: Component '{comp_key}' phi_rm prior will be IGNORED (using 'tied_phi_rm' instead)")

        else:  # ThickComponent
            # phi_peak, sigma_phi, N required
            required = ['phi_peak', 'sigma_phi', 'N']
            for param in required:
                if param not in comp_priors:
                    raise ValueError(
                        f"Component '{comp_key}': missing required parameter '{param}'"
                    )
                validate_prior_spec(comp_priors[param])

            if comp_priors['sigma_phi'][0] == 'jeffreys':
                N_spec = comp_priors['N']
                if N_spec[0] != 'fixed' and _get_prior_bounds(N_spec) is None:
                    raise ValueError(
                        f"Component '{comp_key}': the jeffreys sigma_phi prior needs a "
                        f"bounded or fixed N prior, got {N_spec}"
                    )
                _, sigma_max, channels = comp_priors['sigma_phi']
                print(f"   {comp_key}: sigma_phi Jeffreys prior on [0, {sigma_max:g}] rad/m², "
                      f"channels: {channels}")

    # Validate tied_phi_rm if RM tying is enabled
    if tie_phi_rm:
        if 'tied_phi_rm' not in priors:
            raise ValueError(
                "tie_phi_rm=True requires 'tied_phi_rm' prior specification. "
                "Add to priors: 'tied_phi_rm': ('uniform', min, max)"
            )

        print("\n" + "="*70)
        print("TIED PHI_RM VALIDATION")
        print("="*70)
        tied_spec = priors['tied_phi_rm']
        validate_prior_spec(tied_spec)
        print("   Tied φ_RM: All thin/power-law components share this prior")
        bounds = _get_prior_bounds(tied_spec)
        if bounds:
            print(f"      φ_RM: [{bounds[0]:.1f}, {bounds[1]:.1f}] rad/m²")
    else:
        # Warn if tied_phi_rm specified but not being used
        if 'tied_phi_rm' in priors:
            print("WARNING: 'tied_phi_rm' prior specified but will be IGNORED "
                  "(tie_phi_rm=False, using per-component phi_rm priors instead)")

    print("="*70)
    print("✓ Priors validated successfully")
    print("="*70 + "\n")
    return True


def _get_prior_bounds(prior_spec):
    """
    Bounds of a prior specification.

    Args:
        prior_spec: (type, params...)

    Returns:
        (min, max) for a bounded prior, None for an unbounded one
    """
    prior_type = prior_spec[0]

    if prior_type == 'uniform':
        return (prior_spec[1], prior_spec[2])
    elif prior_type == 'log_uniform':
        return (prior_spec[1], prior_spec[2])
    elif prior_type == 'truncated_gaussian':
        return (prior_spec[3], prior_spec[4])
    elif prior_type == 'jeffreys':
        return (0.0, prior_spec[1])
    else:
        # Gaussian, fixed - no definite bounds
        return None


def _format_prior_dict(priors):
    """Priors dict as an indented string, for printing."""
    lines = ["priors = {"]
    for comp_key, comp_priors in priors.items():
        lines.append(f"    '{comp_key}': {{")
        for param_key, param_prior in comp_priors.items():
            lines.append(f"        '{param_key}': {param_prior},")
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines)


# =============================================================================
# LIKELIHOOD FUNCTION
# =============================================================================

def log_likelihood(params, model: CompositeModel, data: PolarizationData, param_names,
                   p0_physical_max=0.7, lambda_sq_ref=None):
    """
    Gaussian log-likelihood, ln L = -½ Σ [χ² + ln(2πσ²)], over Q and U.

    Returns -inf if any component's p0 = √(a² + b²), or the summed polarized
    fraction at any observed λ², exceeds p0_physical_max (each p0 is a
    fraction of the total Stokes I, so they add).

    Args:
        params: Parameter values (Cartesian a, b)
        model: CompositeModel (its parameters are overwritten)
        data: PolarizationData
        param_names: Name of each parameter
        p0_physical_max: Largest p0 allowed, per component and in total
        lambda_sq_ref: If set, the sampled (a, b) are referenced to this λ² (m²)
            by the Faraday rotation alone, and rotated back to each
            component's own amplitude before the model is evaluated

    Returns:
        ln L, or -inf for disallowed parameters
    """
    try:
        try:
            update_model_from_params(model, params, param_names,
                                     lambda_sq_ref=lambda_sq_ref)
        except Exception:
            return -np.inf

        # Physical constraint: each component, and the sum of all components,
        # must stay <= p0_physical_max. A power-law component's fraction changes
        # across the band, so the sum is checked at every observed λ²; the
        # per-component check still covers a power law at its own λ²_0.
        p_total = 0.0
        for comp in model.components:
            p0 = np.sqrt(comp.a**2 + comp.b**2)
            if p0 > p0_physical_max:
                return -np.inf
            if isinstance(comp, ThinPowerLawComponent):
                p_total = p_total + p0 * (data.lambda_sq / comp.lambda_sq_0) ** (-comp.beta / 2.0)
            else:
                p_total = p_total + p0
        if np.max(p_total) > p0_physical_max:
            return -np.inf

        # Compute model prediction
        P_model = model.compute_polarization(data.lambda_sq)
        Q_model = P_model.real
        U_model = P_model.imag

        if not np.all(np.isfinite(Q_model)) or not np.all(np.isfinite(U_model)):
            return -np.inf

        sigma_Q = data.Q_err
        sigma_U = data.U_err

        chi2_Q = np.sum((data.Q - Q_model)**2 / sigma_Q**2)
        chi2_U = np.sum((data.U - U_model)**2 / sigma_U**2)

        log_norm_Q = np.sum(np.log(2 * np.pi * sigma_Q**2))
        log_norm_U = np.sum(np.log(2 * np.pi * sigma_U**2))

        return -0.5 * (chi2_Q + chi2_U + log_norm_Q + log_norm_U)

    except Exception:
        return -np.inf


def update_model_from_params(model: CompositeModel, params, param_names, lambda_sq_ref=None):
    """
    Set the model's component parameters from a parameter vector (in place).

    Names can be indexed ('component_0_a') or use the component name ('S1_a');
    amplitudes are always Cartesian (a, b).

    Args:
        model: CompositeModel to update
        params: Parameter values
        param_names: Name of each parameter, e.g. 'S1_a' or 'component_0_a'
        lambda_sq_ref: If set, each component's sampled (a, b) are referenced
            to this λ² (m²) by the Faraday rotation alone, A_ref = A R with
            R = exp(2iφλ²_ref) and φ = phi_rm or phi_peak (see the components'
            compute_frame_rotation); |R| = 1, so p0 is unchanged
    """
    # Build a mapping from component name/index to component object
    comp_map = {}
    comp_name_list = []
    for i, comp in enumerate(model.components):
        comp_name = comp.name if comp.name else f'component_{i}'
        comp_map[comp_name] = comp
        comp_map[f'component_{i}'] = comp  # Also support index-based lookup
        comp_name_list.append(comp_name)

    # Parse parameter names and group by component
    param_dict = {}

    # Extract tied_phi_rm if present
    tied_phi_rm_value = None
    if 'tied_phi_rm' in param_names:
        idx = param_names.index('tied_phi_rm')
        tied_phi_rm_value = params[idx]

    # Component parameter suffixes (Cartesian form)
    param_suffixes = ['_a', '_b', '_phi_rm', '_phi_peak', '_sigma_phi', '_N', '_beta']

    non_component_params = ['tied_phi_rm']

    for name, value in zip(param_names, params):
        if name in non_component_params:
            continue

        # Find which parameter suffix matches
        comp_identifier = None
        param_name = None

        for suffix in param_suffixes:
            if name.endswith(suffix):
                comp_identifier = name[:-len(suffix)]
                param_name = suffix[1:]  # Remove leading underscore
                break

        if comp_identifier is None or param_name is None:
            raise ValueError(f"Could not parse parameter name: {name}")

        if comp_identifier not in param_dict:
            param_dict[comp_identifier] = {}
        param_dict[comp_identifier][param_name] = value

    # Update each component
    for comp_identifier, comp_params in param_dict.items():
        if comp_identifier not in comp_map:
            raise ValueError(
                f"Component '{comp_identifier}' not found in model. "
                f"Available components: {comp_name_list}"
            )

        comp = comp_map[comp_identifier]

        if isinstance(comp, ThinPowerLawComponent):
            comp.beta = comp_params['beta']
            if tied_phi_rm_value is not None:
                comp.phi_rm = tied_phi_rm_value
            else:
                comp.phi_rm = comp_params['phi_rm']
            comp.a = comp_params['a']
            comp.b = comp_params['b']
            if lambda_sq_ref is not None:
                R = comp.compute_frame_rotation(lambda_sq_ref)
                A_int = (comp_params['a'] + 1j * comp_params['b']) / R
                comp.a = A_int.real
                comp.b = A_int.imag

        elif isinstance(comp, ThinComponent):
            if tied_phi_rm_value is not None:
                comp.phi_rm = tied_phi_rm_value
            else:
                comp.phi_rm = comp_params['phi_rm']
            comp.a = comp_params['a']
            comp.b = comp_params['b']
            if lambda_sq_ref is not None:
                R = comp.compute_frame_rotation(lambda_sq_ref)
                A_int = (comp_params['a'] + 1j * comp_params['b']) / R
                comp.a = A_int.real
                comp.b = A_int.imag

        elif isinstance(comp, ThickComponent):
            comp.phi_peak = comp_params['phi_peak']
            comp.sigma_phi = comp_params['sigma_phi']
            comp.N = comp_params['N']
            comp.a = comp_params['a']
            comp.b = comp_params['b']
            if lambda_sq_ref is not None:
                R = comp.compute_frame_rotation(lambda_sq_ref)
                A_int = (comp_params['a'] + 1j * comp_params['b']) / R
                comp.a = A_int.real
                comp.b = A_int.imag


# =============================================================================
# PRIOR TRANSFORM WITH ORDERING
# =============================================================================

def ordered_phi_uniform(u_block, phi_min, phi_max):
    """
    K ordered draws from a uniform prior (order statistics, by sorting).

    Args:
        u_block: K unit-cube values in [0, 1]
        phi_min: Lower bound
        phi_max: Upper bound

    Returns:
        K values with phi[0] <= phi[1] <= ... <= phi[K-1]
    """
    v = np.sort(u_block)
    return phi_min + (phi_max - phi_min) * v


def ordered_phi_gaussian(u_block, mu, sigma):
    """
    K ordered draws from a Gaussian prior (order statistics: sort, then inverse CDF).

    Args:
        u_block: K unit-cube values in [0, 1]
        mu: Mean
        sigma: Standard deviation

    Returns:
        K values with phi[0] <= phi[1] <= ... <= phi[K-1]
    """
    from scipy.special import erfinv

    # Clip to avoid +/- inf at exactly 0 or 1
    eps = 1e-15
    v = np.sort(np.clip(u_block, eps, 1.0 - eps))

    # Stable normal PPF via erfinv
    # norm_ppf(p) = sqrt(2) * erfinv(2*p - 1)
    z = np.sqrt(2.0) * erfinv(2.0 * v - 1.0)

    return mu + sigma * z


def ordered_phi_log_uniform(u_block, pmin, pmax):
    """
    K ordered draws from a log-uniform prior (order statistics: sort, then inverse CDF).

    Args:
        u_block: K unit-cube values in [0, 1]
        pmin: Lower bound (> 0)
        pmax: Upper bound (> pmin)

    Returns:
        K values with phi[0] <= phi[1] <= ... <= phi[K-1]
    """
    v = np.sort(u_block)
    log_pmin = np.log(pmin)
    log_pmax = np.log(pmax)
    return np.exp(log_pmin + v * (log_pmax - log_pmin))


def ordered_phi_truncated_gaussian(u_block, mu, sigma, pmin, pmax):
    """
    K ordered draws from a truncated Gaussian prior (order statistics: sort, then inverse CDF).

    Args:
        u_block: K unit-cube values in [0, 1]
        mu: Mean of the underlying Gaussian
        sigma: Standard deviation of the underlying Gaussian
        pmin: Lower truncation bound
        pmax: Upper truncation bound

    Returns:
        K values with phi[0] <= phi[1] <= ... <= phi[K-1]
    """
    # Clip to avoid edge case issues at exactly 0 or 1
    eps = 1e-15
    u_clipped = np.clip(u_block, eps, 1.0 - eps)
    v = np.sort(u_clipped)
    a = (pmin - mu) / sigma
    b = (pmax - mu) / sigma
    return stats.truncnorm.ppf(v, a, b, loc=mu, scale=sigma)


def _exchangeable_prior_view(comp_priors, comp_type, tie_phi_rm):
    """
    The part of a component's prior that decides whether it's interchangeable
    with another component of the same type.

    A per-component phi_rm is ignored when phi_rm is tied (the shared
    'tied_phi_rm' prior is used instead).

    Args:
        comp_priors: The component's priors dict
        comp_type: The component class
        tie_phi_rm: Whether phi_rm is tied

    Returns:
        The comparable part of comp_priors
    """
    if tie_phi_rm and comp_type in (ThinComponent, ThinPowerLawComponent):
        return {k: v for k, v in comp_priors.items() if k != 'phi_rm'}
    return comp_priors


def _analyze_ordering_requirements(model: CompositeModel, priors, tie_phi_rm=False):
    """
    Find the groups of interchangeable components and how to order each one.

    Ordering only removes label switching, which only exists between
    components whose priors are identical in every parameter (same type, same
    p0/psi_0 spec, same phi/sigma_phi/N/beta priors). Each such group is
    ordered by its Faraday-depth parameter (beta for tied power-law
    components) with an exact order-statistics transform in the prior. A
    component whose prior differs from the others of its type (e.g. S1 pinned
    to the ISM RM) is already identified by that prior and is never ordered,
    so no configuration of the other components is excluded.

    Args:
        model: CompositeModel
        priors: Priors dict
        tie_phi_rm: Whether phi_rm is tied (tied power-law components are
            ordered by beta)

    Returns:
        Dict keyed by (component_type, param_name, member_indices), e.g.
            (ThinComponent, 'phi_rm', (1, 2)): {'needs_ordering': True,
                'method': 'uniform', 'params': {...}, 'components': [1, 2]}
            (ThinComponent, 'phi_rm', (0,)): {'needs_ordering': False,
                'method': None, 'params': None, 'components': [0]}
    """
    # Interchangeable groups: [comp_type, param_name, prior_view, member indices]
    groups = []

    for i, comp in enumerate(model.components):
        comp_key = comp.name if comp.name else f'component_{i}'
        comp_type = type(comp)

        if comp_key in priors:
            comp_priors = priors[comp_key]
        elif f'component_{i}' in priors:
            comp_priors = priors[f'component_{i}']
        else:
            continue

        # Orderable parameter for this component type (beta when phi_rm is tied)
        if comp_type == ThinComponent:
            param_name = None if tie_phi_rm else 'phi_rm'
        elif comp_type == ThinPowerLawComponent:
            param_name = 'beta' if tie_phi_rm else 'phi_rm'
        elif comp_type == ThickComponent:
            param_name = 'phi_peak'
        else:
            param_name = None
        if param_name is None or param_name not in comp_priors:
            continue

        view = _exchangeable_prior_view(comp_priors, comp_type, tie_phi_rm)
        for group in groups:
            if group[0] is comp_type and group[1] == param_name and group[2] == view:
                group[3].append(i)
                break
        else:
            groups.append([comp_type, param_name, view, [i]])

    config = {}
    for comp_type, param_name, view, members in groups:
        prior_type, params = validate_prior_spec(view[param_name])
        entry = {'needs_ordering': False, 'method': None, 'params': None,
                 'components': members}

        # Identical fixed values leave nothing to order
        if len(members) > 1 and prior_type != 'fixed':
            entry['needs_ordering'] = True
            entry['method'] = prior_type
            if prior_type == 'uniform':
                entry['params'] = {'phi_min': params[0], 'phi_max': params[1]}
            elif prior_type == 'gaussian':
                entry['params'] = {'mu': params[0], 'sigma': params[1]}
            elif prior_type == 'log_uniform':
                entry['params'] = {'pmin': params[0], 'pmax': params[1]}
            elif prior_type == 'truncated_gaussian':
                entry['params'] = {'mu': params[0], 'sigma': params[1],
                                   'pmin': params[2], 'pmax': params[3]}
            else:
                raise ValueError(
                    f"No order-statistics transform for prior type '{prior_type}' "
                    f"({comp_type.__name__}.{param_name})"
                )

        config[(comp_type, param_name, tuple(members))] = entry

    return config


def _build_peaked_angle_ppf(k, peak_angle=0.0, n_grid=100_000):
    """
    Inverse CDF of the peaked psi_0 prior, f(θ) ∝ exp(k cos(4(θ - peak_angle))).

    The prior peaks at peak_angle and peak_angle ± 90°, with troughs at
    ± 45°; k = 0 is uniform and larger k concentrates more mass at the peaks.
    The CDF is tabulated once, so each draw is an interpolation.

    Args:
        k: Concentration (see PSI_0_PEAKED_K)
        peak_angle: Angle of the peak (rad)
        n_grid: Number of grid points in the tabulated CDF

    Returns:
        Function mapping u in [0, 1] to θ in [-π/2, π/2) (rad)
    """
    from scipy.interpolate import interp1d

    theta = np.linspace(-np.pi / 2, np.pi / 2, n_grid, endpoint=False)
    log_p = k * np.cos(4 * (theta - peak_angle))
    p = np.exp(log_p - log_p.max())
    cdf = np.cumsum(p)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return interp1d(cdf, theta, bounds_error=False,
                    fill_value=(theta[0], theta[-1]))


def _find_phi_center_source(param_info_free, param_info_full, comp_idx, phi_param_name,
                            tie_phi_rm, comp_type):
    """
    Where a component's Faraday-depth centre (phi_rm or phi_peak) gets its value.

    Used to shift a peaked psi_0 prior from the λ²_ref sampling frame to the
    intrinsic (λ² = 0) frame at sample time: intrinsic peak = configured peak
    + phi_center λ²_ref (see PriorTransform.__call__).

    Args:
        param_info_free: Info dicts of the free parameters
        param_info_full: Info dicts of all parameters
        comp_idx: Component index
        phi_param_name: 'phi_rm' or 'phi_peak'
        tie_phi_rm: Whether phi_rm is tied
        comp_type: Component type name

    Returns:
        ('free', free_idx) if it's params_free[free_idx], ('fixed', value) if
        it's fixed, or (None, 0.0) if not found (then no shift is applied)
    """
    target_name = 'tied_phi_rm' if (tie_phi_rm and comp_type in
                                     ('ThinComponent', 'ThinPowerLawComponent')) else None

    if target_name is not None:
        for j, info in enumerate(param_info_free):
            if info['name'] == target_name:
                return ('free', j)
        for info in param_info_full:
            if info['name'] == target_name and info['is_fixed']:
                return ('fixed', info['fixed_value'])
        return (None, 0.0)

    for j, info in enumerate(param_info_free):
        if info['component_idx'] == comp_idx and info['param_name'] == phi_param_name:
            return ('free', j)
    for info in param_info_full:
        if info['component_idx'] == comp_idx and info['param_name'] == phi_param_name and info['is_fixed']:
            return ('fixed', info['fixed_value'])
    return (None, 0.0)


class PriorTransform:
    """
    Map dynesty's unit cube to the free physical parameters.

    Only free parameters are sampled; fixed ones are inserted at their
    positions afterwards. Picklable, for multiprocessing.

    Args:
        model: CompositeModel
        priors: Priors dict (may include fixed parameters)
        enforce_ordering: Order interchangeable components (see
            _analyze_ordering_requirements)
        tie_phi_rm: Share one phi_rm between all thin / power-law components
        lambda_sq_ref: If set, peaked psi_0 priors are shifted by
            phi_center λ²_ref (phi_center = that component's phi_rm / phi_peak,
            drawn in the same call), so the configured peak is the intrinsic
            (λ² = 0) angle rather than the λ²_ref one
        data: PolarizationData; needed by jeffreys sigma_phi priors on
            'observation' channels, and used to check a grid file covers its λ²
    """

    def __init__(self, model: CompositeModel, priors, enforce_ordering=True, tie_phi_rm=False,
                 lambda_sq_ref=None, data: PolarizationData = None):
        self.lambda_sq_ref = lambda_sq_ref

        # Full parameter info
        self.param_info_full = _build_param_info(model, priors, tie_phi_rm=tie_phi_rm)

        # Free and fixed parameters, and where each free one sits in the full vector
        self.param_info_free = [p for p in self.param_info_full if not p['is_fixed']]
        self.free_to_full = [i for i, p in enumerate(self.param_info_full)
                             if not p['is_fixed']]
        self.fixed_params = {i: p['fixed_value']
                            for i, p in enumerate(self.param_info_full)
                            if p['is_fixed']}

        # Periodic parameters for dynesty: b of components whose psi_0 spans the full circle
        self.periodic = []
        for i, info in enumerate(self.param_info_free):
            if info.get('is_polar_conversion', False) and info['param_name'] == 'b':
                polar_spec = info['prior_spec']
                psi_0_bounds = polar_spec['psi_0_bounds']
                if _psi_range_is_full(psi_0_bounds):
                    self.periodic.append(i)

        # Peaked psi_0 priors: one inverse CDF tabulated at peak_angle = 0. The configured
        # peaked_angle_deg and the phi_center * lambda_sq_ref shift are both added to its
        # output at sample time (the density is f(theta - peak_angle), so shifting the peak
        # shifts the draws), so the 100k-point table is never rebuilt per sample.
        self._psi_ppf = {}
        self._psi_peak_static = {}   # free-index of 'b' -> configured static peak, radians
        self._psi_peak_source = {}   # free-index of 'b' -> ('free', idx) | ('fixed', value) | (None, 0.0)
        for i, info in enumerate(self.param_info_free):
            if info.get('is_polar_conversion', False) and info['param_name'] == 'b':
                polar_spec = info['prior_spec']
                psi_0_bounds = polar_spec['psi_0_bounds']
                angle_prior = psi_0_bounds[2] if len(psi_0_bounds) == 3 else 'uniform'
                if angle_prior == 'peaked':
                    peaked_k     = polar_spec.get('peaked_k', PSI_0_PEAKED_K)
                    peaked_angle = np.deg2rad(polar_spec.get('peaked_angle_deg', 0.0))
                    self._psi_ppf[i] = _build_peaked_angle_ppf(peaked_k, peak_angle=0.0)
                    self._psi_peak_static[i] = peaked_angle

                    comp_idx = info['component_idx']
                    comp_type = info['component_type']
                    phi_param_name = 'phi_peak' if comp_type == 'ThickComponent' else 'phi_rm'
                    self._psi_peak_source[i] = _find_phi_center_source(
                        self.param_info_free, self.param_info_full,
                        comp_idx, phi_param_name, tie_phi_rm, comp_type
                    )

        self.enforce_ordering = enforce_ordering
        self.model = model
        self.tie_phi_rm = tie_phi_rm

        # Ordering groups (identical-prior components only; applied exactly by
        # order statistics in __call__)
        if enforce_ordering:
            self.ordering_config = _analyze_ordering_requirements(model, priors, tie_phi_rm)
        else:
            self.ordering_config = {}

        # Index maps of the ordered parameters (for fast lookup in __call__)
        self._build_ordering_indices()

        # Jeffreys sigma_phi priors, keyed by free index; one table per distinct setting
        self._jeffreys = self._build_jeffreys_priors(data)

        # Jeffreys sigma_phi is drawn after N: free index -> ('free', free index of N)
        # or ('fixed', N value)
        self._sigma_N_source = {}
        full_to_free = {full: free for free, full in enumerate(self.free_to_full)}
        for i in self._jeffreys:
            N_full, N_info = self._N_info(self.param_info_free[i]['component_idx'])
            if N_info['is_fixed']:
                self._sigma_N_source[i] = ('fixed', N_info['fixed_value'])
            else:
                self._sigma_N_source[i] = ('free', full_to_free[N_full])

    @property
    def jeffreys_priors(self):
        """{sigma_phi parameter name: JeffreysSigmaPrior} for the Jeffreys sigma_phi priors."""
        return {self.param_info_free[i]['name']: prior for i, prior in self._jeffreys.items()}

    def _N_info(self, comp_idx):
        """(full index, info) of a ThickComponent's N parameter."""
        for full_idx, info in enumerate(self.param_info_full):
            if info['component_idx'] == comp_idx and info['param_name'] == 'N':
                return full_idx, info
        raise ValueError(f"No N parameter for component {comp_idx}")

    def _build_jeffreys_priors(self, data):
        """
        JeffreysSigmaPrior for every free sigma_phi with a jeffreys prior.

        Args:
            data: PolarizationData, or None

        Returns:
            {free index: JeffreysSigmaPrior}
        """
        built = {}
        cache = {}
        for i, info in enumerate(self.param_info_free):
            spec = info['prior_spec']
            if info['param_name'] != 'sigma_phi' or spec[0] != 'jeffreys':
                continue
            _, sigma_max, channels = spec

            _, N_info = self._N_info(info['component_idx'])
            if N_info['is_fixed']:
                N_bounds = (N_info['fixed_value'], N_info['fixed_value'])
            else:
                N_bounds = _get_prior_bounds(N_info['prior_spec'])

            key = (float(sigma_max), str(channels), tuple(float(n) for n in N_bounds))
            if key not in cache:
                if str(channels) == 'observation':
                    if data is None:
                        raise ValueError(
                            f"{info['name']}: a jeffreys prior on 'observation' channels "
                            f"needs the data"
                        )
                    err_sq = data.Q_err**2 + data.U_err**2
                    if np.any(err_sq <= 0):
                        raise ValueError(
                            f"{info['name']}: a jeffreys prior on 'observation' channels "
                            f"needs Q_err and U_err > 0 in every channel"
                        )
                    lambda_sq, weights = data.lambda_sq, 2.0 / err_sq
                else:
                    lambda_sq, weights = load_lambda_sq_grid(channels)
                    if data is not None:
                        lo, hi = lambda_sq.min(), lambda_sq.max()
                        tol = 1e-3 * (hi - lo)
                        if data.lambda_sq.min() < lo - tol or data.lambda_sq.max() > hi + tol:
                            raise ValueError(
                                f"{info['name']}: data λ² [{data.lambda_sq.min():.4f}, "
                                f"{data.lambda_sq.max():.4f}] m² is outside the grid file's "
                                f"[{lo:.4f}, {hi:.4f}] m² ({channels})"
                            )
                cache[key] = JeffreysSigmaPrior(lambda_sq, weights, N_bounds, sigma_max,
                                                channels=channels)
            built[i] = cache[key]
        return built

    def _build_ordering_indices(self):
        """
        Free-parameter indices of each ordering group.

        Sets self.ordering_indices = {group_key: [free indices]}, one entry per
        group from _analyze_ordering_requirements, keyed (type, param, member
        components).
        """
        self.ordering_indices = {}

        for group_key in self.ordering_config.keys():
            self.ordering_indices[group_key] = []

        # Collect the free-parameter indices
        for i, info in enumerate(self.param_info_free):
            comp_idx = info['component_idx']
            param_name = info['param_name']

            if comp_idx is None:   # not a component parameter (e.g. tied_phi_rm)
                continue

            # Component type
            comp = self.model.components[comp_idx]
            comp_type = type(comp)

            # Add it to the ordering group (if any) that contains this component
            for group_key in self.ordering_indices:
                if group_key[:2] == (comp_type, param_name) and comp_idx in group_key[2]:
                    self.ordering_indices[group_key].append(i)

    def __call__(self, u):
        """
        Map a unit-cube point to the free physical parameters.

        Handles Cartesian (a, b) and polar (p0, psi_0) -> (a, b) priors, and the
        order-statistics transforms of ordered phi_rm / phi_peak groups.

        Args:
            u: Point in [0, 1]^n_free

        Returns:
            The free physical parameters (n_free)
        """
        params_free = np.zeros(len(self.param_info_free))
        transformed = np.zeros(len(self.param_info_free), dtype=bool)   # set so far

        # STEP 1: Ordered groups, by order statistics
        for group_key, indices in self.ordering_indices.items():
            config = self.ordering_config.get(group_key, {})

            if (config.get('needs_ordering', False) and
                config.get('method') in ['uniform', 'gaussian', 'log_uniform', 'truncated_gaussian'] and
                len(indices) > 0):

                u_block = u[indices]
                method = config['method']
                params = config['params']

                if method == 'uniform':
                    ordered_values = ordered_phi_uniform(u_block, params['phi_min'], params['phi_max'])
                elif method == 'gaussian':
                    ordered_values = ordered_phi_gaussian(u_block, params['mu'], params['sigma'])
                elif method == 'log_uniform':
                    ordered_values = ordered_phi_log_uniform(u_block, params['pmin'], params['pmax'])
                elif method == 'truncated_gaussian':
                    ordered_values = ordered_phi_truncated_gaussian(
                        u_block, params['mu'], params['sigma'], params['pmin'], params['pmax'])

                # Insert the ordered values
                for i, idx in enumerate(indices):
                    params_free[idx] = ordered_values[i]
                    transformed[idx] = True

        # STEP 2: Any phi_rm / phi_peak / tied_phi_rm needed to shift a peaked psi_0
        # prior into the intrinsic frame (see _psi_peak_source in __init__); must come
        # before STEP 3 computes psi_0. Skips any already set by STEP 1.
        for source_kind, source_ref in self._psi_peak_source.values():
            if source_kind == 'free' and not transformed[source_ref]:
                pre_info = self.param_info_free[source_ref]
                params_free[source_ref] = _transform_parameter(u[source_ref], pre_info['prior_spec'])
                transformed[source_ref] = True

        # STEP 3: Polar (p0, psi_0) -> (a, b) pairs, transformed together
        i = 0
        while i < len(self.param_info_free):
            info = self.param_info_free[i]

            if info.get('is_polar_conversion', False) and info['param_name'] == 'a':
                # Found 'a' with polar_conversion, next should be 'b'
                if i + 1 >= len(self.param_info_free):
                    raise ValueError(f"Parameter '{info['name']}' has polar_conversion but no 'b' follows")

                info_b = self.param_info_free[i + 1]
                if not (info_b.get('is_polar_conversion', False) and info_b['param_name'] == 'b'):
                    raise ValueError(f"Parameter '{info['name']}' (a) must be followed by 'b'")

                # Both 'a' and 'b' share the same polar_conversion spec
                polar_spec = info['prior_spec']
                p0_bounds = polar_spec['p0_bounds']
                psi_0_bounds = polar_spec['psi_0_bounds']

                p0_min, p0_max = p0_bounds[0], p0_bounds[1]
                distribution = p0_bounds[2] if len(p0_bounds) == 3 else 'radial_uniform'
                psi_0_min, psi_0_max = psi_0_bounds[0], psi_0_bounds[1]

                # Sample p0 based on distribution type
                if distribution == 'radial_uniform':
                    # Uniform in radius; any p0 is equally likely
                    p0 = p0_min + (p0_max - p0_min) * u[i]

                elif distribution == 'log_uniform':
                    # Log uniform in radius; smaller p0 values are more likely
                    log_p0 = np.log(p0_min) + u[i] * (np.log(p0_max) - np.log(p0_min))
                    p0 = np.exp(log_p0)

                elif distribution == 'area_uniform':
                    # Uniform in area; any (Q, U) is equally likely
                    # Jacobian: |∂(Q,U)/∂(p0,ψ)| = 2p0
                    # CDF: F(p0) = (p0² - p_min²) / (p_max² - p_min²)
                    # Inverse CDF: p0 = sqrt(u * (p_max² - p_min²) + p_min²)
                    p0_sq = u[i] * (p0_max**2 - p0_min**2) + p0_min**2
                    p0 = np.sqrt(p0_sq)

                else:
                    raise ValueError(f"Unknown distribution: {distribution}")

                # Sample psi_0 (full circle, or the bounded wedge as given)
                if _psi_range_is_full(psi_0_bounds):
                    angle_prior = psi_0_bounds[2] if len(psi_0_bounds) == 3 else 'uniform'
                    if angle_prior == 'peaked' and (i + 1) in self._psi_ppf:
                        base_psi = float(self._psi_ppf[i + 1](u[i + 1]))
                        shift = self._psi_peak_static[i + 1]
                        if self.lambda_sq_ref is not None:
                            source_kind, source_ref = self._psi_peak_source[i + 1]
                            if source_kind == 'free':
                                phi_center = params_free[source_ref]
                            elif source_kind == 'fixed':
                                phi_center = source_ref
                            else:
                                phi_center = 0.0
                            shift += phi_center * self.lambda_sq_ref
                        # psi_0 is pi-periodic; wrap into [-pi/2, pi/2)
                        psi_0 = ((base_psi + shift + np.pi / 2) % np.pi) - np.pi / 2
                    else:
                        psi_0 = np.pi * (u[i + 1] - 0.5)
                else:
                    # Bounded wedge
                    psi_0 = psi_0_min + (psi_0_max - psi_0_min) * u[i + 1]

                # Convert to Cartesian
                a = p0 * np.cos(2 * psi_0)
                b = p0 * np.sin(2 * psi_0)

                params_free[i] = a
                params_free[i + 1] = b
                transformed[i] = True
                transformed[i + 1] = True

                i += 2  # Skip the 'b' we just processed
            else:
                i += 1

        # STEP 4: sigma_phi. Jeffreys priors depend on N, so those are drawn in STEP 6
        # once N is known
        for i, info in enumerate(self.param_info_free):
            if (not transformed[i] and info['name'].endswith('_sigma_phi')
                    and i not in self._sigma_N_source):
                params_free[i] = _transform_parameter(u[i], info['prior_spec'])
                transformed[i] = True

        # STEP 5: Everything else (including N)
        for i, info in enumerate(self.param_info_free):
            if not transformed[i] and i not in self._sigma_N_source:
                params_free[i] = _transform_parameter(u[i], info['prior_spec'])
                transformed[i] = True

        # STEP 6: Jeffreys sigma_phi, given N
        for sigma_idx, (source, value) in self._sigma_N_source.items():
            N_value = params_free[value] if source == 'free' else value
            params_free[sigma_idx] = self._jeffreys[sigma_idx].ppf(u[sigma_idx], N_value)
            transformed[sigma_idx] = True

        # Ordering holds by construction (order statistics), so the likelihood never
        # checks it. Always return finite values: NaNs corrupt dynesty's bounding geometry.
        return params_free   # free parameters only (dynesty samples n_free dimensions)


def create_prior_transform(model: CompositeModel, priors, enforce_ordering=True, tie_phi_rm=False,
                           lambda_sq_ref=None, data: PolarizationData = None):
    """
    Prior transform for dynesty (unit cube -> physical parameters).

    Args:
        model: CompositeModel
        priors: Priors dict
        enforce_ordering: Order interchangeable components
        tie_phi_rm: Share one phi_rm between all thin / power-law components
        lambda_sq_ref: Reference λ² for peaked psi_0 priors (see PriorTransform)
        data: PolarizationData, for jeffreys sigma_phi priors (see PriorTransform)

    Returns:
        PriorTransform (picklable, for multiprocessing)
    """
    return PriorTransform(model, priors, enforce_ordering, tie_phi_rm, lambda_sq_ref, data)


# =============================================================================
# FIT SETUP
# =============================================================================

class FitSetup:
    """
    Everything a fit needs: the model, its priors and the data, checked for consistency.

    Args:
        model: CompositeModel to fit
        priors: Priors dict, keyed by component name or index
        data: PolarizationData to fit
        enforce_ordering: Order interchangeable components
        p0_physical_max: Largest p0 allowed, per component and in total
        tie_phi_rm: Share one phi_rm between all thin / power-law components
        lambda_sq_ref: Reference λ² (m²) for sampling psi_0 (Faraday rotation
            removed; p0 unchanged) and for power-law λ²₀; None -> λ² = 0
            (power-law λ²₀ = 0.05 m²)

    Raises:
        ValueError: If the model, priors and data are inconsistent
    """

    def __init__(self, model: CompositeModel, priors, data: PolarizationData, enforce_ordering=True,
                 p0_physical_max=0.7, tie_phi_rm=False, lambda_sq_ref=None):
        # Validate p0_physical_max
        if p0_physical_max <= 0:
            raise ValueError(f"p0_physical_max must be > 0, got {p0_physical_max}")

        self.model = model
        self.data = data
        self.enforce_ordering = enforce_ordering
        self.p0_physical_max = p0_physical_max
        self.tie_phi_rm = tie_phi_rm
        self.lambda_sq_ref = lambda_sq_ref
        # Marks fits made with the rotation-only reference frame and identical-prior
        # ordering; load_results() warns when re-loading results made before this
        self.ref_frame_convention = 'phase'
        if lambda_sq_ref is not None:
            print(f"Reference-band parameterisation active: λ²_ref = {lambda_sq_ref:.4f} m² "
                  f"(ψ₀ referenced to λ²_ref by Faraday rotation only; p₀ unchanged)")

        # Set power-law λ²₀ where not already set
        self._setup_power_law_reference()

        # Validate RM tying, if enabled
        if self.tie_phi_rm:
            self._validate_rm_tying()

        # Re-key the priors by component name, then validate everything
        self.priors = self._normalize_priors(priors)
        self.validate()

        self.ndim = get_ndim(model, tie_phi_rm=tie_phi_rm)   # reduced below if parameters are fixed
        self.component_names = self._get_component_names()

        # The prior transform defines the parameter names
        self.prior_transform = create_prior_transform(
            model, self.priors, enforce_ordering=enforce_ordering, tie_phi_rm=tie_phi_rm,
            lambda_sq_ref=self.lambda_sq_ref, data=self.data
        )
        self.param_names = [p['name'] for p in self.prior_transform.param_info_full]

        # Free vs fixed parameters (updates self.ndim)
        self._parse_fixed_params()

        # Report fixed parameters, if any
        if len(self.fixed_params) > 0:
            print("\n" + "="*70)
            print("FIXED PARAMETERS")
            print("="*70)
            for idx, value in self.fixed_params.items():
                param_name = self.param_names[idx]
                print(f"  {param_name:20s} = {value:.6g}")
            print(f"\nTotal: {len(self.fixed_params)} fixed, {self.ndim} free parameters")
            print("="*70)

        # Report periodic boundaries, if any
        if len(self.prior_transform.periodic) > 0:
            print("\n" + "="*70)
            print("PERIODIC BOUNDARIES")
            print("="*70)
            for idx in self.prior_transform.periodic:
                # Which component this parameter belongs to
                param_info = self.prior_transform.param_info_free[idx]
                comp_idx = param_info['component_idx']
                comp = self.model.components[comp_idx]
                comp_name = comp.name if comp.name else f'component_{comp_idx}'
                print(f"  Unit cube index {idx} (samples psi_0 for {comp_name})")
            print(f"\nTotal: {len(self.prior_transform.periodic)} periodic dimensions")
            print("="*70)

        # Report ordering strategy
        if enforce_ordering:
            ordering_config = self.prior_transform.ordering_config

            # Is any ordering needed?
            any_ordering = any(cfg['needs_ordering'] for cfg in ordering_config.values())

            # Components left unordered because their prior differs from the
            # others of the same type (the prior already identifies them)
            n_same_type = {}
            for comp_type, param_name, members in ordering_config:
                n_same_type[comp_type] = n_same_type.get(comp_type, 0) + len(members)
            unordered = [self.component_names[members[0]]
                         for comp_type, param_name, members in ordering_config
                         if len(members) == 1 and n_same_type[comp_type] > 1]

            if any_ordering or unordered:
                print("\n" + "="*70)
                print("ORDERING STRATEGY")
                print("="*70)

                for (comp_type, param_name, members), config in ordering_config.items():
                    if config['needs_ordering']:
                        chain = ' <= '.join(f"{self.component_names[m]}.{param_name}"
                                            for m in members)
                        print(f"  {chain}: order-statistics prior ({config['method']}), "
                              f"exact, applied in the prior transform")

                if unordered:
                    print(f"  Not ordered (prior differs from the other components of "
                          f"its type, so it is already identifiable): {', '.join(unordered)}")

                print("="*70)

    def _setup_power_law_reference(self):
        """
        Set λ²₀ of any ThinPowerLawComponent that doesn't have one.

        λ²₀ = lambda_sq_ref when given (so power-law p0 is quoted at the
        reference band), else 0.05 m². The reference frame is a pure Faraday
        rotation for every component, so this only sets where p0 is defined,
        not the p0 prior.
        """
        if self.lambda_sq_ref == 0.0 and any(isinstance(c, ThinPowerLawComponent) for c in self.model.components):
            sys.exit(
                "FitSetup: lambda_sq_ref=0.0 is invalid for models with a ThinPowerLawComponent — "
                "it would set that component's lambda_sq_0=0.0, making "
                "spectral_factor = (lambda_sq/lambda_sq_0)**(-beta/2) singular at every data "
                "point, not just at the reference wavelength. Use lambda_sq_ref=None "
                "(lambda_sq_0 then defaults to 0.05 m²) or an explicit non-zero reference "
                "wavelength instead."
            )

        if self.lambda_sq_ref is not None:
            lambda_sq_0 = self.lambda_sq_ref
        else:
            lambda_sq_0 = 0.05

        for comp in self.model.components:
            if isinstance(comp, ThinPowerLawComponent):
                if comp.lambda_sq_0 is None:
                    comp.lambda_sq_0 = lambda_sq_0
                    comp_name = comp.name if comp.name else "unnamed"
                    print(f"Set λ²₀ = {lambda_sq_0:.6f} m² for ThinPowerLawComponent '{comp_name}'")

    def _validate_rm_tying(self):
        """
        Check tie_phi_rm makes sense for this model.

        Needs at least one thin / power-law component, and with
        enforce_ordering every component must be a ThinPowerLawComponent.
        Warns if there are thick components (tying may not be physically
        meaningful) or per-component phi_rm priors (ignored when tied).
        """
        # Count the component types
        thin_components = []
        powerlaw_components = []
        thick_components = []

        for i, comp in enumerate(self.model.components):
            comp_name = comp.name if comp.name else f'component_{i}'
            if isinstance(comp, ThinPowerLawComponent):
                powerlaw_components.append((i, comp_name, comp))
            elif isinstance(comp, ThinComponent):
                thin_components.append((i, comp_name, comp))
            elif isinstance(comp, ThickComponent):
                thick_components.append((i, comp_name, comp))

        n_tieable = len(thin_components) + len(powerlaw_components)
        n_powerlaw = len(powerlaw_components)
        n_thick = len(thick_components)

        # Check there are components to tie
        if n_tieable == 0:
            raise ValueError(
                "tie_phi_rm=True requires at least one ThinComponent or ThinPowerLawComponent. "
                f"Model has {n_thick} ThickComponent(s) only."
            )

        # With tied phi_rm, ordering is by beta, which only power-law components have
        if self.enforce_ordering:
            n_total = len(self.model.components)
            if n_powerlaw != n_total:
                raise ValueError(
                    "tie_phi_rm=True AND enforce_ordering=True requires ALL components "
                    f"to be ThinPowerLawComponent for beta ordering. "
                    f"Found: {n_powerlaw} ThinPowerLawComponent, {len(thin_components)} ThinComponent, "
                    f"{n_thick} ThickComponent. Convert all to ThinPowerLawComponent."
                )
            print(f"\nBeta ordering enabled: {n_powerlaw} ThinPowerLawComponent(s) with tied phi_rm")

        if n_tieable == 1:
            print(f"WARNING: tie_phi_rm=True but only 1 thin/power-law component exists. "
                  f"Tying has no effect (nothing to tie to). Consider setting tie_phi_rm=False.")

        # Warn about thick components (only relevant when not enforcing ordering)
        if n_thick > 0 and not self.enforce_ordering:
            print(f"WARNING: tie_phi_rm=True with {n_thick} ThickComponent(s) present: "
                  f"Tying phi_rm to phi_peak may not be physically meaningful. "
                  f"Thick components represent extended Faraday depth distributions, "
                  f"while thin components represent discrete Faraday depths. "
                  f"Consider using separate RMs for thick components.")

        # Print confirmation
        if not self.enforce_ordering:
            print(f"\nRM Tying enabled: phi_rm will be tied across {n_tieable} thin/power-law component(s)")
            for i, comp_name, comp in (thin_components + powerlaw_components):
                comp_type = "ThinPowerLawComponent" if isinstance(comp, ThinPowerLawComponent) else "ThinComponent"
                print(f"  - {comp_name} ({comp_type})")

    def _normalize_priors(self, priors):
        """
        Re-key the priors by component name.

        Accepts named keys ({'S1': {...}}), indexed keys ({'component_0': {...}})
        and special keys ({'tied_phi_rm': (...)}, copied as they are).

        Args:
            priors: Priors dict

        Returns:
            Priors dict keyed by component name ('component_i' if unnamed)
        """
        normalized = {}

        for i, comp in enumerate(self.model.components):
            comp_name = comp.name if comp.name else f'component_{i}'

            # Named key first, then the indexed one
            if comp_name in priors:
                normalized[comp_name] = priors[comp_name]
            elif f'component_{i}' in priors:
                normalized[comp_name] = priors[f'component_{i}']
            else:
                raise ValueError(
                    f"No prior found for component {i} (name='{comp.name}'). "
                    f"Expected key '{comp_name}' or 'component_{i}'"
                )

        # Non-component keys (e.g. 'tied_phi_rm') are copied as they are
        component_keys = set()
        for i, comp in enumerate(self.model.components):
            comp_name = comp.name if comp.name else f'component_{i}'
            component_keys.add(comp_name)
            component_keys.add(f'component_{i}')

        for key, value in priors.items():
            if key not in component_keys:
                normalized[key] = value

        return normalized

    def _get_component_names(self):
        """Component names ('component_i' for unnamed ones)."""
        names = []
        for i, comp in enumerate(self.model.components):
            names.append(comp.name if comp.name else f'component_{i}')
        return names

    def _parse_fixed_params(self):
        """
        Split the parameters into fixed (('fixed', value) priors) and free ones.

        Sets fixed_params ({index: value}), free_param_indices, is_fixed,
        free_param_names, and ndim (the number of free parameters, which
        dynesty samples).
        """
        # Parameter info, to identify fixed vs free
        param_info = _build_param_info(self.model, self.priors, tie_phi_rm=self.tie_phi_rm)

        n_params = len(self.param_names)
        self.fixed_params = {}  # {param_idx: fixed_value}
        self.free_param_indices = []
        self.is_fixed = np.zeros(n_params, dtype=bool)

        for i, pinfo in enumerate(param_info):
            if pinfo['is_fixed']:
                self.fixed_params[i] = pinfo['fixed_value']
                self.is_fixed[i] = True
            else:
                self.free_param_indices.append(i)

        # At least one parameter must be free
        if len(self.free_param_indices) == 0:
            raise ValueError("All parameters are fixed - nothing to fit!")

        # Dimensionality: dynesty samples only the free parameters
        self.ndim = len(self.free_param_indices)
        self.free_param_names = [self.param_names[i] for i in self.free_param_indices]

    def validate(self):
        """
        Check the priors match the model and the data are valid.

        Returns:
            True if valid

        Raises:
            ValueError: If not
        """
        # Priors match the model
        validate_priors(self.model, self.priors, p0_physical_max=self.p0_physical_max,
                       tie_phi_rm=self.tie_phi_rm)

        # Data are valid
        validate_data(self.data)
        return True

    def log_likelihood(self, params):
        """
        Log-likelihood of a point from dynesty (free parameters only).

        Fixed parameters are inserted before calling the module-level
        log_likelihood. Ordering is built into the prior transform, so it
        isn't checked here.

        Args:
            params: Free parameter values

        Returns:
            ln L (-inf for disallowed parameters)
        """
        # Expand to the full parameter space if there are fixed parameters
        if len(self.fixed_params) > 0:
            params_full = np.zeros(len(self.param_names))

            # Free parameters at their positions
            for i, full_idx in enumerate(self.free_param_indices):
                params_full[full_idx] = params[i]

            # Fixed values
            for full_idx, value in self.fixed_params.items():
                params_full[full_idx] = value

            params = params_full

        return log_likelihood(params, self.model, self.data, self.param_names,
                            p0_physical_max=self.p0_physical_max,
                            lambda_sq_ref=self.lambda_sq_ref)

    def __repr__(self):
        return (f"FitSetup(\n"
                f"  model: {self.model.model_type} with {len(self.model.components)} components\n"
                f"  components: {self.component_names}\n"
                f"  ndim: {self.ndim}\n"
                f"  data: {len(self.data.lambda_sq)} channels\n"
                f"  ordering: {self.enforce_ordering}\n"
                f")")


def _build_param_info(model: CompositeModel, priors, tie_phi_rm=False):
    """
    Describe every model parameter, in sampling order.

    Amplitudes are always sampled as Cartesian (a, b), whichever prior style is
    used. With tie_phi_rm a single phi_rm is shared by all thin / power-law
    components (N-1 fewer dimensions).

    Args:
        model: CompositeModel
        priors: Priors dict (keyed by component name)
        tie_phi_rm: Share one phi_rm between all thin / power-law components

    Returns:
        List of dicts with 'name' (e.g. 'S1_a'), 'component_idx' (None for
        tied_phi_rm), 'component_type', 'param_name' (e.g. 'a', 'phi_rm'),
        'prior_spec' (tuple, or the polar_conversion dict), 'is_fixed',
        'fixed_value' (None if free) and 'is_polar_conversion'
    """
    param_info = []
    tied_phi_rm_added = False  # Track if we've added the tied parameter

    for i, comp in enumerate(model.components):
        # Use component name if available, otherwise use index
        comp_key = comp.name if comp.name else f'component_{i}'

        # Find the prior for this component
        if comp_key in priors:
            comp_priors = priors[comp_key]
        elif f'component_{i}' in priors:
            comp_priors = priors[f'component_{i}']
        else:
            raise ValueError(f"No prior found for component {i} (name='{comp.name}')")

        # Determine component type string
        if isinstance(comp, ThinPowerLawComponent):
            comp_type = 'ThinPowerLawComponent'
        elif isinstance(comp, ThinComponent):
            comp_type = 'ThinComponent'
        elif isinstance(comp, ThickComponent):
            comp_type = 'ThickComponent'
        else:
            raise ValueError(f"Unknown component type: {type(comp)}")

        # Detect style
        has_polar = 'polar_conversion' in comp_priors

        # Always sample in Cartesian space (a, b)
        if isinstance(comp, ThinPowerLawComponent):
            cartesian_params = ['a', 'b']
            other_params = ['phi_rm', 'beta']
        elif isinstance(comp, ThinComponent):
            cartesian_params = ['a', 'b']
            other_params = ['phi_rm']
        else:  # ThickComponent
            cartesian_params = ['a', 'b']
            other_params = ['phi_peak', 'sigma_phi', 'N']

        # Add a, b parameters (with polar_conversion marker if applicable)
        for param_name in cartesian_params:
            if has_polar:
                # Store polar_conversion dict as "prior_spec"
                prior_spec = comp_priors['polar_conversion']
                is_fixed = False
                fixed_value = None
            else:
                # Direct Cartesian prior
                prior_spec = comp_priors[param_name]
                is_fixed = isinstance(prior_spec, tuple) and prior_spec[0] == 'fixed'
                fixed_value = prior_spec[1] if is_fixed else None

            param_info.append({
                'name': f'{comp_key}_{param_name}',
                'component_idx': i,
                'component_type': comp_type,
                'param_name': param_name,
                'prior_spec': prior_spec,
                'is_fixed': is_fixed,
                'fixed_value': fixed_value,
                'is_polar_conversion': has_polar,
            })

        # Add other parameters
        for param_name in other_params:
            # Special handling for phi_rm when tying is enabled
            if param_name == 'phi_rm' and tie_phi_rm:
                # Only add tied_phi_rm once for all thin/power-law components
                if not tied_phi_rm_added:
                    # Get prior from special 'tied_phi_rm' key
                    prior_spec = priors['tied_phi_rm']
                    is_fixed = isinstance(prior_spec, tuple) and prior_spec[0] == 'fixed'
                    fixed_value = prior_spec[1] if is_fixed else None

                    param_info.append({
                        'name': 'tied_phi_rm',
                        'component_idx': None,  # Applies to all thin/power-law
                        'component_type': 'tied_parameter',
                        'param_name': 'phi_rm',
                        'prior_spec': prior_spec,
                        'is_fixed': is_fixed,
                        'fixed_value': fixed_value,
                        'is_polar_conversion': False,
                    })
                    tied_phi_rm_added = True
                # Skip adding per-component phi_rm
                continue

            prior_spec = comp_priors[param_name]
            is_fixed = isinstance(prior_spec, tuple) and prior_spec[0] == 'fixed'
            fixed_value = prior_spec[1] if is_fixed else None

            param_info.append({
                'name': f'{comp_key}_{param_name}',
                'component_idx': i,
                'component_type': comp_type,
                'param_name': param_name,
                'prior_spec': prior_spec,
                'is_fixed': is_fixed,
                'fixed_value': fixed_value,
                'is_polar_conversion': False,
            })

    return param_info


def _transform_parameter(u, prior_spec):
    """
    Map one unit-interval value to a physical parameter value.

    'fixed' priors are excluded from sampling, but are handled here too
    (returning the fixed value).

    Args:
        u: Value in [0, 1]
        prior_spec: (type, params...)

    Returns:
        The physical value
    """
    prior_type, params = validate_prior_spec(prior_spec)

    if prior_type == 'fixed':
        # Fixed parameters should not be transformed (they're not sampled)
        # But handle defensively to avoid crashes
        return params[0]  # Return the fixed value

    elif prior_type == 'uniform':
        pmin, pmax = params
        return pmin + u * (pmax - pmin)

    elif prior_type == 'log_uniform':
        pmin, pmax = params
        log_min = np.log(pmin)
        log_max = np.log(pmax)
        return np.exp(log_min + u * (log_max - log_min))

    elif prior_type == 'gaussian':
        mean, std = params
        # Clip u to avoid ±inf at exactly 0 or 1
        eps = 1e-15
        u_clipped = np.clip(u, eps, 1.0 - eps)
        return stats.norm.ppf(u_clipped, loc=mean, scale=std)

    elif prior_type == 'truncated_gaussian':
        mean, std, pmin, pmax = params
        # Clip u to avoid edge case issues at exactly 0 or 1
        eps = 1e-15
        u_clipped = np.clip(u, eps, 1.0 - eps)
        a = (pmin - mean) / std
        b = (pmax - mean) / std
        return stats.truncnorm.ppf(u_clipped, a, b, loc=mean, scale=std)

    elif prior_type == 'jeffreys':
        raise ValueError("jeffreys priors are conditional on N and are drawn by "
                         "PriorTransform through JeffreysSigmaPrior")

    else:
        raise ValueError(f"Unknown prior type: {prior_type}")


# =============================================================================
# FITTER
# =============================================================================

class FaradayFitter:
    """
    Run dynesty nested sampling on a FitSetup and hold the results.

    After fit(): the sampler, posterior samples and weights, evidence, χ²,
    BIC / AIC and parameter summaries; process_posterior_modes
    (faraday_processing) adds the mode results.

    Args:
        setup: FitSetup (model, priors, data)
        sampler: 'static' (NestedSampler) or 'dynamic' (DynamicNestedSampler)
        dynesty_kwargs: Required dict with 'sampler' (NestedSampler kwargs) and
            'run' (run_nested kwargs), e.g. {'sampler': {'nlive': 1000,
            'slices': 5}, 'run': {'dlogz': 0.01, 'maxiter': 10000}}
        use_pool: Run in parallel with multiprocessing
        n_cores: Number of cores; None -> all but 2
    """

    def __init__(self, setup: FitSetup, sampler='static', dynesty_kwargs=None, use_pool=True,
                 n_cores=None):
        # Validate the sampler choice
        if sampler not in ['static', 'dynamic']:
            raise ValueError(
                f"sampler must be 'static' or 'dynamic', got '{sampler}'"
            )

        self.setup = setup
        self.sampler_type = sampler  # self.sampler is the dynesty sampler object, set by fit()
        self.use_pool = use_pool

        # Determine number of cores for parallelization
        if use_pool:
            total_cores = multiprocessing.cpu_count()
            if n_cores is None:
                # Auto: use N-2 cores, minimum 1
                self.n_cores = max(1, total_cores - 2)
            else:
                self.n_cores = min(n_cores, total_cores)

            print(f"Parallelization: Using {self.n_cores} of {total_cores} available cores")
        else:
            self.n_cores = 1
            print("Parallelization: Disabled")

        # Require explicit dynesty_kwargs
        if dynesty_kwargs is None:
            raise ValueError(
                "dynesty_kwargs is REQUIRED. Must specify explicit sampler and run parameters.\n"
                "Example: dynesty_kwargs = {\n"
                "    'sampler': {'nlive': 1000, 'bound': 'multi', 'sample': 'rslice'},\n"
                "    'run': {'dlogz': 0.01, 'maxiter': None, 'maxcall': None}\n"
                "}"
            )

        if 'sampler' not in dynesty_kwargs or 'run' not in dynesty_kwargs:
            raise ValueError(
                "dynesty_kwargs must contain BOTH 'sampler' AND 'run' keys.\n"
                "Example: dynesty_kwargs = {\n"
                "    'sampler': {'nlive': 1000, 'bound': 'multi', 'sample': 'rslice'},\n"
                "    'run': {'dlogz': 0.01, 'maxiter': None, 'maxcall': None}\n"
                "}"
            )

        # Used as given (no defaults merged in)
        self.dynesty_kwargs = dynesty_kwargs

        print(f"Dynesty settings:")
        print(f"  Sampler:")
        for key, value in self.dynesty_kwargs['sampler'].items():
            print(f"    {key}: {value}")
        print(f"  Run:")
        for key, value in self.dynesty_kwargs['run'].items():
            print(f"    {key}: {value}")

        # Sampler storage (populated during fit)
        self.sampler = None

        # Summary statistics (computed after fit)
        self.param_summary = None
        self.param_summary_ref_frame = None
        self.chi_squared_best = None
        self.chi_squared_mean = None
        self.chi_squared_std = None
        self.chi_squared_history = None
        self.chi_squared_mean_history = None
        self.chi_squared_std_history = None
        self.bic = None
        self.aic = None

        # Processed samples (populated by process_posterior_modes in processing module)
        # Unwrapped/continuous around modes for coherent statistics
        self.samples_processed = None
        self.param_names_processed = None

        # Mode detection results (populated by process_posterior_modes in processing module)
        self.mode_results = None
        self.processed_parameters = None  # Comprehensive statistics from unwrapped samples

    def fit(self, verbose=True, progress_bar=True):
        """
        Run the nested sampling, then compute the summaries.

        Args:
            verbose: Print progress information
            progress_bar: Show dynesty's progress output

        Returns:
            self, with the sampler and summaries filled in
        """
        print("\n" + "="*70)
        print("STARTING NESTED SAMPLING FIT")
        print("="*70)
        print(f"Model: {self.setup.model.model_type}")
        print(f"Components: {self.setup.component_names}")
        print(f"Parameters: {self.setup.ndim}")
        print(f"Data channels: {len(self.setup.data.lambda_sq)}")
        print(f"Ordering constraints: {self.setup.enforce_ordering}")
        print(f"Sampler type: {self.sampler_type}")
        print("="*70)

        # Prepare sampler kwargs
        sampler_kwargs = self.dynesty_kwargs['sampler'].copy()

        # Prepare run kwargs
        run_kwargs = self.dynesty_kwargs['run'].copy()
        if verbose and progress_bar:
            run_kwargs['print_progress'] = True
        else:
            run_kwargs['print_progress'] = False

        # Select sampler class based on type
        SamplerClass = dynesty.DynamicNestedSampler if self.sampler_type == 'dynamic' else dynesty.NestedSampler

        # Get periodic boundaries from prior transform
        periodic = self.setup.prior_transform.periodic if len(self.setup.prior_transform.periodic) > 0 else None

        use_pool = self.use_pool and self.n_cores > 1

        # Track time
        start_time = time.time()

        # Pool as a context manager (cleaned up on exit); nullcontext() when single-core
        with (Pool(self.n_cores) if use_pool else contextlib.nullcontext()) as pool:
            if use_pool:
                print(f"\nUsing {self.n_cores} CPUs for parallel processing")
                print("\nRunning nested sampling...")
                pool_kwargs = {'pool': pool, 'queue_size': self.n_cores}
            else:
                print("\nRunning nested sampling (single-core)...")
                pool_kwargs = {}

            sampler = SamplerClass(
                loglikelihood=self.setup.log_likelihood,
                prior_transform=self.setup.prior_transform,
                ndim=self.setup.ndim,
                periodic=periodic,
                **pool_kwargs,
                **sampler_kwargs
            )

            self.sampler = sampler
            sampler.run_nested(**run_kwargs)

        elapsed_time = time.time() - start_time

        print("\n" + "="*70)
        print("SAMPLING COMPLETE")
        print("="*70)
        print(f"Total iterations: {self.sampler.results.niter}")
        print(f"Log(Z): {self.sampler.results.logz[-1]:.2f} ± {self.sampler.results.logzerr[-1]:.2f}")
        print(f"Elapsed time: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")
        print("="*70)

        # Compute summaries
        print("\nProcessing results...")
        self.compute_summaries()

        return self

    # =========================================================================
    # Properties for sampler access
    # =========================================================================

    @property
    def samples(self):
        """Posterior samples from dynesty, with any fixed parameters inserted at their positions."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")

        base_samples = self.sampler.results.samples

        # Expand for fixed params if needed
        if len(self.setup.fixed_params) > 0:
            n_samples = len(base_samples)
            n_total = len(self.setup.param_names)
            expanded = np.zeros((n_samples, n_total))

            # Insert free parameter samples at correct positions
            for i, full_idx in enumerate(self.setup.free_param_indices):
                expanded[:, full_idx] = base_samples[:, i]

            # Insert fixed values (constant across all samples)
            for full_idx, value in self.setup.fixed_params.items():
                expanded[:, full_idx] = value

            return expanded

        return base_samples

    @property
    def weights(self):
        """Importance weights of the samples."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")
        return self.sampler.results.importance_weights()

    @property
    def n_eff(self):
        """Effective sample size."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")
        return self.sampler.n_effective

    @property
    def logz(self):
        """Log evidence, ln Z."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")
        return self.sampler.results.logz[-1]

    @property
    def logzerr(self):
        """Error on ln Z."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")
        return self.sampler.results.logzerr[-1]

    @property
    def n_iter(self):
        """Number of sampling iterations."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")
        results = self.sampler.results
        return results.niter if hasattr(results, 'niter') else len(results.samples)

    @property
    def logl(self):
        """Log-likelihood of each sample."""
        if self.sampler is None:
            raise ValueError("No sampler available. Run fit() first.")
        return self.sampler.results.logl

    @property
    def n_data(self):
        """Number of data points (Q and U of every channel)."""
        return len(self.setup.data.lambda_sq) * 2

    @property
    def n_params(self):
        """Number of free parameters."""
        return self.setup.ndim

    def compute_summaries(self):
        """
        Compute the summaries of the posterior samples.

        Parameter summaries (mean, median, intervals; intrinsic and
        reference-frame), derived p0 / psi_0, BIC / AIC, and χ² (best, mean,
        history). Can be re-run after more sampling (e.g. add_batch()).
        """
        # self.samples grows after add_batch(), so drop the cached intrinsic-frame conversion
        self._intrinsic_samples_cache = None

        print("Computing parameter summaries...")
        t_start = time.time()
        self.param_summary = self._compute_param_summary()
        print(f"   Parameter summaries: {time.time()-t_start:.1f}s")

        t_start = time.time()
        self.param_summary_ref_frame = self._compute_param_summary_ref_frame()
        print(f"   Parameter summaries (reference frame, for corner_cartesian): {time.time()-t_start:.1f}s")

        # Compute and add derived parameters (p0, psi_0) from (a, b)
        t_start = time.time()
        self._add_derived_parameters()
        print(f"   Derived parameters (p0, psi_0): {time.time()-t_start:.1f}s")

        print("Computing model comparison metrics...")
        t_start = time.time()
        self.bic = self._compute_bic()
        self.aic = self._compute_aic()
        print(f"   BIC/AIC: {time.time()-t_start:.1f}s")

        print("Computing chi-squared statistics...")
        t0 = time.time()

        # Best sample chi-squared
        t_start = time.time()
        chi2_best = self.compute_chi_squared(method='best')
        self.chi_squared_best = chi2_best['total']
        self.chi_squared_Q_best = chi2_best['Q']
        self.chi_squared_U_best = chi2_best['U']
        self.reduced_chi_squared_best = self.chi_squared_best / (self.n_data - self.n_params)
        print(f"   Best-fit χ²: {time.time()-t_start:.1f}s")

        # History (thinned samples for convergence diagnostics)
        t_start = time.time()
        chi2_history = self.compute_chi_squared(method='history')
        self.chi_squared_history = chi2_history['chi_squared']
        self.chi_squared_mean_history = chi2_history['mean_history']
        self.chi_squared_std_history = chi2_history['std_history']
        print(f"   χ² convergence history: {time.time()-t_start:.1f}s")

        # Weighted mean from top samples
        t_start = time.time()
        n_final = min(1000, len(self.samples))
        chi2_final = self.compute_chi_squared(method='mean', n_samples=n_final)
        self.chi_squared_mean = chi2_final['mean']
        self.chi_squared_std = chi2_final['std']
        self.reduced_chi_squared_mean = self.chi_squared_mean / (self.n_data - self.n_params)
        print(f"   Weighted mean χ²: {time.time()-t_start:.1f}s")

        print(f"Total χ² computation: {time.time()-t0:.1f}s")
        print("Summary computation complete!")

    def _get_intrinsic_samples(self):
        """
        Posterior samples with (a, b) in the intrinsic (λ² = 0) frame.

        With a reference band (setup.lambda_sq_ref), the raw (a, b) are the
        amplitudes at λ²_ref; this applies the same conversion as
        process_posterior_modes(). Cached, so the parameter and derived
        summaries share one conversion.

        Returns:
            Samples, shape (n_samples, n_params)
        """
        if getattr(self, '_intrinsic_samples_cache', None) is not None:
            return self._intrinsic_samples_cache

        lambda_sq_ref = getattr(self.setup, 'lambda_sq_ref', None)
        if lambda_sq_ref is None:
            self._intrinsic_samples_cache = self.samples
        else:
            self._intrinsic_samples_cache, _ = convert_ref_samples_to_intrinsic(
                self.samples, self.setup.param_names, self.setup.model, lambda_sq_ref
            )
        return self._intrinsic_samples_cache

    def _add_derived_parameters(self):
        """
        Add p0 and psi_0 of every (a, b) pair to param_summary.

        p0 = √(a² + b²) and psi_0 = ½ arctan2(b, a) in degrees, in the
        intrinsic (λ² = 0) frame (see _get_intrinsic_samples).
        """
        param_names = self.setup.param_names
        intrinsic_samples = self._get_intrinsic_samples()

        for i, name in enumerate(param_names):
            if name.endswith('_a'):
                comp_name = name[:-2]
                b_name = comp_name + '_b'

                if b_name in param_names:
                    a_idx = i
                    b_idx = param_names.index(b_name)

                    # Extract samples
                    a_samples = intrinsic_samples[:, a_idx]
                    b_samples = intrinsic_samples[:, b_idx]

                    # Compute p0 = sqrt(a^2 + b^2)
                    p0_samples = np.sqrt(a_samples**2 + b_samples**2)
                    p0_stats = self._compute_derived_param_stats(p0_samples)
                    p0_name = comp_name + '_p0'
                    self.param_summary[p0_name] = p0_stats

                    # Compute psi_0 = 0.5 * arctan2(b, a) in degrees
                    psi_samples = 0.5 * np.arctan2(b_samples, a_samples) * 180 / np.pi
                    psi_stats = self._compute_derived_param_stats(psi_samples)
                    psi_name = comp_name + '_psi_0'
                    self.param_summary[psi_name] = psi_stats

    def _compute_param_summary_for(self, samples):
        """
        Weighted statistics of each parameter, with dynesty's utilities.

        Mean and std from dyfunc.mean_and_cov; median, 68% and 99% intervals
        from dyfunc.quantile.

        Args:
            samples: Posterior samples, shape (n_samples, n_params)

        Returns:
            Dict of summary dicts, keyed by parameter name
        """
        good_mask = np.all(np.isfinite(samples), axis=1) & np.isfinite(self.weights) & (self.weights > 0)
        samples_clean = samples[good_mask]
        weights_clean = self.weights[good_mask]

        # Compute mean and covariance for all parameters at once
        mean_all, cov_all = dyfunc.mean_and_cov(samples_clean, weights=weights_clean)
        std_all = np.sqrt(np.diag(cov_all))

        # Compute quantiles per parameter (dyfunc.quantile requires 1D input)
        quantiles_all = np.array([
            dyfunc.quantile(samples_clean[:, i], [0.005, 0.16, 0.5, 0.84, 0.995], weights=weights_clean)
            for i in range(samples_clean.shape[1])
        ])

        summary = {}

        for i, param_name in enumerate(self.setup.param_names):
            if self.setup.is_fixed[i]:
                fixed_value = self.setup.fixed_params[i]
                summary[param_name] = {
                    'mean': fixed_value,
                    'std': 0.0,
                    'median': fixed_value,
                    'eti_68': [fixed_value, fixed_value],
                    'eti_99': [fixed_value, fixed_value],
                    'fixed': True
                }
            else:
                summary[param_name] = {
                    'mean': float(mean_all[i]),
                    'std': float(std_all[i]),
                    'median': float(quantiles_all[i, 2]),
                    'eti_68': [float(quantiles_all[i, 1]), float(quantiles_all[i, 3])],
                    'eti_99': [float(quantiles_all[i, 0]), float(quantiles_all[i, 4])],
                    'fixed': False
                }

                if param_name.endswith('_N'):
                    summary[param_name]['min'] = float(np.min(samples_clean[:, i]))

        # If RM tying is enabled, populate per-component phi_rm from tied_phi_rm
        if self.setup.tie_phi_rm and 'tied_phi_rm' in summary:
            tied_stats = summary['tied_phi_rm']
            for i, comp in enumerate(self.setup.model.components):
                if isinstance(comp, (ThinComponent, ThinPowerLawComponent)):
                    comp_name = comp.name if comp.name else f'component_{i}'
                    comp_phi_rm_name = f'{comp_name}_phi_rm'
                    # Duplicate the tied_phi_rm stats for this component
                    summary[comp_phi_rm_name] = tied_stats.copy()

        return summary

    def _compute_param_summary(self):
        """Parameter statistics in the intrinsic (λ² = 0) frame (see _get_intrinsic_samples)."""
        return self._compute_param_summary_for(self._get_intrinsic_samples())

    def _compute_param_summary_ref_frame(self):
        """Parameter statistics in the reference-band (λ²_ref) frame, as plotted in corner_cartesian.png."""
        return self._compute_param_summary_for(self.samples)

    def _compute_bic(self):
        """
        Bayesian information criterion, BIC = -2 ln L_max + k ln n.

        k = number of free parameters, n = number of data points; L_max is the
        highest likelihood among the samples.
        """
        # Maximum log-likelihood
        max_loglike = np.max(self.sampler.results.logl)

        bic = -2 * max_loglike + self.n_params * np.log(self.n_data)
        return float(bic)

    def _compute_aic(self):
        """Akaike information criterion, AIC = -2 ln L_max + 2k (k = number of free parameters)."""
        max_loglike = np.max(self.sampler.results.logl)
        aic = -2 * max_loglike + 2 * self.n_params
        return float(aic)

    def compute_chi_squared(self, method='best', n_samples=None):
        """
        χ² goodness of fit.

        Args:
            method: 'best' (the highest-likelihood sample), 'mean'
                (importance-weighted mean and std over the posterior) or
                'history' (χ² along thinned samples, with a rolling weighted
                mean and std)
            n_samples: For 'mean', use only the n_samples highest-weight
                samples; None -> all

        Returns:
            'best': {'total', 'Q', 'U'}; 'mean': {'mean', 'std'};
            'history': {'chi_squared', 'mean_history', 'std_history'}
        """
        Q_obs = self.setup.data.Q
        U_obs = self.setup.data.U
        sigma_Q_data = self.setup.data.Q_err
        sigma_U_data = self.setup.data.U_err
        lambda_sq = self.setup.data.lambda_sq

        if method == 'best':
            # Find best sample from valid likelihood values
            valid_mask = np.isfinite(self.logl)
            valid_indices = np.where(valid_mask)[0]

            if len(valid_indices) == 0:
                raise ValueError("No valid samples found in posterior")

            best_idx_in_valid = np.argmax(self.logl[valid_mask])
            best_sample_idx = valid_indices[best_idx_in_valid]
            best_sample_params = self.samples[best_sample_idx]

            sigma_Q_total = sigma_Q_data
            sigma_U_total = sigma_U_data

            # Compute chi-squared from best sample
            best_model = copy.deepcopy(self.setup.model)
            update_model_from_params(best_model, best_sample_params, self.setup.param_names, lambda_sq_ref=self.setup.lambda_sq_ref)

            P_best = best_model.compute_polarization(lambda_sq)
            chi2_Q = float(np.sum(((Q_obs - P_best.real) / sigma_Q_total)**2))
            chi2_U = float(np.sum(((U_obs - P_best.imag) / sigma_U_total)**2))
            chi2_total = chi2_Q + chi2_U

            return {
                'total': chi2_total,
                'Q': chi2_Q,
                'U': chi2_U
            }

        elif method == 'mean':
            t_start = time.time()

            # Top n_samples by importance weight
            total_samples = len(self.samples)
            if n_samples is None:
                n_use = total_samples
                selected_indices = np.arange(total_samples)
            else:
                n_use = min(n_samples, total_samples)
                selected_indices = np.argsort(self.weights)[-n_use:]

            # One model object, reused for every sample
            model_reusable = copy.deepcopy(self.setup.model)

            # Pre-allocate arrays for batch computation
            n_wavelengths = len(lambda_sq)
            Q_models = np.zeros((n_use, n_wavelengths))
            U_models = np.zeros((n_use, n_wavelengths))
            sigma_Q_array = np.zeros((n_use, n_wavelengths))
            sigma_U_array = np.zeros((n_use, n_wavelengths))

            # Model predictions (a Python loop: the model is an object)
            for i, sample_idx in enumerate(selected_indices):
                params = self.samples[sample_idx]

                sigma_Q_array[i] = sigma_Q_data
                sigma_U_array[i] = sigma_U_data

                # Update model parameters
                update_model_from_params(model_reusable, params, self.setup.param_names, lambda_sq_ref=self.setup.lambda_sq_ref)

                # Compute predictions
                P_model = model_reusable.compute_polarization(lambda_sq)
                Q_models[i] = P_model.real
                U_models[i] = P_model.imag

            print(f"      Computed {n_use} model predictions: {time.time()-t_start:.1f}s")

            # Batch compute chi-squared with numba
            t_chi2 = time.time()
            chi_sq_samples = compute_chi2_batch_numba(Q_obs, U_obs, Q_models, U_models,
                                                      sigma_Q_array, sigma_U_array)
            print(f"      Computed chi-squared: {time.time()-t_chi2:.3f}s")

            # Get corresponding weights
            weights_selected = self.weights[selected_indices]

            # Compute importance-weighted mean and std
            finite_mask = np.isfinite(chi_sq_samples)

            if np.any(finite_mask):
                weights_finite = weights_selected[finite_mask]
                chi_sq_finite = chi_sq_samples[finite_mask]

                # Normalize weights
                weight_sum = np.sum(weights_finite)
                if weight_sum > 1e-300:
                    weights_norm = weights_finite / weight_sum

                    chi_sq_mean = np.sum(weights_norm * chi_sq_finite)
                    chi_sq_var = np.sum(weights_norm * (chi_sq_finite - chi_sq_mean)**2)
                    chi_sq_std = np.sqrt(chi_sq_var)
                else:
                    chi_sq_mean = np.nan
                    chi_sq_std = np.nan
            else:
                chi_sq_mean = np.nan
                chi_sq_std = np.nan

            return {
                'mean': float(chi_sq_mean),
                'std': float(chi_sq_std)
            }

        elif method == 'history':
            # Apply adaptive thinning (max 100 samples for speed)
            n_samples = len(self.samples)
            thin_factor = max(1, n_samples // 100)
            thinned_indices = np.arange(0, n_samples, thin_factor)

            n_thinned = len(thinned_indices)
            chi2_history = np.zeros(n_thinned)
            mean_history = np.zeros(n_thinned)
            std_history = np.zeros(n_thinned)

            # One model object, reused for every sample
            model_reusable = copy.deepcopy(self.setup.model)

            # Pre-allocate arrays for batch computation
            n_wavelengths = len(lambda_sq)
            Q_models = np.zeros((n_thinned, n_wavelengths))
            U_models = np.zeros((n_thinned, n_wavelengths))
            sigma_Q_array = np.zeros((n_thinned, n_wavelengths))
            sigma_U_array = np.zeros((n_thinned, n_wavelengths))

            # Compute chi-square at thinned indices
            t_start = time.time()
            for idx, sample_idx in enumerate(thinned_indices):
                params = self.samples[sample_idx]

                sigma_Q_array[idx] = sigma_Q_data
                sigma_U_array[idx] = sigma_U_data

                # Update model parameters
                update_model_from_params(model_reusable, params, self.setup.param_names, lambda_sq_ref=self.setup.lambda_sq_ref)

                # Compute predictions
                P_model = model_reusable.compute_polarization(lambda_sq)
                Q_models[idx] = P_model.real
                U_models[idx] = P_model.imag

            print(f"      Computed {n_thinned} model predictions: {time.time()-t_start:.1f}s")

            # Batch compute chi-squared with numba
            t_chi2 = time.time()
            chi2_at_thinned = compute_chi2_batch_numba(Q_obs, U_obs, Q_models, U_models,
                                                       sigma_Q_array, sigma_U_array)
            chi2_history = chi2_at_thinned.copy()
            print(f"      Computed chi-squared: {time.time()-t_chi2:.3f}s")

            # Compute rolling window statistics (last 100 samples)
            t_start = time.time()
            window_size = 100
            for idx in range(n_thinned):
                start_idx = max(0, idx + 1 - window_size)
                end_idx = idx + 1

                chi2_window = chi2_at_thinned[start_idx:end_idx]
                weights_window = self.weights[thinned_indices[start_idx:end_idx]]

                # Filter out NaN/inf values
                finite_mask = np.isfinite(chi2_window)
                if np.any(finite_mask):
                    weights_finite = weights_window[finite_mask]
                    chi2_finite = chi2_window[finite_mask]

                    # Normalize weights
                    weight_sum = np.sum(weights_finite)
                    if weight_sum > 1e-300:
                        weights_norm = weights_finite / weight_sum
                        mean_history[idx] = np.sum(weights_norm * chi2_finite)
                        var = np.sum(weights_norm * (chi2_finite - mean_history[idx])**2)
                        std_history[idx] = np.sqrt(var)
                    else:
                        mean_history[idx] = np.nan
                        std_history[idx] = np.nan
                else:
                    mean_history[idx] = np.nan
                    std_history[idx] = np.nan

            print(f"      Computed rolling statistics: {time.time()-t_start:.1f}s")

            return {
                'chi_squared': chi2_history,
                'mean_history': mean_history,
                'std_history': std_history
            }

        else:
            raise ValueError(f"Unknown method '{method}'. Use 'best', 'mean', or 'history'.")

    def save(self, filename):
        """
        Pickle the whole fitter (sampler, setup and summaries).

        Load it back with load_results(), for analysis or to continue sampling.

        Args:
            filename: Output path, e.g. 'fits/results.pkl'

        Example:
            fitter.save('fits/results.pkl')
            fitter2 = load_results('fits/results.pkl')
            fitter2.sampler.add_batch(nlive=100)
            fitter2.compute_summaries()
        """
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

        print(f"Saved results: {filepath}")

    def get_best_fit_params(self, method='median'):
        """
        Best-fit parameter values.

        Args:
            method: 'median' (weighted median, robust), 'mean' (weighted mean),
                'map' (the highest-likelihood sample) or 'mode' (the summary's
                mode, if computed; else the median)

        Returns:
            Parameter values, in setup.param_names order
        """
        if method == 'mode':
            # Mode if it's been computed, otherwise the median
            if 'mode' in self.param_summary[self.setup.param_names[0]]:
                return np.array([self.param_summary[name]['mode']
                               for name in self.setup.param_names])
            else:
                return np.array([self.param_summary[name]['median']
                               for name in self.setup.param_names])

        elif method == 'median':
            return np.array([self.param_summary[name]['median']
                           for name in self.setup.param_names])

        elif method == 'mean':
            return np.array([self.param_summary[name]['mean']
                           for name in self.setup.param_names])

        elif method == 'map':
            # Find sample with highest likelihood
            max_idx = np.argmax(self.sampler.results.logl)
            return self.samples[max_idx]

        else:
            raise ValueError(f"Unknown method: {method}")

    def get_best_fit_model(self, method='median'):
        """
        Copy of the model with its best-fit parameters.

        Args:
            method: 'median', 'mean', 'map' or 'mode' (see get_best_fit_params)

        Returns:
            CompositeModel
        """
        # Deep copy of the model
        best_model = copy.deepcopy(self.setup.model)

        # Best-fit parameters
        best_params = self.get_best_fit_params(method=method)

        # Update the model
        update_model_from_params(best_model, best_params, self.setup.param_names, lambda_sq_ref=self.setup.lambda_sq_ref)

        return best_model

    def get_representative_sample(self, percentile=1.0, method='median'):
        """
        A real posterior sample with high likelihood, close to the best fit.

        The per-parameter best fits needn't be a high-likelihood point together
        (parameters are correlated), so this takes the top `percentile` % of
        samples by likelihood and returns the one nearest the best fit (in
        units of each parameter's std).

        Args:
            percentile: Likelihood percentile to search, e.g. 1.0 = top 1%
            method: Best-fit reference: 'median', 'mean' or 'mode' (see
                get_best_fit_params)

        Returns:
            The sample's parameter values
        """
        # Get best-fit for each parameter
        best_fit_params = self.get_best_fit_params(method=method)

        # Find top percentile of samples by likelihood
        likelihood_threshold = np.percentile(self.logl, 100 - percentile)
        high_likelihood_mask = self.logl >= likelihood_threshold
        high_likelihood_samples = self.samples[high_likelihood_mask]

        if len(high_likelihood_samples) == 0:
            # Fallback: return MAP if no samples above threshold
            max_idx = np.argmax(self.logl)
            return self.samples[max_idx]

        # Compute normalized distance to best-fit for each high-likelihood sample
        # Normalize by standard deviation to account for different parameter scales
        stds = np.array([self.param_summary[name]['std'] for name in self.setup.param_names])

        # Avoid division by zero for fixed parameters
        stds = np.where(stds > 0, stds, 1.0)

        # Calculate normalized Euclidean distance
        distances = np.sqrt(np.sum(((high_likelihood_samples - best_fit_params) / stds)**2, axis=1))

        # Find sample with minimum distance to best-fit
        min_distance_idx = np.argmin(distances)
        representative_sample = high_likelihood_samples[min_distance_idx]

        return representative_sample

    def _format_sampling_config(self):
        """
        The sampling settings, JSON-safe, for save_json.

        Returns:
            Dict with sampler_type, n_cores, sampler_kwargs and run_kwargs
        """
        config = {
            'sampler_type': self.sampler_type,
            'n_cores': self.n_cores,
            'sampler_kwargs': {},
            'run_kwargs': {}
        }

        for key, value in self.dynesty_kwargs['sampler'].items():
            if isinstance(value, (int, float, str, bool, type(None))):
                config['sampler_kwargs'][key] = value
            elif isinstance(value, (list, tuple)):
                config['sampler_kwargs'][key] = list(value)
            else:
                config['sampler_kwargs'][key] = str(value)

        for key, value in self.dynesty_kwargs['run'].items():
            if isinstance(value, (int, float, str, bool, type(None))):
                config['run_kwargs'][key] = value
            elif isinstance(value, (list, tuple)):
                config['run_kwargs'][key] = list(value)
            else:
                config['run_kwargs'][key] = str(value)

        return config

    def _compute_derived_param_stats(self, samples):
        """
        Importance-weighted statistics of a derived parameter.

        Args:
            samples: Samples of the derived parameter (1D)

        Returns:
            Dict with 'mean', 'std', 'median', 'eti_68' and 'eti_99'
        """
        # Importance-weighted mean and variance
        mean, cov = dyfunc.mean_and_cov(samples.reshape(-1, 1), self.weights)
        mean_val = float(mean[0])
        std_val = float(np.sqrt(cov[0, 0]))

        # Compute quantiles
        quantiles = [0.005, 0.16, 0.5, 0.84, 0.995]
        q_values = dyfunc.quantile(samples, quantiles, weights=self.weights)

        return {
            'mean': mean_val,
            'std': std_val,
            'median': float(q_values[2]),
            'eti_68': [float(q_values[1]), float(q_values[3])],
            'eti_99': [float(q_values[0]), float(q_values[4])]
        }

    def save_json(self, filename, I_fitter: IFitter = None):
        """
        Save the results to a JSON file.

        Includes the metadata, sampling settings, evidence, BIC / AIC, χ², every
        parameter's summary and, after process_posterior_modes, the processed
        (mode) parameters.

        Args:
            filename: Output JSON path
            I_fitter: IFitter of the Stokes I fit; for a power law, I0 and
                alpha (in λ² and ν) with errors are saved under 'stokes_i_fit'
        """
        # Build output dictionary
        output = {
            'metadata': {
                'model_type': self.setup.model.model_type,
                'n_components': len(self.setup.model.components),
                'component_names': self.setup.component_names,
                'n_params': self.n_params,
                'n_data': self.n_data,
                'n_iter': int(self.n_iter),
                'n_eff': float(self.n_eff),
                'ordering_enforced': self.setup.enforce_ordering
            },
            'priors': _priors_to_json(self.setup.priors),
            'sigma_phi_jeffreys': {
                name: prior.describe()
                for name, prior in self.setup.prior_transform.jeffreys_priors.items()
            },
            'sampling_parameters': self._format_sampling_config(),
            'evidence': {
                'logz': float(self.logz),
                'logzerr': float(self.logzerr)
            },
            'model_comparison': {
                'BIC': float(self.bic),
                'AIC': float(self.aic)
            },
            'goodness_of_fit': {
                'best_sample': {
                    'chi_squared': float(self.chi_squared_best),
                    'chi_squared_Q': float(self.chi_squared_Q_best),
                    'chi_squared_U': float(self.chi_squared_U_best),
                    'reduced_chi_squared': float(self.reduced_chi_squared_best)
                },
                'importance_weighted': {
                    'chi_squared_mean': float(self.chi_squared_mean),
                    'chi_squared_std': float(self.chi_squared_std),
                    'reduced_chi_squared_mean': float(self.reduced_chi_squared_mean)
                },
                'dof': int(self.n_data - self.n_params)
            },
            'parameters': {}
        }

        # Add all parameters (sampled, derived, and fixed) from param_summary
        for param_name, summary in self.param_summary.items():
            # Determine parameter type based on name and fixed status
            if param_name.endswith('_p0') or param_name.endswith('_psi_0'):
                param_type = 'derived'
            elif summary.get('fixed', False):
                param_type = 'fixed'
            else:
                param_type = 'sampled'

            param_dict = {
                'parameter_type': param_type,
                'mean': float(summary['mean']),
                'std': float(summary['std']),
                'median': float(summary['median']),
                'eti_68': [float(summary['eti_68'][0]), float(summary['eti_68'][1])],
                'eti_99': [float(summary['eti_99'][0]), float(summary['eti_99'][1])]
            }

            if 'min' in summary:
                param_dict['min'] = float(summary['min'])

            output['parameters'][param_name] = param_dict

        # Add processed parameters if available (from process_posterior_modes)
        if hasattr(self, 'processed_parameters') and self.processed_parameters is not None:
            output['processed_parameters'] = self.processed_parameters

        # Add Stokes I power-law fit parameters if available
        if (I_fitter is not None and I_fitter.model == 'power-law'
                and I_fitter.fit_params is not None and I_fitter.fit_cov is not None):
            alpha_lambda2 = float(I_fitter.fit_params[1])
            alpha_lambda2_err = float(np.sqrt(I_fitter.fit_cov[1, 1]))
            # alpha_nu = -2 * alpha_lambda2  (since lambda^2 = c^2/nu^2)
            alpha_nu = -2.0 * alpha_lambda2
            alpha_nu_err = 2.0 * alpha_lambda2_err
            lambda_sq_0 = float(I_fitter.lambda_sq_0)
            freq0_GHz = float(C_LIGHT / np.sqrt(lambda_sq_0) / 1e9)
            output['stokes_i_fit'] = {
                'model': 'power-law',
                'I0': float(I_fitter.fit_params[0]),
                'I0_err': float(np.sqrt(I_fitter.fit_cov[0, 0])),
                'alpha_lambda2': alpha_lambda2,
                'alpha_lambda2_err': alpha_lambda2_err,
                'alpha_nu': alpha_nu,
                'alpha_nu_err': alpha_nu_err,
                'freq0_GHz': freq0_GHz
            }

        # Write to file
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"Results saved to: {filepath}")

    def print_summary(self):
        """Print a formatted summary of results."""

        print("\n" + "="*70)
        print("FIT RESULTS SUMMARY")
        print("="*70)

        print(f"\nModel: {self.setup.model.model_type}")
        print(f"Components: {', '.join(self.setup.component_names)}")
        print(f"Parameters: {self.n_params}")
        print(f"Data points: {self.n_data}")

        print(f"\nEvidence:")
        print(f"  ln(Z) = {self.logz:.2f} ± {self.logzerr:.2f}")

        print(f"\nModel comparison:")
        print(f"  BIC = {self.bic:.2f}")
        print(f"  AIC = {self.aic:.2f}")

        print(f"\nGoodness of fit (Best Sample):")
        print(f"  χ² = {self.chi_squared_best:.2f}")
        print(f"    Q: {self.chi_squared_Q_best:.2f}")
        print(f"    U: {self.chi_squared_U_best:.2f}")
        print(f"  Reduced χ² = {self.reduced_chi_squared_best:.3f}")

        print(f"\nGoodness of fit (Importance-Weighted):")
        print(f"  χ² = {self.chi_squared_mean:.2f} ± {self.chi_squared_std:.2f}")
        print(f"  Reduced χ² = {self.reduced_chi_squared_mean:.3f}")

        dof = self.n_data - self.n_params
        print(f"  Degrees of freedom = {dof}")

        rchi = self.reduced_chi_squared_mean
        if rchi < 0.5:
            print(f"  → χ²_red = {rchi:.3f}: likely overfitting or errors significantly overestimated")
        elif rchi < 1.5:
            print(f"  → χ²_red = {rchi:.3f}: good fit")
        elif rchi < 2.0:
            print(f"  → χ²_red = {rchi:.3f}: acceptable — marginal systematics or mild model mismatch")
        elif rchi < 3.0:
            print(f"  → χ²_red = {rchi:.3f}: questionable — likely unaccounted systematics or model inadequacy")
        else:
            print(f"  → χ²_red = {rchi:.3f}: poor fit — model is strongly inadequate or errors are severely underestimated")

        print(f"\nSampling:")
        print(f"  Iterations: {self.n_iter}")
        print(f"  Effective samples: {self.n_eff:.1f}")

        print(f"\nParameter estimates:")
        for param_name, summary in self.param_summary.items():
            mean = summary['mean']
            std = summary['std']
            median = summary['median']
            eti_68 = summary['eti_68']
            eti_99 = summary['eti_99']

            err_lower_1sigma = median - eti_68[0]
            err_upper_1sigma = eti_68[1] - median

            print(f"\n  {param_name}:")
            print(f"    Mean:   {mean:8.4f} ± {std:.4f}")
            print(f"    Median: {median:8.4f} +{err_upper_1sigma:.4f} -{err_lower_1sigma:.4f}  (68%: [{eti_68[0]:.4f}, {eti_68[1]:.4f}])")
            print(f"    99% range: [{eti_99[0]:.4f}, {eti_99[1]:.4f}]")

            if 'min' in summary:
                print(f"    Min: {summary['min']:.4f}")

        print("="*70)

    def __repr__(self):
        return (f"FaradayFitter(\n"
                f"  model: {self.setup.model.model_type}\n"
                f"  ln(Z): {self.logz:.2f} ± {self.logzerr:.2f}\n"
                f"  BIC: {self.bic:.2f}\n"
                f"  n_iter: {self.n_iter}\n"
                f")")


def load_results(filename):
    """
    Load a fitter saved by FaradayFitter.save() (sampler, setup and summaries).

    Ready for plotting and analysis, or to continue sampling. Warns if the
    file was made by an older version of this module that the current code
    would read differently.

    Args:
        filename: Pickle file from save()

    Returns:
        FaradayFitter

    Example:
        fitter = FaradayFitter(...)
        fitter.fit()
        fitter.save('fits/results.pkl')

        fitter2 = load_results('fits/results.pkl')
        fitter2.sampler.add_batch(nlive=100)
        fitter2.compute_summaries()
        fitter2.save('fits/results_continued.pkl')
    """
    filepath = Path(filename)

    if not filepath.exists():
        raise FileNotFoundError(f"Results file not found: {filepath}")

    with open(filepath, 'rb') as f:
        fitter = pickle.load(f)

    if not isinstance(fitter, FaradayFitter):
        raise TypeError(
            f"Loaded object is not a FaradayFitter instance. "
            f"Got {type(fitter).__name__}."
        )

    print(f"Loaded results: {filepath}")
    print(f"  Model: {fitter.setup.model.model_type}")
    print(f"  Components: {len(fitter.setup.model.components)}")
    print(f"  Parameters: {fitter.n_params}")
    print(f"  Iterations: {fitter.n_iter}")

    # Results from older versions (full transfer-factor reference frame, or ordering
    # across non-identical priors): flag the cases this code would read differently
    setup = fitter.setup
    if getattr(setup, 'ref_frame_convention', None) != 'phase':
        problems = []
        lambda_sq_ref = getattr(setup, 'lambda_sq_ref', None)
        if lambda_sq_ref is not None:
            changed = [c.name or f'component_{i}' for i, c in enumerate(setup.model.components)
                       if isinstance(c, ThickComponent)
                       or (isinstance(c, ThinPowerLawComponent) and c.lambda_sq_0 != lambda_sq_ref)]
            if changed:
                problems.append(f"(a, b) of {', '.join(changed)} were sampled in the old "
                                f"reference frame (full transfer factor); converting them "
                                f"with this code gives wrong p0/psi_0")
        old_config = getattr(setup.prior_transform, 'ordering_config', {})
        if any(cfg.get('method') == 'likelihood' for cfg in old_config.values()):
            problems.append("ordering was enforced across components with different "
                            "priors, which excluded part of the parameter space")
        if problems:
            print("\n  WARNING: these results were made with an older version of faraday_model.py:")
            for problem in problems:
                print(f"    - {problem}")
            print("    Re-run the fit with the current code (don't continue it with add_batch).")

    return fitter


def get_ndim(model: CompositeModel, tie_phi_rm=False):
    """
    Number of parameters in a model.

    With tie_phi_rm the N thin / power-law components share one phi_rm, so
    there are N-1 fewer.

    Args:
        model: CompositeModel
        tie_phi_rm: Whether phi_rm is tied

    Returns:
        Number of parameters (before any are fixed)
    """
    ndim = 0
    n_thin_powerlaw = 0  # Count components with phi_rm

    for comp in model.components:
        if isinstance(comp, ThinPowerLawComponent):
            ndim += 4  # a, b, phi_rm, beta
            n_thin_powerlaw += 1
        elif isinstance(comp, ThinComponent):
            ndim += 3  # a, b, phi_rm
            n_thin_powerlaw += 1
        elif isinstance(comp, ThickComponent):
            ndim += 5  # a, b, phi_peak, sigma_phi, N

    # Adjust for tied phi_rm (reduces by N-1 where N = number of thin/power-law components)
    if tie_phi_rm and n_thin_powerlaw > 1:
        ndim -= (n_thin_powerlaw - 1)

    return ndim


# =============================================================================
# NUMBA KERNELS (pure numpy fallback below if numba isn't installed)
# =============================================================================

if NUMBA_AVAILABLE:
    @numba.jit(nopython=True, parallel=True)
    def compute_chi2_batch_numba(Q_obs, U_obs, Q_models, U_models,
                                  sigma_Q_array, sigma_U_array):
        """
        χ² of a batch of model predictions, parallel over samples.

        Args:
            Q_obs: Observed Q, shape (n_channels,)
            U_obs: Observed U, shape (n_channels,)
            Q_models: Model Q, shape (n_samples, n_channels)
            U_models: Model U, shape (n_samples, n_channels)
            sigma_Q_array: Q errors, shape (n_samples, n_channels)
            sigma_U_array: U errors, shape (n_samples, n_channels)

        Returns:
            χ² of each sample, shape (n_samples,)
        """
        n_samples = Q_models.shape[0]
        chi2_array = np.zeros(n_samples)

        for i in numba.prange(n_samples):
            chi2_Q = np.sum(((Q_obs - Q_models[i]) / sigma_Q_array[i])**2)
            chi2_U = np.sum(((U_obs - U_models[i]) / sigma_U_array[i])**2)
            chi2_array[i] = chi2_Q + chi2_U

        return chi2_array
else:
    def compute_chi2_batch_numba(Q_obs, U_obs, Q_models, U_models,
                                  sigma_Q_array, sigma_U_array):
        """Numpy version of compute_chi2_batch_numba."""
        n_samples = Q_models.shape[0]
        chi2_array = np.zeros(n_samples)
        for i in range(n_samples):
            chi2_Q = np.sum(((Q_obs - Q_models[i]) / sigma_Q_array[i])**2)
            chi2_U = np.sum(((U_obs - U_models[i]) / sigma_U_array[i])**2)
            chi2_array[i] = chi2_Q + chi2_U
        return chi2_array
