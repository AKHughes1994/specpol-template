#!/usr/bin/env python3
"""
setup_lambda_sq_properties.py

Sets up everything that depends on the λ² coverage, from one set of channels:
    1. Channels: your QU text files (flagged as faraday_obs_fit.py flags them) plus the default
       MEERKAT_BANDS in source_config.py; MeerKAT L-band, with a warning, if there are neither.
    2. λ² properties of each channel source and of all combined: frequency and λ² range, RMTF FWHM
       2√3/Δλ², largest scale π/λ²_min, largest |φ| √3/δλ² (Brentjens & de Bruyn 2005), and W_max
       ≈ 0.67 (1/λ²_min + 1/λ²_max), the widest Gaussian FWHM the band is sensitive to (Rudnick &
       Cotton 2023, arXiv:2304.02728).
    3. Recommended settings: the sigma_phi upper limit, SIGMA_PHI_FACTOR x the largest W_max of any
       source (S4's when S4 is included), and PHI_MIN / PHI_MAX narrowed to the largest |φ| (never widened).
    4. The thick-component integration grid (THICK_NSIG_FIT / THICK_NPHI_FIT), calibrated at that
       sigma_phi on all the channels. The grid's point count depends only on N, so its spacing grows
       with sigma_phi: a grid that passes at the upper limit passes for every smaller sigma_phi.
    5. The Jeffreys λ² grid file (JEFFREYS_CHANNELS, uniform weights): the QU text channels, which is
       what real fits use, or all the channels if there are none. Simulations use their own channels.
    6. Shows the source_config.py lines that would change and asks y/n before writing them and the grid
       file together (--yes: write without asking; never writes when not run from a terminal).

Grid calibration method
-----------------------
For each super-Gaussian order N in N_LIST, the forward transform
    P(lambda^2) = integral F(phi) exp(2i phi lambda^2) dphi
is computed on a very fine, wide "fiducial" grid (treated as truth) and on a
sweep of coarser grids (half-width N_SIG * sigma_phi, N_PHI points). The cheapest
grid (fewest N_PHI, then smallest N_SIG) whose flux-weighted error
    rel_fw = sum|P - P_fid| / sum|P_fid|
is below REL_THRESHOLD is kept; grids are tried in that order and the search
stops at the first one that passes. Then
    N_SIG(N) = a * N^b + c     and     N_PHI(N) = a * N^b + c
are fitted (pinned through N = 2, N_PHI inflated by NPHI_INFLATE_FACTOR) and
checked against the fiducial again. The test FDF has phi_peak = max(|PHI_MIN|, |PHI_MAX|).

Outputs
-------
    source_config.py (on y): SIGMA_PHI_PRIOR upper limit, PHI_MIN / PHI_MAX if narrowed,
                             THICK_NSIG_FIT, THICK_NPHI_FIT and LAMBDA_SQ_SETUP (the channels used)
    JEFFREYS_CHANNELS (on y)                              λ² grid file for the Jeffreys prior
    results/prior_calibration_diagnostics/thick_grid_sweep.txt   best grid per N
    plots/prior_calibration_diagnostics/thick_grid_vs_N.png
    plots/prior_calibration_diagnostics/channels_and_sigma_phi_prior.png
        channels kept per epoch and band and combined, how many epochs keep each channel, and the
        Jeffreys sigma_phi prior on each channel set at the new upper limit

Run:  python3 tools/setup_lambda_sq_properties.py [--yes]
Every run calibrates from scratch and nothing is read back from
earlier runs. Kept fast by stopping each N's search at the first passing grid,
integrating each reference once (reused by the final check), and rotating the
phase factor along the uniform phi grid instead of calling sin/cos at every
point; numba uses all cores.
"""

import argparse
import re
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use('Agg')  # save files only, no plot windows
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from numba import njit, prange

from pathlib import Path

# Library modules are in scripts/, source_config.py at the repository root
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / 'scripts'),
                str(Path(__file__).resolve().parent.parent)]

from faraday_utils import ThickComponent, C_LIGHT, meerkat_channels_ghz
from faraday_data import DataLoader, load_flagging_config
from faraday_model import JeffreysSigmaPrior, _get_prior_bounds
from source_config import (BASE_DIR, SOURCE_DIR, CENTRAL_FREQ_GHZ, FLAGGING_CONFIG_FILE, PHI_MIN, PHI_MAX,
                           MEERKAT_BANDS, MEERKAT_N_CHAN, SIGMA_PHI_PRIOR, JEFFREYS_CHANNELS, N_PRIOR)


# =============================================================================
# SETTINGS
# =============================================================================
QU_TEXT_DIR = BASE_DIR / 'files' / SOURCE_DIR / 'QU_text'
CONFIG_FILE = BASE_DIR / 'source_config.py'
RESULTS_FILE = BASE_DIR / 'results' / 'prior_calibration_diagnostics' / 'thick_grid_sweep.txt'
PLOT_FILE = BASE_DIR / 'plots' / 'prior_calibration_diagnostics' / 'thick_grid_vs_N.png'
CHANNEL_PLOT_FILE = BASE_DIR / 'plots' / 'prior_calibration_diagnostics' / 'channels_and_sigma_phi_prior.png'
FREQ_DECIMALS = 0   # channels are matched across epochs and bands after rounding to 1 Hz
PRIOR_N = (2.0, 5.0, 20.0, 50.0)   # super-Gaussian orders whose Jeffreys σ_φ prior is plotted (those inside N_PRIOR)

# sigma_phi upper limit = SIGMA_PHI_FACTOR x the largest W_max of any channel source; the grid is
# calibrated there (the hardest case), with phi_peak = the largest |phi| the priors allow
SIGMA_PHI_FACTOR = 2.0
PHI_PEAK = max(abs(PHI_MIN), abs(PHI_MAX))     # rad/m²
A, B = 0.7, -0.2                               # complex amplitude (sets the phase only)

# Super-Gaussian orders to calibrate: the full N prior range of the fits (2-50),
# log-spaced since behaviour changes fastest at low N
N_LIST = np.geomspace(2.0, 50.0, 100)

# Candidate grids: half-width in units of sigma_phi, and point count (made odd
# so the profile peak falls on a grid node)
N_SIG_VALUES = np.arange(1.0, 7.0 + 1e-9, 0.2)
N_PHI_CANDIDATES = np.arange(30, 10001, 10)   # search stops at the first pass, so the top end only costs time if needed
                                              # (S-band sigma_phi limits with L-band channels need ~2000+)

# Fiducial ("truth") grid: very wide and very fine
N_SIG_FID = 10.0
N_PHI_FID = 200001

REL_THRESHOLD = 1e-6        # accept a grid if rel_fw is below this
NPHI_INFLATE_FACTOR = 1.20  # safety margin on N_PHI before fitting


# =============================================================================
# CHANNELS AND λ² PROPERTIES
# =============================================================================
def kept_freqs_hz(data_file):
    """Channel frequencies (Hz) of one QU text file that the fit's flagging keeps."""
    flagging = load_flagging_config(data_file, FLAGGING_CONFIG_FILE, verbose=False)
    _, _, info = DataLoader.load_physical_with_fit(data_file, I_model='power-law', poly_degree=4,
                                                   central_freq=CENTRAL_FREQ_GHZ, flagging=flagging,
                                                   load_stokes_v=True)
    return info['raw_data']['freq'][~info['mask']]


def channel_sources():
    """{source: channel frequencies (Hz)}: the QU text files (flagged, all epochs combined) and each
    MEERKAT_BANDS band, MeerKAT L-band if there are neither; and {epoch: kept frequencies (Hz)}."""
    sources = {}
    qu_files = sorted(QU_TEXT_DIR.glob('*.txt'))
    per_epoch = {f.stem: np.round(kept_freqs_hz(f), FREQ_DECIMALS) for f in qu_files}
    if per_epoch:
        sources['QU_text'] = np.unique(np.concatenate(list(per_epoch.values())))
        print(f"QU text: {len(qu_files)} file(s) in {QU_TEXT_DIR}, flagged as the fits flag them")
    for band in MEERKAT_BANDS or []:
        sources[band] = meerkat_channels_ghz([band], MEERKAT_N_CHAN) * 1e9
    if not sources:
        warnings.warn(f"No QU text files in {QU_TEXT_DIR} and no MEERKAT_BANDS; using MeerKAT L-band",
                      UserWarning, stacklevel=2)
        sources['L'] = meerkat_channels_ghz(['L'], MEERKAT_N_CHAN) * 1e9
    return sources, per_epoch


def lambda_sq_properties(freq_hz):
    """λ² properties (rad/m² unless stated) of one set of channels. The widest channel in λ² is the
    lowest-frequency one, taken as the median channel spacing wide."""
    f = np.sort(freq_hz)
    l2_min, l2_max = (C_LIGHT / f[-1]) ** 2, (C_LIGHT / f[0]) ** 2
    dl2 = 2 * C_LIGHT ** 2 * np.median(np.diff(f)) / f[0] ** 3   # |dλ²/dν| x channel width
    return {
        'n_chan': f.size, 'freq_GHz': (f[0] / 1e9, f[-1] / 1e9), 'lambda_sq': (l2_min, l2_max),
        'fwhm': 2 * np.sqrt(3) / (l2_max - l2_min),        # RMTF resolution
        'max_scale': np.pi / l2_min,                       # largest Faraday-thick scale
        'phi_max': np.sqrt(3) / dl2,                       # largest |φ| before channel depolarisation
        'w_max': 0.67 * (1 / l2_min + 1 / l2_max),         # Rudnick & Cotton 2023
    }


def print_properties(props):
    print(f"\n{'Channels':10s} {'n':>5s} {'GHz':>13s} {'λ² (m²)':>15s} {'FWHM':>7s} {'max scale':>9s} "
          f"{'max |φ|':>8s} {'W_max':>7s}")
    for name, p in props.items():
        print(f"{name:10s} {p['n_chan']:5d} {p['freq_GHz'][0]:6.3f}-{p['freq_GHz'][1]:<6.3f} "
              f"{p['lambda_sq'][0]:7.4f}-{p['lambda_sq'][1]:<7.4f} {p['fwhm']:7.1f} {p['max_scale']:9.1f} "
              f"{p['phi_max']:8.0f} {p['w_max']:7.1f}")
    print("rad/m²: FWHM 2√3/Δλ², max scale π/λ²_min, max |φ| √3/δλ² (Brentjens & de Bruyn 2005);\n"
          "        W_max ≈ 0.67 (1/λ²_min + 1/λ²_max), the widest Gaussian FWHM at half the polarised power "
          "(Rudnick & Cotton 2023)")


# =============================================================================
# INTEGRATION
# =============================================================================
@njit(parallel=True, cache=True)
def _transform_kernel(phi, F_real, F_imag, lambda_sq):
    """Trapezoid-rule P(lambda^2) = integral F(phi) exp(2i phi lambda^2) dphi on a uniform
    phi grid, parallel over channels (same rule as faraday_utils.fourier_transform_fdf_numba).

    The phase factor is advanced by a fixed rotation exp(2i lambda^2 dphi) from one grid
    point to the next instead of calling cos/sin at every point. The rounding this adds
    (~1e-11 relative even over the 2e5-point reference grid) is far below REL_THRESHOLD.
    """
    n_l2, n_phi = lambda_sq.shape[0], phi.shape[0]
    dphi = phi[1] - phi[0]
    P_real, P_imag = np.zeros(n_l2), np.zeros(n_l2)

    for j in prange(n_l2):
        c, s = np.cos(2.0 * phi[0] * lambda_sq[j]), np.sin(2.0 * phi[0] * lambda_sq[j])   # phase at the first point
        dc, ds = np.cos(2.0 * dphi * lambda_sq[j]), np.sin(2.0 * dphi * lambda_sq[j])     # rotation per step
        re_sum, im_sum = 0.0, 0.0
        for k in range(n_phi):
            w = 0.5 if (k == 0 or k == n_phi - 1) else 1.0   # trapezoid end weights
            re_sum += w * (F_real[k] * c - F_imag[k] * s)
            im_sum += w * (F_real[k] * s + F_imag[k] * c)
            c, s = c * dc - s * ds, s * dc + c * ds           # advance the phase one step
        P_real[j], P_imag[j] = re_sum * dphi, im_sum * dphi

    return P_real, P_imag


def transform_on_grid(N, n_sig, n_phi, lambda_sq, sigma_phi):
    """P(lambda^2) of the sweep FDF (order N, width sigma_phi) integrated on a grid of half-width
    n_sig * sigma_phi with n_phi points. The FDF comes from ThickComponent itself."""
    phi = np.linspace(PHI_PEAK - n_sig * sigma_phi, PHI_PEAK + n_sig * sigma_phi, n_phi)
    fdf = ThickComponent(A, B, PHI_PEAK, sigma_phi, N).compute_fdf(phi)
    P_real, P_imag = _transform_kernel(phi, np.ascontiguousarray(fdf.real),
                                       np.ascontiguousarray(fdf.imag), lambda_sq)
    return P_real + 1j * P_imag


def error_metrics(P, P_fid):
    """Flux-weighted relative error sum|dP| / sum|P_fid| (primary) and mean |dP|."""
    d = np.abs(P - P_fid)
    return float(np.sum(d) / np.sum(np.abs(P_fid))), float(np.mean(d))


def round_to_odd(n):
    """Nearest odd integer >= 3 (rounding up from even)."""
    n = max(int(round(n)), 3)
    return n if n % 2 == 1 else n + 1


# =============================================================================
# SWEEP
# =============================================================================
def best_grid_for_N(N, lambda_sq, n_phi_list, sigma_phi, P_fid):
    """Cheapest (n_sig, n_phi, rel_fw) for order N with rel_fw < REL_THRESHOLD against P_fid.

    Grids are tried fewest points first, then narrowest, and the search stops at the
    first that passes. If none passes, the most accurate grid tested is returned.
    """
    best_tested = None
    for n_phi in n_phi_list:
        for n_sig in N_SIG_VALUES:
            rel_fw, _ = error_metrics(transform_on_grid(N, n_sig, n_phi, lambda_sq, sigma_phi), P_fid)
            if rel_fw < REL_THRESHOLD:
                return float(n_sig), int(n_phi), rel_fw
            if best_tested is None or rel_fw < best_tested[2]:
                best_tested = (float(n_sig), int(n_phi), rel_fw)

    print(f"  N = {N:.4g}: no grid met rel_fw < {REL_THRESHOLD:.0e}; using the most accurate tested")
    return best_tested


def run_sweep(lambda_sq, sigma_phi):
    """Best grid for every N in N_LIST. Returns rows (N, n_sig, n_phi, rel_fw) and the
    reference P(lambda^2) for each N (reused by validate_fit)."""
    n_phi_list = sorted({round_to_odd(n) for n in N_PHI_CANDIDATES})
    print(f"\nSweep: {N_LIST.size} N values, {N_SIG_VALUES.size} x {len(n_phi_list)} grids each; "
          f"sigma_phi = {sigma_phi:.1f}, phi_peak = {PHI_PEAK:g} rad/m², threshold rel_fw < {REL_THRESHOLD:.0e}")

    transform_on_grid(2.5, 1.0, 5, lambda_sq[:2], sigma_phi)   # compile the numba kernel once
    rows, fiducials, t_start = [], [], time.perf_counter()
    for N in N_LIST:
        P_fid = transform_on_grid(N, N_SIG_FID, N_PHI_FID, lambda_sq, sigma_phi)   # reference ("truth")
        n_sig, n_phi, rel_fw = best_grid_for_N(N, lambda_sq, n_phi_list, sigma_phi, P_fid)
        rows.append((float(N), n_sig, n_phi, rel_fw))
        fiducials.append(P_fid)
        print(f"  N = {N:7.4f}: N_SIG = {n_sig:.1f}, N_PHI = {n_phi:4d}, rel_fw = {rel_fw:.2e}")
    print(f"Sweep took {time.perf_counter() - t_start:.0f} s")
    return np.array(rows), fiducials


def save_sweep(rows, lambda_sq, sigma_phi):
    """Save the best grid per N, with the band and FDF it was calibrated for."""
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    freq_ghz = C_LIGHT / np.sqrt(lambda_sq) / 1e9
    header = (f"Thick-component grid sweep: {lambda_sq.size} channels, "
              f"{freq_ghz.min():.3f}-{freq_ghz.max():.3f} GHz; sigma_phi = {sigma_phi:.1f}, "
              f"phi_peak = {PHI_PEAK:g} rad/m²; threshold rel_fw < {REL_THRESHOLD:.0e}\n"
              f"N  best_N_SIG  best_N_PHI  best_rel_fw")
    np.savetxt(RESULTS_FILE, rows, header=header, fmt=['%.6f', '%.4f', '%d', '%.6e'])
    print(f"Saved sweep: {RESULTS_FILE}")


# =============================================================================
# FIT
# =============================================================================
def monotone_envelope(values):
    """Raise each point to the maximum of everything at larger N, so the fit never underestimates."""
    return np.maximum.accumulate(values[::-1])[::-1]


def fit_pinned_power_law(Ns, ys, p0, bounds):
    """Fit y = a N^b + c with c fixed so the curve passes through the first point. Returns (a, b, c)."""
    N0, y0 = Ns[0], ys[0]
    popt, _ = curve_fit(lambda N, a, b: a * N ** b + (y0 - a * N0 ** b),
                        Ns, ys, p0=p0, bounds=bounds, maxfev=10000)
    a, b = popt
    return float(a), float(b), float(y0 - a * N0 ** b)


def fit_grid_curves(rows):
    """Fitted (a, b, c) for N_SIG(N) and N_PHI(N), plus the envelopes they were fitted to."""
    Ns, n_sig, n_phi = rows[:, 0], rows[:, 1], rows[:, 2]
    n_sig_env = monotone_envelope(n_sig)
    n_phi_env = np.array([round_to_odd(v * NPHI_INFLATE_FACTOR) for v in monotone_envelope(n_phi)], dtype=float)

    nsig_fit = fit_pinned_power_law(Ns, n_sig_env, p0=(20.0, -2.0), bounds=((0.0, -10.0), (1e5, -0.01)))
    nphi_fit = fit_pinned_power_law(Ns, n_phi_env, p0=(500.0, -2.0), bounds=((0.0, -10.0), (1e7, -0.01)))
    return nsig_fit, nphi_fit, n_sig_env, n_phi_env


def validate_fit(nsig_fit, nphi_fit, lambda_sq, sigma_phi, fiducials):
    """Integration error at every N when the fitted grid is used (what the fits will actually
    see), against the reference P(lambda^2) already computed in run_sweep."""
    print("\nFitted grid check (rel_fw should stay near or below the threshold):")
    worst = 0.0
    for N, P_fid in zip(N_LIST, fiducials):
        n_sig = nsig_fit[0] * N ** nsig_fit[1] + nsig_fit[2]
        n_phi = round_to_odd(nphi_fit[0] * N ** nphi_fit[1] + nphi_fit[2])
        rel_fw, _ = error_metrics(transform_on_grid(N, n_sig, n_phi, lambda_sq, sigma_phi), P_fid)
        worst = max(worst, rel_fw)
        print(f"  N = {N:7.4f}: N_SIG = {n_sig:.3f}, N_PHI = {n_phi:4d}, rel_fw = {rel_fw:.2e}")
    print(f"Worst rel_fw on the fitted grid: {worst:.2e}")


# =============================================================================
# PLOT
# =============================================================================
def plot_calibration(rows, nsig_fit, nphi_fit, n_sig_env, n_phi_env, sigma_phi):
    """Best N_SIG and N_PHI vs N with their fitted curves, and the error reached."""
    Ns = rows[:, 0]
    N_fine = np.linspace(Ns[0], Ns[-1], 500)
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.0), sharex=True)

    panels = [(rows[:, 1], n_sig_env, nsig_fit, "monotone envelope", r"Grid half-width N_SIG ($\sigma_\phi$)"),
              (rows[:, 2], n_phi_env, nphi_fit, f"envelope x{NPHI_INFLATE_FACTOR:.2f}, odd", "Grid points N_PHI")]
    for ax, (raw, env, (a, b, c), env_label, ylabel) in zip(axes[:2], panels):
        ax.plot(Ns, raw, 'o', ms=4, color='C0', alpha=0.3, label='best per N')
        ax.plot(Ns, env, 'o', ms=4, color='C0', label=env_label)
        ax.plot(N_fine, a * N_fine ** b + c, lw=1.8, color='C1',
                label=f"{a:.3f} N$^{{{b:.3f}}}$ + {c:.3f}")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, frameon=False)

    axes[2].plot(Ns, rows[:, 3], 'o', ms=4, color='C0')
    axes[2].axhline(REL_THRESHOLD, color='grey', ls=':', lw=1)
    axes[2].set_yscale('log')
    axes[2].set_ylabel('Best rel_fw')
    axes[2].set_xlabel('Super-Gaussian order N')
    axes[0].set_title(f"Thick-component grid calibration "
                      f"($\\sigma_\\phi$ = {sigma_phi:.1f}, $\\phi_{{peak}}$ = {PHI_PEAK:g} rad/m²)")

    fig.tight_layout()
    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_FILE, dpi=200)
    plt.close(fig)
    print(f"Saved plot: {PLOT_FILE}")


def ghz_to_lambda_sq(ghz):
    with np.errstate(divide='ignore', invalid='ignore'):
        return (C_LIGHT / (np.asarray(ghz, dtype=float) * 1e9)) ** 2


def lambda_sq_to_ghz(l2):
    with np.errstate(divide='ignore', invalid='ignore'):
        return C_LIGHT / np.sqrt(np.asarray(l2, dtype=float)) / 1e9


def prior_Ns():
    """The N values whose Jeffreys prior is plotted: PRIOR_N inside N_PRIOR (its bounds if none are), or the fixed N."""
    if N_PRIOR[0] == 'fixed':
        return [float(N_PRIOR[1])]
    lo, hi = _get_prior_bounds(N_PRIOR)
    return [N for N in PRIOR_N if lo <= N <= hi] or sorted({float(lo), float(hi)})


def plot_channels_and_prior(per_epoch, sources, combined, sigma_max, grid_label):
    """Top: channel coverage against frequency, one strip per QU epoch (gaps are flagged channels), per
    MeerKAT band and all combined; with QU epochs, how many keep each channel. Bottom: the Jeffreys σ_φ
    prior (uniform weights) on each channel set, one panel per N."""
    rows = {**per_epoch, **{k: f for k, f in sources.items() if k != 'QU_text'}, 'combined': combined}
    heights = [1.5 + 0.3 * len(rows) + (1.2 if per_epoch else 0.0), 3.5]
    fig = plt.figure(figsize=(10.0, sum(heights)), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=heights)

    # Channels
    axes = top.subplots(2 if per_epoch else 1, 1, sharex=True, squeeze=False,
                        gridspec_kw={'height_ratios': [len(rows) + 1, 3] if per_epoch else [1]})[:, 0]
    for i, (name, f) in enumerate(rows.items()):
        axes[0].plot(f / 1e9, np.full(f.size, i), ls='none', marker='|', ms=7,
                     color='black' if name == 'combined' else 'C0')
    axes[0].set(yticks=range(len(rows)), ylim=(len(rows) - 0.4, -0.6),
                title=f'Channels: {combined.size} combined')
    axes[0].set_yticklabels(list(rows), fontsize=8)
    axes[0].secondary_xaxis('top', functions=(ghz_to_lambda_sq, lambda_sq_to_ghz)).set_xlabel('λ² (m²)')
    if per_epoch:
        kept = [set(f) for f in per_epoch.values()]
        count = [sum(g in s for s in kept) for g in sources['QU_text']]
        axes[1].step(sources['QU_text'] / 1e9, count, where='mid', color='black', lw=1.2)
        axes[1].set(ylim=(0, len(kept) + 0.5), ylabel='Epochs keeping\nthe channel')
    axes[-1].set_xlabel('Frequency (GHz)')

    # Jeffreys σ_φ prior on each channel set
    sets = {**sources, **({'combined': combined} if len(sources) > 1 else {})}
    for ax, N in zip(bottom.subplots(1, len(prior_Ns()), squeeze=False)[0], prior_Ns()):
        for i, (name, f) in enumerate(sets.items()):
            prior = JeffreysSigmaPrior((C_LIGHT / f) ** 2, np.ones(f.size), (N, N), sigma_max)
            ax.plot(prior.sigma_grid, prior.pdf_nodes[0], lw=1.5, label=name,
                    color='black' if name == 'combined' else f'C{i}')
        ax.set(title=f'N = {N:g}', xlabel='σ_φ (rad/m²)', xlim=(0, sigma_max), ylim=(0, None))
    bottom.axes[0].set_ylabel('p(σ_φ | N)')
    bottom.axes[0].legend(fontsize=8, frameon=False)
    bottom.suptitle(f'Jeffreys σ_φ prior on [0, {sigma_max:.1f}] rad/m² (uniform weights); '
                    f'the JEFFREYS_CHANNELS file holds the {grid_label} channels', fontsize=10)

    CHANNEL_PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHANNEL_PLOT_FILE, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {CHANNEL_PLOT_FILE}")


# =============================================================================
# SOURCE_CONFIG.PY AND THE λ² GRID FILE
# =============================================================================
def config_changes(sigma_max, phi_limit, nsig_fit, nphi_fit, label):
    """{source_config.py variable: new value, as source text} for everything this run sets."""
    changes = {
        'THICK_NSIG_FIT': f"({nsig_fit[0]:.3f}, {nsig_fit[1]:.3f}, {nsig_fit[2]:.3f})",
        'THICK_NPHI_FIT': f"({nphi_fit[0]:.3f}, {nphi_fit[1]:.3f}, {nphi_fit[2]:.3f})",
        'LAMBDA_SQ_SETUP': repr(label),
    }
    kind = SIGMA_PHI_PRIOR[0]   # only the upper limit changes; the prior type is kept
    if kind == 'jeffreys':
        channels = 'JEFFREYS_CHANNELS' if SIGMA_PHI_PRIOR[2] == JEFFREYS_CHANNELS else repr(str(SIGMA_PHI_PRIOR[2]))
        changes['SIGMA_PHI_PRIOR'] = f"('jeffreys', {sigma_max:.1f}, {channels})"
    elif kind in ('uniform', 'log_uniform'):
        changes['SIGMA_PHI_PRIOR'] = f"('{kind}', {SIGMA_PHI_PRIOR[1]!r}, {sigma_max:.1f})"
    else:
        print(f"SIGMA_PHI_PRIOR is '{kind}', which has no upper limit to set; left as it is")
    if PHI_MIN < -phi_limit:   # narrowed to what the channels can measure, never widened
        changes['PHI_MIN'] = f"{-phi_limit:.1f}"
    if PHI_MAX > phi_limit:
        changes['PHI_MAX'] = f"{phi_limit:.1f}"
    return changes


def config_line(name):
    """Regex for a 'NAME = value  # comment' line: groups (NAME = ), (value), (  # comment)."""
    return re.compile(rf'^({name}[ \t]*=[ \t]*)([^#\n]*?)([ \t]*#.*)?$', re.M)


def show_changes(changes, text):
    """Print each line that would change, old then new."""
    print("\nsource_config.py changes:")
    for name, value in changes.items():
        m = config_line(name).search(text)
        if m is None:
            print(f"  {name}: not found in source_config.py, skipped")
        elif m.group(2).strip() != value:
            print(f"  - {m.group(0).strip()}\n  + {m.group(1)}{value}{m.group(3) or ''}")


def update_config(changes, text):
    for name, value in changes.items():
        text = config_line(name).sub(lambda m: m.group(1) + value + (m.group(3) or ''), text, count=1)
    CONFIG_FILE.write_text(text)
    print(f"Updated {CONFIG_FILE}")


def write_grid_file(freq_hz, label):
    """The Jeffreys λ² grid file (JEFFREYS_CHANNELS): these channels, uniform weights, in λ² order."""
    if str(JEFFREYS_CHANNELS) == 'observation':
        print("JEFFREYS_CHANNELS is 'observation': no grid file written")
        return
    freq = np.sort(freq_hz)[::-1]
    lambda_sq = (C_LIGHT / freq) ** 2
    header = '\n'.join([
        'λ² channel grid for the Jeffreys sigma_phi prior (setup_lambda_sq_properties.py)',
        f'Created: {datetime.now(timezone.utc).isoformat(timespec="seconds")}',
        f'Channels from: {label}' + (' (union of channels kept by the fit flagging)' if label == 'QU_text' else ''),
        'Weights: uniform',
        f'Channels: {freq.size}, {freq.min() / 1e9:.4f}-{freq.max() / 1e9:.4f} GHz, '
        f'lambda_sq {lambda_sq.min():.5f}-{lambda_sq.max():.5f} m²',
        'Columns: freq_Hz lambda_sq weight',
    ])
    path = Path(JEFFREYS_CHANNELS)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack([freq, lambda_sq, np.ones(freq.size)]),
               fmt=['%.1f', '%.10e', '%.6g'], header=header)
    print(f"Wrote {path} ({freq.size} channels from {label})")


def confirm(auto_yes):
    if auto_yes:
        return True
    if not sys.stdin.isatty():
        print("Not run from a terminal: nothing written (run with --yes to write)")
        return False
    return input("\nUpdate source_config.py and write the λ² grid file? [y/N] ").strip().lower() == 'y'


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Set up the λ² properties: sigma_phi and phi limits, '
                                                 'thick-component grid and Jeffreys λ² grid file')
    parser.add_argument('--yes', action='store_true', help='update source_config.py without asking')
    args = parser.parse_args()

    # Channels and their λ² properties
    sources, per_epoch = channel_sources()
    combined = np.unique(np.round(np.concatenate(list(sources.values())), FREQ_DECIMALS))
    label = '+'.join(sources)
    grid_freq, grid_label = (sources['QU_text'], 'QU_text') if 'QU_text' in sources else (combined, label)
    props = {name: lambda_sq_properties(f) for name, f in sources.items()}
    props['combined'] = {**lambda_sq_properties(combined),
                         'phi_max': min(p['phi_max'] for p in props.values())}   # each source's own channel widths
    print_properties(props)

    # Recommended limits: the widest Faraday-thick scale of any source, and the largest measurable |phi|
    widest = max(sources, key=lambda name: props[name]['w_max'])
    l2_min, l2_max = props[widest]['lambda_sq']
    sigma_max = SIGMA_PHI_FACTOR * props[widest]['w_max']
    phi_limit = props['combined']['phi_max']
    print(f"\nsigma_phi upper limit: {SIGMA_PHI_FACTOR:g} x W_max of {widest}, with W_max ≈ 0.67 (1/λ²_min + 1/λ²_max) "
          f"= 0.67 (1/{l2_min:.4f} + 1/{l2_max:.4f}) = {props[widest]['w_max']:.1f}  ->  {sigma_max:.1f} rad/m²")
    print(f"Largest measurable |phi|: {phi_limit:.0f} rad/m² (PHI_MIN / PHI_MAX are narrowed to it, never widened)")
    plot_channels_and_prior(per_epoch, sources, combined, sigma_max, grid_label)

    # Thick-component grid, calibrated at the upper limit on every channel
    lambda_sq = np.sort((C_LIGHT / combined) ** 2)
    rows, fiducials = run_sweep(lambda_sq, sigma_max)
    save_sweep(rows, lambda_sq, sigma_max)
    nsig_fit, nphi_fit, n_sig_env, n_phi_env = fit_grid_curves(rows)
    validate_fit(nsig_fit, nphi_fit, lambda_sq, sigma_max, fiducials)
    plot_calibration(rows, nsig_fit, nphi_fit, n_sig_env, n_phi_env, sigma_max)

    # source_config.py and the Jeffreys grid file (the QU text channels, which real fits use, if any)
    print_properties(props)   # repeated after the long sweep output
    text = CONFIG_FILE.read_text()
    changes = config_changes(sigma_max, phi_limit, nsig_fit, nphi_fit, label)
    show_changes(changes, text)
    if confirm(args.yes):
        update_config(changes, text)
        write_grid_file(grid_freq, grid_label)


if __name__ == "__main__":
    sys.exit(main())
