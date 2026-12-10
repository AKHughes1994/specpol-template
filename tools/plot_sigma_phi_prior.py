"""
Jeffreys sigma_phi prior on the shared λ² grid against each epoch's own channels.

No fitting. For each N, the prior computed on the grid file (JEFFREYS_CHANNELS,
written by setup_lambda_sq_properties.py) is plotted in black, and the same prior
computed on every epoch's flagged channels, weighted by 2 / (Q_err² + U_err²)
as in JEFFREYS_CHANNELS = 'observation', in colour. The largest CDF difference
between each epoch's prior and the grid prior is printed and saved.

Outputs, in plots/<SOURCE_DIR>/:
    sigma_phi_prior_diagnostic.png
    sigma_phi_prior_diagnostic.txt

Run:  python3 tools/plot_sigma_phi_prior.py [--grid PATH] [--N 2 5 20 50]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Library modules are in scripts/, source_config.py at the repository root
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / 'scripts'),
                str(Path(__file__).resolve().parent.parent)]

from faraday_data import DataLoader, load_flagging_config
from faraday_model import JeffreysSigmaPrior, load_lambda_sq_grid, _get_prior_bounds
from faraday_plot import setup_publication_quality, add_ticks_all_sides
from source_config import (BASE_DIR, SOURCE_DIR, CENTRAL_FREQ_GHZ, FLAGGING_CONFIG_FILE,
                           JEFFREYS_CHANNELS, SIGMA_PHI_PRIOR, N_PRIOR)

QU_TEXT_DIR = BASE_DIR / 'files' / SOURCE_DIR / 'QU_text'
PLOTS_DIR = BASE_DIR / 'plots' / SOURCE_DIR
N_DEFAULT = (2.0, 5.0, 20.0, 50.0)   # those inside N_PRIOR are plotted


def epoch_channels(data_file):
    """
    λ² and Jeffreys weights of one epoch's channels, flagged as in faraday_obs_fit.py.

    Args:
        data_file: QU text file

    Returns:
        (lambda_sq, weights)
    """
    flagging = load_flagging_config(data_file, FLAGGING_CONFIG_FILE, verbose=False)
    data, _, _ = DataLoader.load_physical_with_fit(
        data_file, I_model='power-law', poly_degree=4, central_freq=CENTRAL_FREQ_GHZ,
        flagging=flagging, load_stokes_v=True)
    err_sq = data.Q_err**2 + data.U_err**2
    if np.any(err_sq <= 0):
        raise ValueError(f"{data_file.name}: Q_err and U_err must be > 0 in every channel")
    return data.lambda_sq, 2.0 / err_sq


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--grid', type=Path, default=None,
                        help='λ² grid file (default: JEFFREYS_CHANNELS in source_config.py)')
    parser.add_argument('--N', type=float, nargs='+', default=list(N_DEFAULT),
                        help=f'shape parameters to plot (default: {" ".join(f"{n:g}" for n in N_DEFAULT)})')
    args = parser.parse_args()

    if SIGMA_PHI_PRIOR[0] != 'jeffreys':
        sys.exit(f"SIGMA_PHI_PRIOR in source_config.py is {SIGMA_PHI_PRIOR}, not a jeffreys prior")
    sigma_max = SIGMA_PHI_PRIOR[1]
    if N_PRIOR[0] == 'fixed':
        Ns = [float(N_PRIOR[1])]
    else:
        N_lo, N_hi = _get_prior_bounds(N_PRIOR)
        Ns = [N for N in args.N if N_lo <= N <= N_hi]
        if not Ns:
            sys.exit(f"None of N = {args.N} is inside N_PRIOR = {N_PRIOR}")

    grid = args.grid
    if grid is None:
        if str(JEFFREYS_CHANNELS) == 'observation':
            sys.exit("JEFFREYS_CHANNELS is 'observation' in source_config.py: give --grid")
        grid = Path(JEFFREYS_CHANNELS)
    grid_l2, grid_w = load_lambda_sq_grid(grid)

    files = sorted(QU_TEXT_DIR.glob('*.txt'))
    if not files:
        sys.exit(f"No QU text files in {QU_TEXT_DIR}")

    # One node per N, so each prior is evaluated exactly at that N
    grid_priors = {N: JeffreysSigmaPrior(grid_l2, grid_w, (N, N), sigma_max, channels=grid)
                   for N in Ns}
    epoch_priors = {}
    for f in files:
        l2, w = epoch_channels(f)
        epoch_priors[f.stem] = {N: JeffreysSigmaPrior(l2, w, (N, N), sigma_max) for N in Ns}
        print(f"{f.name}: {len(l2)} channels")

    # Largest CDF difference from the grid prior, per epoch and N
    rows = []
    for stem, priors in epoch_priors.items():
        rows.append((stem, [np.max(np.abs(priors[N].cdf_nodes[0] - grid_priors[N].cdf_nodes[0]))
                            for N in Ns]))

    header = (f"Max |CDF(epoch) - CDF(grid)| of the Jeffreys sigma_phi prior on [0, {sigma_max:g}] rad/m²\n"
              f"Grid: {grid} ({len(grid_l2)} channels)\n"
              f"{'Epoch':<40s}" + ''.join(f"{'N = ' + format(N, 'g'):>10s}" for N in Ns))
    lines = [f"{stem:<40s}" + ''.join(f"{d:>10.4f}" for d in dists) for stem, dists in rows]
    print('\n' + header + '\n' + '\n'.join(lines))

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    txt_path = PLOTS_DIR / 'sigma_phi_prior_diagnostic.txt'
    txt_path.write_text('\n'.join('# ' + h for h in header.split('\n')) + '\n' + '\n'.join(lines) + '\n')

    # One panel per N: grid prior in black, each epoch's prior in colour
    setup_publication_quality()
    n_panels = len(Ns)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.2), squeeze=False, sharey=False)
    colours = plt.cm.viridis(np.linspace(0.0, 0.9, len(epoch_priors)))
    for ax, N in zip(axes[0], Ns):
        sigma = grid_priors[N].sigma_grid
        for colour, priors in zip(colours, epoch_priors.values()):
            ax.plot(sigma, priors[N].pdf_nodes[0], color=colour, linewidth=1.0, alpha=0.8)
        ax.plot(sigma, grid_priors[N].pdf_nodes[0], color='black', linewidth=2.2)
        ax.set_title(f'N = {N:g}', fontsize=12)
        ax.set_xlabel('σ_φ (rad/m²)', fontsize=12)
        ax.set_xlim(0.0, sigma_max)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.3)
        add_ticks_all_sides(ax)
    axes[0][0].set_ylabel('p(σ_φ | N)', fontsize=12)

    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(0, max(len(epoch_priors) - 1, 1)))
    cbar = fig.colorbar(sm, ax=axes[0].tolist(), pad=0.01, fraction=0.02)
    cbar.set_label('Epoch index (sorted by file name)', fontsize=11)

    png_path = PLOTS_DIR / 'sigma_phi_prior_diagnostic.png'
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved {png_path}\nSaved {txt_path}")


if __name__ == '__main__':
    main()
