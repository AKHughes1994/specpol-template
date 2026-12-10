"""
Build the λ² channel grid used by the Jeffreys sigma_phi prior.

Every QU text file in files/<SOURCE_DIR>/QU_text is flagged exactly as
faraday_obs_fit.py flags it (flagging_config.toml, defaults plus per-epoch
overrides), and the grid is the union of the channels kept in any epoch.
With --mode nominal, flagging is skipped and every channel present in any
file is used. Weights are uniform.

Output columns: freq_Hz lambda_sq weight. Default path: JEFFREYS_CHANNELS
in source_config.py. A coverage plot (the channels each epoch keeps, and how
many epochs keep each grid channel) is written to
plots/<SOURCE_DIR>/lambda_sq_grid_diagnostic.png.

Run:  python3 tools/build_lambda_sq_grid.py [--mode union|nominal] [--output PATH]
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Library modules are in scripts/, source_config.py at the repository root
sys.path[:0] = [str(Path(__file__).resolve().parent.parent / 'scripts'),
                str(Path(__file__).resolve().parent.parent)]

from faraday_utils import C_LIGHT
from faraday_data import DataLoader, load_flagging_config
from faraday_plot import setup_publication_quality, add_ticks_all_sides
from source_config import (BASE_DIR, SOURCE_DIR, CENTRAL_FREQ_GHZ, FLAGGING_CONFIG_FILE,
                           JEFFREYS_CHANNELS)

QU_TEXT_DIR = BASE_DIR / 'files' / SOURCE_DIR / 'QU_text'
PLOTS_DIR = BASE_DIR / 'plots' / SOURCE_DIR
FREQ_DECIMALS = 0   # channel frequencies are matched across epochs after rounding to 1 Hz


def kept_frequencies(data_file, mode):
    """
    Channel frequencies (Hz) of one epoch.

    Args:
        data_file: QU text file
        mode: 'union' (channels kept by the fit's flagging) or 'nominal' (all)

    Returns:
        Frequencies in Hz
    """
    if mode == 'nominal':
        col0 = np.loadtxt(data_file)[:, 0]
        return col0 if np.median(col0) > 1e6 else C_LIGHT / np.sqrt(col0)

    flagging = load_flagging_config(data_file, FLAGGING_CONFIG_FILE, verbose=False)
    _, _, flagging_info = DataLoader.load_physical_with_fit(
        data_file, I_model='power-law', poly_degree=4, central_freq=CENTRAL_FREQ_GHZ,
        flagging=flagging, load_stokes_v=True)
    return flagging_info['raw_data']['freq'][~flagging_info['mask']]


def plot_grid_diagnostic(per_epoch, grid_freq, mode, filepath):
    """
    Channel coverage of the λ² grid.

    Top: one strip per epoch with the channels it keeps (gaps are flagged
    channels), and the grid (union) in black at the bottom. Bottom: the
    number of epochs that keep each grid channel.

    Args:
        per_epoch: {epoch stem: kept frequencies (Hz), rounded as in the grid}
        grid_freq: Grid frequencies (Hz)
        mode: 'union' or 'nominal', for the title
        filepath: Output PNG path
    """
    setup_publication_quality()
    n_epochs = len(per_epoch)
    fig, (ax_cov, ax_cnt) = plt.subplots(
        2, 1, figsize=(10.0, 3.0 + 0.28 * n_epochs), sharex=True,
        gridspec_kw={'height_ratios': [max(n_epochs + 1, 3), 3], 'hspace': 0.08})

    grid_ghz = grid_freq / 1e9
    for row, kept in enumerate(per_epoch.values()):
        y = n_epochs - row
        ax_cov.plot(kept / 1e9, np.full(kept.size, y), linestyle='none', marker='|',
                    markersize=7, color='C0')
    ax_cov.plot(grid_ghz, np.zeros(grid_ghz.size), linestyle='none', marker='|',
                markersize=7, color='black')
    ax_cov.set_yticks([0] + list(range(n_epochs, 0, -1)))
    ax_cov.set_yticklabels(['grid'] + list(per_epoch.keys()), fontsize=8)
    ax_cov.set_ylim(-0.8, n_epochs + 0.8)
    ax_cov.set_title(f'λ² grid ({mode}): {grid_freq.size} channels from {n_epochs} epochs',
                     fontsize=12)
    add_ticks_all_sides(ax_cov)

    kept_sets = [set(k) for k in per_epoch.values()]
    count = np.array([sum(f in s for s in kept_sets) for f in grid_freq])
    ax_cnt.step(grid_ghz, count, where='mid', color='black', linewidth=1.2)
    ax_cnt.set_ylim(0, n_epochs + 0.5)
    ax_cnt.set_xlabel('Frequency (GHz)', fontsize=12)
    ax_cnt.set_ylabel('Epochs keeping\nthe channel', fontsize=11)
    ax_cnt.grid(True, alpha=0.3)
    add_ticks_all_sides(ax_cnt)

    def ghz_to_lambda_sq(nu):
        with np.errstate(divide='ignore'):
            return (C_LIGHT / (np.asarray(nu, dtype=float) * 1e9))**2

    def lambda_sq_to_ghz(l2):
        with np.errstate(divide='ignore'):
            return C_LIGHT / np.sqrt(np.asarray(l2, dtype=float)) / 1e9

    secax = ax_cov.secondary_xaxis('top', functions=(ghz_to_lambda_sq, lambda_sq_to_ghz))
    secax.set_xlabel('λ² (m²)', fontsize=11)

    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--mode', choices=('union', 'nominal'), default='union',
                        help="'union' of unflagged channels (default) or 'nominal' (no flagging)")
    parser.add_argument('--output', type=Path, default=None,
                        help='Output file (default: JEFFREYS_CHANNELS in source_config.py)')
    args = parser.parse_args()

    output = args.output
    if output is None:
        if str(JEFFREYS_CHANNELS) == 'observation':
            sys.exit("JEFFREYS_CHANNELS is 'observation' in source_config.py: give --output")
        output = Path(JEFFREYS_CHANNELS)

    files = sorted(QU_TEXT_DIR.glob('*.txt'))
    if not files:
        sys.exit(f"No QU text files in {QU_TEXT_DIR}")

    per_epoch = {}
    for f in files:
        kept = np.round(kept_frequencies(f, args.mode), FREQ_DECIMALS)
        print(f"{f.name}: {len(kept)} channels")
        per_epoch[f.stem] = kept
    freq = np.unique(np.concatenate(list(per_epoch.values())))
    lambda_sq = (C_LIGHT / freq)**2
    weight = np.ones_like(freq)

    order = np.argsort(lambda_sq)
    header = '\n'.join([
        'λ² channel grid for the Jeffreys sigma_phi prior (build_lambda_sq_grid.py)',
        f'Created: {datetime.now(timezone.utc).isoformat(timespec="seconds")}',
        f'Mode: {args.mode}' + (' (union of channels kept by the fit flagging)'
                                if args.mode == 'union' else ' (no flagging)'),
        'Weights: uniform',
        f'Flagging config: {FLAGGING_CONFIG_FILE}' if args.mode == 'union' else 'Flagging config: none',
        f'Epochs ({len(files)}): ' + ', '.join(f.stem for f in files),
        f'Channels: {len(freq)}, {freq.min()/1e9:.4f}-{freq.max()/1e9:.4f} GHz, '
        f'lambda_sq {lambda_sq.min():.5f}-{lambda_sq.max():.5f} m²',
        'Columns: freq_Hz lambda_sq weight',
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, np.column_stack([freq[order], lambda_sq[order], weight[order]]),
               fmt=['%.1f', '%.10e', '%.6g'], header=header)
    print(f"\n{len(freq)} channels from {len(files)} epochs written to {output}")

    plot_path = PLOTS_DIR / 'lambda_sq_grid_diagnostic.png'
    plot_grid_diagnostic(per_epoch, freq, args.mode, plot_path)
    print(f"Coverage plot: {plot_path}")


if __name__ == '__main__':
    main()
