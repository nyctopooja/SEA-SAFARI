#!/usr/bin/env python3
"""SAFARI .data polar angular intensity projected onto a square image."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize


def main():
    p = argparse.ArgumentParser(description='Polar angular intensity map from SAFARI .data')
    p.add_argument('filename', help='SAFARI .data filename')
    p.add_argument('--output', default=None, help='Output PNG filename')
    p.add_argument('--limit', type=float, default=5.0, help='Half-width of square plot (degrees)')
    p.add_argument('--bin', type=float, default=0.1, help='Pixel width (degrees), default 0.1')
    p.add_argument('--scale', choices=('linear', 'log'), default='linear', help='Intensity color scale')
    p.add_argument('--theta-center', type=float, default=180.0, help='Center polar angle in degrees')
    p.add_argument('--phi-center', type=float, default=0.0, help='Rotation of azimuthal direction in degrees')
    args = p.parse_args()
    if args.limit <= 0 or args.bin <= 0:
        p.error('--limit and --bin must be positive')

    path = Path(args.filename)
    # SAFARI columns: X0 Y0 Zm E THETA PHI ion_index weight ...
    theta, phi, weight = np.loadtxt(path, skiprows=1, usecols=(4, 5, 7), unpack=True)
    valid = np.isfinite(theta) & np.isfinite(phi) & np.isfinite(weight) & (weight >= 0)
    theta, phi, weight = theta[valid], phi[valid], weight[valid]

    # Polar radius = departure from the chosen polar-axis direction.
    # For default theta-center=180°, theta near 180° is near the image center.
    radius = np.abs(theta - args.theta_center)
    azimuth = np.deg2rad(phi - args.phi_center)
    x = radius * np.cos(azimuth)
    y = radius * np.sin(azimuth)

    L = args.limit
    n_bins = max(1, int(np.ceil(2 * L / args.bin)))
    edges = np.linspace(-L, L, n_bins + 1)
    inside = (np.abs(x) <= L) & (np.abs(y) <= L)
    # Rows are y, columns are x (required for imshow).
    counts, _, _ = np.histogram2d(y[inside], x[inside], bins=(edges, edges), weights=weight[inside])

    cmap = plt.get_cmap('inferno').copy()
    cmap.set_bad('black')
    vmax = float(counts.max())
    if args.scale == 'log':
        displayed = np.ma.masked_less_equal(counts, 0)
        positive = counts[counts > 0]
        if positive.size == 0:
            p.error('No positive intensity inside frame for logarithmic scale')
        vmin = float(positive.min())
        norm = LogNorm(vmin=vmin, vmax=max(vmin * 1.0001, vmax))
    else:
        displayed = counts
        norm = Normalize(vmin=0, vmax=max(1.0, vmax))

    fig, ax = plt.subplots(figsize=(8, 7.2))
    image = ax.imshow(displayed, origin='lower', extent=(-L, L, -L, L),
                      cmap=cmap, norm=norm, interpolation='nearest', aspect='equal')
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_facecolor('black')
    ticks = np.arange(-L, L + .001, 1) if L <= 10 else np.linspace(-L, L, 9)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.axhline(0, color='white', lw=.65, alpha=.4)
    ax.axvline(0, color='white', lw=.65, alpha=.4)
    ax.set_xlabel(r'$x=(180^\circ-\theta)\cos\phi$ (degrees)' if args.theta_center == 180 and args.phi_center == 0 else 'Horizontal angular deviation (degrees)')
    ax.set_ylabel(r'$y=(180^\circ-\theta)\sin\phi$ (degrees)' if args.theta_center == 180 and args.phi_center == 0 else 'Vertical angular deviation (degrees)')
    ax.set_title('Xe–graphene: polar angular intensity')
    cb = fig.colorbar(image, ax=ax, pad=.025, shrink=.89)
    cb.set_label(f'Weighted counts per angular pixel ({args.scale} scale)')
    fig.tight_layout()
    output = Path(args.output) if args.output else path.with_name(path.stem + '_polar_intensity.png')
    fig.savefig(output, dpi=250)
    plt.show()
    plt.close(fig)
    print(f'Read {len(theta):,} valid trajectories')
    print(f'Trajectories inside square ±{L:g}°: {inside.sum():,}')
    print(f'Maximum weighted pixel intensity: {vmax:g}')
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
