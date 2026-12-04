#!/usr/bin/env python3
"""Fit a SAFARI .pots potential to V(r)=A exp(-B*r)+C exp(-D*r).

Example:
 python fit_safari_pots.py 'Xe_C_1(1).pots' --rmin 0.5 --rmax 3.0
 python fit_safari_pots.py 'Xe_C_1(1).pots' --rmin 0.5 --rmax 3.0 --subtract-tail 7.0
"""
import argparse
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


def potential(r, a, b, c, d):
    return a * np.exp(-b*r) + c * np.exp(-d*r)


def read_pots(path, r_start=None, r_step=None):
    data = []
    spec = None
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.lstrip().startswith('#'):
                if 'Table Range' in line:
                    match = re.search(r'\(min,\s*step,\s*max\)\s*:\s*([\deE+.-]+)\s*-\s*([\deE+.-]+)\s*-\s*([\deE+.-]+)', line)
                    if match:
                        spec = tuple(map(float, match.groups()))
                continue
            fields = line.split()
            if not fields:
                continue
            # SAFARI format: Atom1 Atom2 V_r -dV_dr (no explicit r column)
            if len(fields) >= 4:
                try:
                    data.append((float(fields[2]), float(fields[3])))
                except ValueError:
                    continue
    if not data:
        raise ValueError('No rows matching Atom1 Atom2 V_r -dV_dr were found.')
    if r_start is None:
        if spec is None:
            raise ValueError('Missing Table Range header; specify --rstart and --rstep.')
        r_start = spec[0]
    if r_step is None:
        if spec is None:
            raise ValueError('Missing Table Range header; specify --rstart and --rstep.')
        r_step = spec[1]
    values = np.asarray(data)
    r = r_start + np.arange(len(values))*r_step
    return r, values[:, 0], values[:, 1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pots', type=Path)
    p.add_argument('--rmin', type=float, default=0.5, help='Fit lower distance (Å)')
    p.add_argument('--rmax', type=float, default=3.0, help='Fit upper distance (Å)')
    p.add_argument('--subtract-tail', type=float, metavar='R', help='Subtract median V for r>=R before fitting')
    p.add_argument('--rstart', type=float, help='Override first distance (Å)')
    p.add_argument('--rstep', type=float, help='Override distance step (Å)')
    p.add_argument('--output', type=Path, help='Plot PNG destination')
    args = p.parse_args()
    r, energy, force = read_pots(args.pots, args.rstart, args.rstep)
    energy_original = energy.copy()
    offset = 0.0
    if args.subtract_tail is not None:
        tail = r >= args.subtract_tail
        if tail.sum() < 3:
            p.error('Not enough data points beyond --subtract-tail.')
        offset = float(np.median(energy[tail]))
        energy = energy - offset
    region = (r >= args.rmin) & (r <= args.rmax) & np.isfinite(energy)
    if region.sum() < 10:
        p.error('Too few points in fit region.')
    x, y = r[region], energy[region]
    # Multi-start nonnegative parameter fit, useful for nonlinear fits.
    best = None
    for b, d in [(0.03, 4.0), (0.2, 3.0), (1.0, 5.0), (0.01, 10.0), (2.0, 8.0)]:
        a = max(float(np.percentile(y, 20)), 0.01)
        c = max(float(np.max(y) - a), 0.01)
        result = least_squares(lambda v: potential(x, *v) - y,
                               x0=[a,b,c,d], bounds=([0,0,0,0], [np.inf]*4),
                               max_nfev=15000, x_scale='jac')
        if best is None or result.cost < best.cost:
            best = result
    a,b,c,d = best.x
    pred = potential(x, a,b,c,d)
    rmse = np.sqrt(np.mean((pred-y)**2))
    mae = np.mean(np.abs(pred-y))
    print(f'Input: {args.pots}  ({len(r)} points; Δr={r[1]-r[0]:.6g} Å)')
    print(f'Fit interval: {args.rmin:g}–{args.rmax:g} Å ({region.sum()} points)')
    print(f'Subtracted potential offset: {offset:.7g} eV')
    print(f'A={a:.8g} eV, B={b:.8g} Å⁻¹, C={c:.8g} eV, D={d:.8g} Å⁻¹')
    print(f'RMSE={rmse:.6g} eV; MAE={mae:.6g} eV')
    print('\nSAFARI input (ONLY after validating the Xe–C potential and fit):')
    print('4 1 0')
    print(f'{a:.8g} {b:.8g} {c:.8g} {d:.8g}')
    # Compare tabulated force with the derivative, checking for mis-scaled force values.
    derivative_force = -np.gradient(energy_original, r)
    sample = region & (np.abs(force) > 1e-9)
    ratios = derivative_force[sample] / force[sample]
    if len(ratios):
        print(f'Force diagnostic: median [(-dV/dr)_numerical / F_file] = {np.median(ratios):.4g}')
        print('  A value far from 1 indicates that the force column needs investigation.')
    rr = np.linspace(args.rmin, args.rmax, 1000)
    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(r, energy, label='Table V(r)', linewidth=1.2)
    ax.plot(rr, potential(rr, a,b,c,d), '--', label='Double-exponential fit', linewidth=2)
    ax.axvspan(args.rmin, args.rmax, alpha=.09, label='Fit region')
    ax.set_xlim(max(0,args.rmin-.3), min(r.max(),args.rmax+1.0))
    ax.set_xlabel('Xe–C separation r (Å)')
    ax.set_ylabel('Potential V(r) (eV)' + (' (tail-shifted)' if offset else ''))
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    output = args.output or args.pots.with_name(args.pots.stem + '_fit.png')
    fig.savefig(output, dpi=200)
    print(f'Plot saved: {output}')


if __name__ == '__main__':
    main()
