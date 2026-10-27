"""Two views of the same episodes: rho over time, and dwell time over roll angle.

Left panel is the obvious plot and the one that cannot settle the question -- a roll that is
slower everywhere and a roll that stalls at one angle both come out as a flatter curve.
Right panel is the decomposition: steps spent per 10 deg band, which sums to the
steps-to-roll, so a localized obstruction is a peak and a uniformly harder roll a raised floor.
"""
import glob
import json
import os
import re
import sys

import numpy as np

from results import icdlplot

sys.path.insert(0, os.path.expanduser('~/MIMo'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import results.icdlplot as icdlplot

BIN_WIDTH = 10.0
EDGES = np.arange(0.0, 180.0001, BIN_WIDTH)
CENTRES = EDGES[:-1] + BIN_WIDTH / 2
X_MAX = 140  # steps; the slowest group's mean reaches the goal well inside this


def successful_runs(group_name):
    for path in glob.glob(os.path.expanduser('~/MIMo/.mimolab/evals/*.json')):
        payload = json.load(open(path))
        if os.path.basename(payload['group'].rstrip('/')) == group_name:
            return {int(r['run'].rsplit('_run_', 1)[1]) for r in payload['rows'] if r['successful']}
    raise SystemExit(f'No stored evaluation for {group_name}')


def angle(rho):
    """Roll angle in degrees: rho = (1 - cos theta) / 2, so rho 0.5 is side lying at 90 deg."""
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * rho, -1.0, 1.0)))


def collect(path, directions):
    """Every rolled episode of the successful seeds, restricted to the given roll directions."""
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data['meta']))
    keep = successful_runs(os.path.basename(meta['group']))
    traces, dwells, steps = [], [], []
    for run in sorted({int(k.split('_')[0][3:]) for k in data.files if k.startswith('run')}):
        if run not in keep:
            continue
        rho, hits, dirs = (data[f'run{run}_rho'], data[f'run{run}_first_success'],
                           data[f'run{run}_direction'])
        for episode, hit in enumerate(hits):
            if hit <= 0 or dirs[episode] not in directions:
                continue
            traces.append(rho[episode])
            dwells.append(np.histogram(angle(rho[episode][:int(hit) + 1]), bins=EDGES)[0])
            steps.append(int(hit))
    return np.array(traces), np.array(dwells, dtype=float), np.array(steps, dtype=float)


TRACES = 'rho_traces'
GROUPS = [
    # label, file, directions, colour, linestyle
    ('Intact', f'{TRACES}/prone_intact.npz', ('left', 'right'), icdlplot.COLORS[1], '-'),
    ('Right arm missing,\nrolls over intact arm', f'{TRACES}/prone_rightarm.npz', ('left',),
     icdlplot.COLORS[6], '-'),
    ('Right arm missing,\nrolls to missing side', f'{TRACES}/prone_rightarm.npz', ('right',),
     icdlplot.COLORS[9], '-'),
    ('Both arms missing', f'{TRACES}/prone_botharms.npz', ('left', 'right'),
     icdlplot.COLORS[9], '--'),
]


def main():
    fig, (ax_t, ax_a) = plt.subplots(1, 2, figsize=(5.6, 2.2), constrained_layout=True)
    for label, path, directions, colour, style in GROUPS:
        traces, dwells, steps = collect(path, directions)
        mean = traces.mean(axis=0)
        ax_t.plot(np.arange(len(mean)), mean, color=colour, ls=style, label=label)
        low, high = np.percentile(traces, [25, 75], axis=0)
        ax_t.fill_between(np.arange(len(mean)), low, high, color=colour, alpha=0.15, lw=0)
        ax_a.plot(CENTRES, dwells.mean(axis=0), color=colour, ls=style, label=label)
        print(f'{label.replace(chr(10), " "):42} n={len(steps):3d}  '
              f'steps {steps.mean():6.1f} +- {steps.std(ddof=1):5.1f}  '
              f'peak band {EDGES[np.argmax(dwells.mean(axis=0))]:3.0f}-'
              f'{EDGES[np.argmax(dwells.mean(axis=0)) + 1]:3.0f} deg '
              f'({dwells.mean(axis=0).max():.1f} steps)')

    ax_t.axhline(0.95, color='k', lw=0.8, ls=':')
    ax_t.text(X_MAX, 0.955, r'goal $\tilde{\rho} = 0.95$', ha='right', va='bottom', fontsize=8)
    ax_t.set_xlim(0, X_MAX)
    ax_t.set_ylim(0, 1.02)
    ax_t.set_xlabel('Step')
    ax_t.set_ylabel(r'Rotation $\tilde{\rho}$')
    # The legend lives in the left panel: the right one has a peak in both upper corners.
    ax_t.legend(fontsize=7, loc='lower right', frameon=False)

    ax_a.axvline(90, color='k', lw=0.8, ls=':')
    ax_a.text(92, 0, 'side lying', ha='left', va='bottom', fontsize=8)
    ax_a.set_xlim(0, 170)
    ax_a.set_xlabel('Roll angle [deg]')
    ax_a.set_ylabel('Dwell time [steps / 10 deg]')
    for ax in (ax_t, ax_a):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    for path in sys.argv[1:]:
        fig.savefig(path)
        print(f'wrote {path}')


if __name__ == '__main__':
    main()
