"""Where does the time go? Dwell time per 10 deg band of the roll.

rho(t) against t cannot separate "slower everywhere" from "stalls at one angle". Binning the
dwell time by the roll angle can: the bins sum to the steps-to-roll, so a localized
obstruction is a peak and a uniformly harder roll is a raised floor. Angle rather than rho
because rho = (1 - cos theta)/2 is strongly non-uniform in theta -- its first 0.05 covers
26 deg and its last 0.05 another 26 -- which put a spurious peak in both ends of an
equal-rho binning.

Each step is 10 ms, so a band's dwell also reads as an angular speed: 10 deg / (steps * 0.01 s).

Only the part of the episode up to the first time rho >= 0.95 counts; afterwards MIMo lies
still for the rest of the horizon. Seeds are restricted to the ones eval_rollover counts as
successful (> 75 % rolls), so the numbers stay comparable with the reported table.
"""
import glob
import json
import os
import re
import sys

import numpy as np

ROLL_THRESHOLD = 0.95
BIN_WIDTH = 10.0
EDGES = np.arange(0.0, 180.0001, BIN_WIDTH)
GROUP_RE = re.compile(r"^(\d{2}-\d{2}-\d{2})_(prone|supine)_(.+)$")


def successful_runs(group_name):
    """The run indices eval_rollover marked successful for this group, from its stored payload."""
    for path in glob.glob(os.path.expanduser('~/MIMo/.mimolab/evals/*.json')):
        payload = json.load(open(path))
        if os.path.basename(payload['group'].rstrip('/')) != group_name:
            continue
        return {int(row['run'].rsplit('_run_', 1)[1]) for row in payload['rows'] if row['successful']}
    raise SystemExit(f'No stored evaluation for {group_name}')


def angle(rho):
    """Roll angle in degrees: rho = (1 - cos theta) / 2, so rho 0.5 is side lying at 90 deg."""
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * rho, -1.0, 1.0)))


def dwell(rho, hit):
    """Steps spent in each angle band before the roll completes, for one episode."""
    counts, _ = np.histogram(angle(rho[:hit + 1]), bins=EDGES)
    return counts.astype(float)


def collect(path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data['meta']))
    keep = successful_runs(os.path.basename(meta['group']))
    episodes = {'left': [], 'right': []}
    for run in sorted({int(k.split('_')[0][3:]) for k in data.files if k.startswith('run')}):
        if run not in keep:
            continue
        rho, hits, dirs = (data[f'run{run}_rho'], data[f'run{run}_first_success'],
                           data[f'run{run}_direction'])
        for episode, hit in enumerate(hits):
            if hit > 0 and dirs[episode] in episodes:
                episodes[dirs[episode]].append((run, dwell(rho[episode], int(hit)), int(hit)))
    return meta, episodes


def report(label, rows):
    if not rows:
        print(f'  {label:14} no rolled episodes')
        return None
    table = np.array([row[1] for row in rows])
    steps = np.array([row[2] for row in rows], dtype=float)
    mean = table.mean(axis=0)
    print(f'  {label:14} {len(rows):3d} episodes / {len({row[0] for row in rows}):2d} seeds, '
          f'steps to roll {steps.mean():6.1f} +- {steps.std(ddof=1):5.1f}')
    return mean, steps


def main():
    sources = [('intact', sys.argv[1]), ('right arm missing', sys.argv[2]),
               ('both arms missing', sys.argv[3])]
    profiles = {}
    for label, path in sources:
        meta, episodes = collect(path)
        print(f'{label} ({os.path.basename(meta["group"])})')
        for direction in ('left', 'right'):
            result = report(f'rolls {direction}', episodes[direction])
            if result is not None:
                profiles[(label, direction)] = result

    print(f'\nDwell time in steps per {BIN_WIDTH:.0f} deg band (10 ms per step)')
    header = '  '.join(f'{lab[0][:5]}/{lab[1][0]}' for lab in profiles)
    print(f'{"band":>12}  {header}')
    for i in range(len(EDGES) - 1):
        cells = '  '.join(f'{profiles[lab][0][i]:7.1f}' for lab in profiles)
        print(f'{EDGES[i]:4.0f}-{EDGES[i+1]:3.0f} deg  {cells}')
    cells = '  '.join(f'{profiles[lab][0].sum():7.1f}' for lab in profiles)
    print(f'{"total":>12}  {cells}')

    print('\nMean angular speed [deg/s] over the 20-160 deg core of the roll')
    core = (EDGES[:-1] >= 20) & (EDGES[:-1] < 160)
    for lab, (mean, _) in profiles.items():
        seconds = mean[core].sum() * 0.01
        print(f'  {lab[0]:18} rolls {lab[1]:5}  {core.sum() * BIN_WIDTH / seconds:6.1f} deg/s '
              f'({mean[core].sum():5.1f} steps for {core.sum() * BIN_WIDTH:.0f} deg)')

    np.savez(sys.argv[4], edges=EDGES,
             **{f'{lab[0]}|{lab[1]}': profiles[lab][0] for lab in profiles},
             **{f'steps|{lab[0]}|{lab[1]}': profiles[lab][1] for lab in profiles})
    print(f'\nwrote {sys.argv[4]}')


if __name__ == '__main__':
    main()
