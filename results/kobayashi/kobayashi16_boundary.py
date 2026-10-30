""" Why one model rolls in several Kobayashi patterns: limbs on a classification boundary.

28.10.2026 Most models are classified into more than one movement pattern over their ten
deterministic episodes (seeds 0..9). This draws the inputs of the classification per model and
episode -- dT = T_limb - T_TR of every limb against the synchronous band (+-Th), and the net speed
of IA/IL in T_TR +- Th against the stationary threshold -- with the same functions
'kobayashi16.py' classifies with ('kobayashi16_figures.analyse'), so the patterns match its reports.

Measured at 9 months (300 mm/s, 83 ms):

* Models 3, 4 and 16: dT_CL lies at -96..-70, -100..-67 and -117..-63 ms, i.e. on the -83 ms
  boundary. The CL traces of model 3 are near-identical and shifted by one or two simulation
  steps, which is enough to switch between leading (B*, D*) and synchronous (A, C).
* Model 17: the net speed of IA is 41..457 mm/s against the 300 mm/s threshold, stationary (C) or
  moving (F). The IA traces agree until ~100 ms before T_TR and part only inside the window,
  which moves with the trunk fit.
* Model 1 is NOT real variance, though dT_IA spans -156..341 ms: the IA traces are near-identical
  in all ten episodes. IA first moves backward and then forward, so its normalised displacement
  is U-shaped; the sigmoid fitted to it is almost flat (dotted in the case figure) and its
  midpoint T_IA lands anywhere. The fit's R^2 is printed per case.

29.10.2026 Kobayashi's limb R^2 check (kobayashi16.MIN_LIMB_R2) is on by default now, so the
overview and the CL/model-17 cases show only episodes that pass it (models 3, 4, 16 and 17 keep
almost all of theirs). Model 1 fails it in every episode; its two panels are drawn from an
analysis without the check and say so. '--min_limb_r2 none' draws everything as before.

    python results/kobayashi/kobayashi16_boundary.py            # 9 months, overview + cases
    python results/kobayashi/kobayashi16_boundary.py --age 6    # overview only

No MuJoCo; reads the collected Kobayashi CSVs.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from results.kobayashi import kobayashi16 as k
from results.kobayashi.kobayashi16_figures import (analyse, setup_style, save, DEFAULT_SOURCES, HERE,
                                                   INK, MUTED, LINE, BAND)

TIMING_COLORS = {'leading': '#d4531b', 'synchronous': '#2a64c9', 'following': '#11907a', 'stationary': '#6d7686'}
PALE = '#bcc4cf'
DT_LIM = (-400, 400)
# The models the case figure takes apart, with the limb that switches; 9 months only.
CASES = {3: 'CL', 4: 'CL', 16: 'CL', 17: 'IA', 1: 'IA'}


def episode_table(es, thresh, th):
    """ One row per analysed episode: patterns, labels, dT of every limb, IA/IL net speed. """
    rows = []
    for e in es:
        st = e['stats']
        if st is None:
            continue
        f = e['filt']
        lo, hi = max(st['T_TR'] - th, 0), min(st['T_TR'] + th, f.index.max())
        net = k.calculate_average_velocity(k.calculate_velocities_df(f)[['IA', 'IL']], lo, hi).set_index('key')['mean']
        row = dict(run=e['run'], ep=e['ep'], pattern=st['Movement_Pattern_Ext'],
                   net_IA=float(net['IA']), net_IL=float(net['IL']))
        for limb in ('IA', 'IL', 'CA', 'CL'):
            row[f'dT_{limb}'] = e['fit'][limb]['T'] - e['fit']['TR']['T']
            row[f'r2_{limb}'] = e['fit'][limb]['r2']
            row[f'timing_{limb}'] = st[f'Timing_{limb}']
        for limb in ('IA', 'IL'):
            row[f'stat_{limb}'] = st[f'Stationary_{limb}']
        rows.append(row)
    df = pd.DataFrame(rows)
    # The labels come from analysis_kobayashi; check they are the threshold rule on these numbers.
    assert (df['stat_IA'] == (df['net_IA'].abs() <= thresh)).all()
    assert (df['timing_CL'] == df['dT_CL'].map(lambda x: 'leading' if x < -th else 'following' if x > th else 'synchronous')).all()
    return df


def rows_axis(ax, runs, labels, highlight):
    if labels:  # sharey: empty ticks on the other panels would erase these
        ax.set_yticks(range(len(runs)), [f'model {r}' for r in runs])
    else:
        ax.tick_params(axis='y', labelleft=False)
    for i, r in enumerate(runs):
        if r in highlight:
            ax.axhspan(i - 0.45, i + 0.45, color='#e9edf1', lw=0, zorder=0)
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ax.grid(False)


def fig_overview(df, age, thresh, th, out_dir, width):
    runs = sorted(df['run'].unique())
    y = df['run'].map({r: i for i, r in enumerate(runs)}) + np.random.default_rng(0).uniform(-0.22, 0.22, len(df))
    highlight = CASES if age == 9 else {}
    height = 1.3 + 0.2 * len(runs)  # margins below are fixed in inches, so age 6 (14 models) fits too
    fig, axes = plt.subplots(1, 6, figsize=(width, height), sharey=True,
                             gridspec_kw=dict(width_ratios=[1, 1, 1.2, 1.2, 1.2, 1.2]))
    fig.subplots_adjust(left=0.11, right=0.84, top=1 - 0.5 / height, bottom=0.8 / height, wspace=0.22)
    for ax, limb in zip(axes[:2], ('IA', 'IL')):
        ax.axvspan(0, thresh, color=BAND, lw=0, zorder=0)
        ax.axvline(thresh, color=INK, lw=0.7, ls='--')
        ax.scatter(df[f'net_{limb}'].abs().clip(upper=1000), y, s=5, lw=0, zorder=3,
                   c=np.where(df[f'stat_{limb}'], TIMING_COLORS['stationary'], TIMING_COLORS['synchronous']))
        ax.set_xlim(0, 1000)
        ax.set_xticks([0, 500])
        ax.set_title(f'{limb} stationary', fontsize=7.5)
        ax.set_xlabel('|net speed|\n[mm/s]', fontsize=7)
    for ax, limb in zip(axes[2:], ('IA', 'IL', 'CA', 'CL')):
        ax.axvspan(-th, th, color=BAND, lw=0, zorder=0)
        for x in (-th, th):
            ax.axvline(x, color=INK, lw=0.7, ls='--')
        for lab, col in TIMING_COLORS.items():
            m = df[f'timing_{limb}'] == lab
            if m.any():
                hollow = lab == 'stationary'
                ax.scatter(df.loc[m, f'dT_{limb}'].clip(*DT_LIM), y[m], s=5, lw=0.5, zorder=3,
                           facecolors='none' if hollow else col, edgecolors=col)
        ax.set_xlim(DT_LIM[0] - 20, DT_LIM[1] + 20)
        ax.set_xticks([-300, 0, 300])
        ax.set_title(f'{limb}: $\\Delta T$', fontsize=7.5)
        ax.set_xlabel('$T_{limb} - T_{TR}$\n[ms]', fontsize=7)
    for i, ax in enumerate(axes):
        rows_axis(ax, runs, i == 0, highlight)
        ax.tick_params(labelsize=6.5)
    for i, r in enumerate(runs):
        vc = df.loc[df['run'] == r, 'pattern'].value_counts()
        axes[-1].text(DT_LIM[1] + 60, i, ' '.join(f'{p}:{n}' for p, n in vc.items()), fontsize=5,
                      va='center', color=MUTED, clip_on=False)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=3.5, mfc='none' if lab == 'stationary' else c, mec=c, label=lab)
               for lab, c in TIMING_COLORS.items()]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7, handletextpad=0.2)
    fig.suptitle(f'{age} months: band synchronous $\\pm${th} ms / stationary $\\leq${thresh} mm/s, '
                 f'$\\Delta T$ clipped at $\\pm$400 ms', fontsize=7.5, x=0.11, ha='left', color=MUTED)
    save(fig, out_dir, f'boundary_overview_age{age}')


def strip(ax, sub, col, colors, runs, xlabel):
    for _, e in sub.iterrows():
        ax.scatter(e[col], runs.index(e['run']), s=16, color=colors[e.name], zorder=3, edgecolors='white', lw=0.4)
    for r in runs:  # pattern letter beside each point, alternating above/below
        for n, (_, e) in enumerate(sub[sub['run'] == r].sort_values(col).iterrows()):
            ax.text(e[col], runs.index(r) + (0.27 if n % 2 else -0.27), e['pattern'], fontsize=5.5,
                    ha='center', va='center', color=INK)
    ax.set_yticks(range(len(runs)), [f'model {r}' for r in runs])
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ax.grid(False)
    ax.set_xlabel(xlabel)


def traces(ax, es, run, limb, color_of, normalise, fits=False):
    ax.axvline(0, color=INK, lw=0.6)
    for e in es:
        if e['run'] != run or e['stats'] is None:
            continue
        f = e['filt']
        t = e['t'] - e['fit']['TR']['T']
        yv = f[limb].values
        tr = f['TR'].values
        if normalise:
            yv = (yv - yv.min()) / (yv.max() - yv.min())
            ax.plot(t, (tr - tr.min()) / (tr.max() - tr.min()), color=PALE, lw=0.7, zorder=1)
        c = color_of(e)
        ax.plot(t, yv, color=c, lw=1.0)
        if fits:  # the sigmoid kobayashi16 fits; its midpoint is T_limb
            p = e['fit'][limb]
            ax.plot(t, 1 / (1 + np.exp(-(p['b0'] + p['b1'] * e['t']))), color=c, lw=0.8, ls=':')
            ax.plot(p['T'] - e['fit']['TR']['T'], 0.5, marker='|', ms=6, mew=1.2, color=c)
    ax.set_xlabel('time relative to $T_{TR}$ [ms]')


def fig_cases(es, df, es_all, df_all, thresh, th, out_dir, width, checked):
    """ 'es'/'df' as analysed, 'es_all'/'df_all' without the limb R^2 check: model 1's panels
    come from those, since the check excludes every one of its episodes. """
    fig, axes = plt.subplots(2, 3, figsize=(width, 0.7 * width))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.94, bottom=0.17, wspace=0.42, hspace=0.75)
    tc = lambda timing: {i: TIMING_COLORS[v] for i, v in timing.items()}
    stat_c = lambda stat: {i: TIMING_COLORS['stationary' if v else 'synchronous'] for i, v in stat.items()}

    runs = [r for r, limb in CASES.items() if limb == 'CL']
    ax = axes[0, 0]
    sub = df[df['run'].isin(runs)]
    ax.axvspan(-th, th, color=BAND, lw=0, zorder=0)
    ax.axvline(-th, color=INK, lw=0.7, ls='--')
    strip(ax, sub, 'dT_CL', tc(sub['timing_CL']), runs, '$\\Delta T_{CL}$ [ms]')
    ax.set_xlim(-130, -50)
    ax.set_title('CL at the $-83$ ms boundary', fontsize=8)

    ax = axes[0, 1]
    sub = df[df['run'] == 17].assign(abs_IA=lambda d: d['net_IA'].abs())
    ax.axvspan(0, thresh, color=BAND, lw=0, zorder=0)
    ax.axvline(thresh, color=INK, lw=0.7, ls='--')
    strip(ax, sub, 'abs_IA', stat_c(sub['stat_IA']), [17], '|net speed of IA| [mm/s]')
    ax.set_xlim(0, 520)
    ax.set_title('IA at the stationary threshold', fontsize=8)

    ax = axes[0, 2]
    sub = df_all[df_all['run'] == 1]
    ax.axvspan(-th, th, color=BAND, lw=0, zorder=0)
    for x in (-th, th):
        ax.axvline(x, color=INK, lw=0.7, ls='--')
    strip(ax, sub, 'dT_IA', tc(sub['timing_IA']), [1], '$\\Delta T_{IA}$ [ms]')
    ax.set_xlim(-200, 380)
    ax.set_title('IA timing spreads by 0.5 s', fontsize=8)

    timing_of = lambda limb: (lambda e: TIMING_COLORS[e['stats'][f'Timing_{limb}']])
    ax = axes[1, 0]
    traces(ax, es, 3, 'CL', timing_of('CL'), True)
    for x in (-th, th):
        ax.axvline(x, color=INK, lw=0.7, ls='--')
    ax.set_xlim(-300, 130)
    ax.set_ylabel('normalised')
    ax.set_title('model 3: CL (trunk grey)', fontsize=8)
    ax = axes[1, 1]
    ax.axvspan(-th, th, color=BAND, lw=0, zorder=0)
    traces(ax, es, 17, 'IA', lambda e: TIMING_COLORS['stationary' if e['stats']['Stationary_IA'] else 'synchronous'], False)
    ax.set_xlim(-300, 130)
    ax.set_ylabel('IA [mm]')
    ax.set_title('model 17: IA, window shaded', fontsize=8)
    ax = axes[1, 2]
    traces(ax, es_all, 1, 'IA', timing_of('IA'), True, fits=True)
    for x in (-th, th):
        ax.axvline(x, color=INK, lw=0.7, ls='--')
    ax.set_xlim(-300, 380)
    ax.set_ylabel('normalised')
    ax.set_title('model 1 (excluded): IA' if checked else 'model 1: IA, its fit dotted', fontsize=8)
    handles = [plt.Line2D([], [], ls='', marker='o', ms=4, color=c, label=lab) for lab, c in TIMING_COLORS.items()]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7.5, handletextpad=0.2, bbox_to_anchor=(0.5, -0.01))
    save(fig, out_dir, 'boundary_cases_age9')


def summary(df):
    for run, limb in CASES.items():
        sub = df[df['run'] == run]
        pats = ' '.join(f'{p}:{n}' for p, n in sub['pattern'].value_counts().items())
        net = (f"|net| {sub[f'net_{limb}'].abs().min():4.0f}..{sub[f'net_{limb}'].abs().max():4.0f} mm/s, "
               if f'net_{limb}' in sub else '')  # only IA/IL have a stationary test
        print(f"model {run:2d} {limb}: dT {sub[f'dT_{limb}'].min():+5.0f}..{sub[f'dT_{limb}'].max():+5.0f} ms, " + net +
              f"fit R^2 {sub[f'r2_{limb}'].min():.2f}..{sub[f'r2_{limb}'].max():.2f}  [{pats}]")
    moving = df[~df['stat_IA']]
    print("IA fit R^2 of moving IA by timing (median, n): " + ', '.join(
        f"{t} {g['r2_IA'].median():.2f} ({len(g)})" for t, g in moving.groupby('timing_IA')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--age', type=int, default=9, choices=sorted(DEFAULT_SOURCES))
    p.add_argument('--data', help="Collected Kobayashi CSV (default: the age's metabolicpen34 collection).")
    p.add_argument('--thresh', type=int, default=300)
    p.add_argument('--range', type=int, default=83)
    p.add_argument('--out_dir', default=os.path.join(HERE, 'figures'))
    p.add_argument('--width', type=float, default=5.6)
    p.add_argument('--min_limb_r2', type=lambda v: None if v.lower() == 'none' else float(v),
                   default=k.MIN_LIMB_R2, help="Kobayashi's limb R^2 check; 'none' = off.")
    args = p.parse_args()

    setup_style()
    path = args.data or DEFAULT_SOURCES[args.age]
    es = analyse(path, args.age, args.thresh, args.range, args.min_limb_r2)
    df = episode_table(es, args.thresh, args.range)
    print(f"{len(df)} episodes; patterns " + ', '.join(f'{p}:{n}' for p, n in df['pattern'].value_counts().items()))
    os.makedirs(args.out_dir, exist_ok=True)
    fig_overview(df, args.age, args.thresh, args.range, args.out_dir, args.width)
    if args.age == 9 and args.data is None:
        es_all = es if args.min_limb_r2 is None else analyse(path, args.age, args.thresh, args.range, None)
        df_all = episode_table(es_all, args.thresh, args.range)
        summary(df_all)  # model 1 has no episode left under the check
        fig_cases(es, df, es_all, df_all, args.thresh, args.range, args.out_dir, args.width,
                  args.min_limb_r2 is not None)
