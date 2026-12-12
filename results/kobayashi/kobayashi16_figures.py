""" Thesis figures for the Kobayashi (2016) analysis of MIMo's rolls.

22.10.2026 Draws, from the collected episodes and the same functions 'kobayashi16.py' classifies
with:

* the pipeline on one example episode: displacement under the roll strip of
  'kobayashi16_render.py', the 6 Hz filter, the sigmoid fits (also against the old logit-OLS fit),
  the stationary test and the timing against the trunk,
* the results against Kobayashi: support and movement patterns at 6 and 9 months, the normalised
  velocities over all four ages, the distribution of dT per limb, and the trunk's time course
  against the infants'.

Every figure is written as PDF and PNG at a fixed width ('--width', 5.6 in like the other thesis
figures) without 'bbox_inches="tight"', so '\\includegraphics' needs no scale factor.
The style is the one of the pipeline explainer page: one colour per marker, used for that limb in
every figure and in the renders, recessive axes, a blue band for "synchronous"/the window.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from sklearn.metrics import r2_score

# 24.10.2026 Run as a plain script ('python kobayashi16_figures.py', from anywhere), sys.path[0] is
# this directory, so 'results' was not importable -- and a stray 'results/' left here by an earlier
# run from this directory (the cwd-relative --out_dir) was picked up as an empty namespace package
# instead: "cannot import name 'kobayashi16' from 'results.kobayashi' (unknown location)". Put the
# repo root first, and resolve every default path against it rather than the cwd.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from results.signal_utils import smooth_x_butterworth
from results.kobayashi import kobayashi16 as k

LIMBS = ['TR', 'IA', 'IL', 'CA', 'CL']
LIMB_COLORS = {'TR': '#1d2633', 'IA': '#d4531b', 'IL': '#b98a00', 'CA': '#2a64c9', 'CL': '#11907a'}
INK, MUTED, LINE = '#18202b', '#5a6574', '#d5dbe2'
BAND = (43 / 255, 85 / 255, 198 / 255, 0.10)
BAND_WARN = (212 / 255, 83 / 255, 27 / 255, 0.09)
KOB, OTHER, MIMO = '#6d7686', '#bcc4cf', '#e3842b'
AGE_COLORS = {1: '#808080', 3: '#aa805a', 6: '#d57f34', 9: '#ff7f0e'}  # as in the thesis notebooks
SUPPORT_SHORT = ['TS', 'IA', 'IAb', 'IL', 'ILb', 'NS']
# Kobayashi et al. (2016) Fig. 6, older group, read off the figure.
KOBAYASHI_V = {'TR': 1.07, 'CA': 1.16, 'CL': 1.04}
# Kobayashi's median dT of CL, +0.28 s. 24.10.2026 Scaled by --range/250 ms like the window itself:
# 280 ms at Kobayashi's own 250 ms, 280/3 at the 83 ms of the paper's MIMo-time-scaled analysis.
KOBAYASHI_DT_CL_MS = 280.0
KOBAYASHI_RANGE_MS = 250.0

HERE = os.path.join(ROOT, 'results', 'kobayashi')
DEFAULT_SOURCES = {
    1: os.path.join(HERE, 'metabolicpen_age1/26-10-08_supine_age1_metabolicpen34_kobayashicollect.csv'),
    3: os.path.join(HERE, 'metabolicpen_age3/26-10-12_supine_age3_metabolicpen34_kobayashicollect.csv'),
    6: os.path.join(HERE, 'metabolicpen_age6/26-10-08_supine_age6_metabolicpen34_kobayashicollect.csv'),
    9: os.path.join(HERE, 'metabolicpen/26-10-11_supine_age9_metabolicpen34_kobayashicollect.csv')}
DEFAULT_REFDATA = '/home/lphilipp/MIMo/results/kobayashi/refdata'
THESIS_FONT = '/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Light.ttf'


def setup_style():
    """ Roboto Light like the thesis notebooks ('results/jupyter_header.py' on the thesis drive),
    found wherever it is installed; DejaVu Sans if it is nowhere. """
    candidates = [THESIS_FONT] + [f for f in font_manager.findSystemFonts() if f.endswith('Roboto-Light.ttf')]
    family = 'DejaVu Sans'
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            regular = path.replace('Roboto-Light', 'Roboto-Regular')
            if os.path.exists(regular):
                font_manager.fontManager.addfont(regular)
            family = 'Roboto'
            break
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [family, 'DejaVu Sans'], 'font.weight': 'light',
        'mathtext.fontset': 'custom', 'mathtext.rm': family, 'mathtext.it': f'{family}:italic',
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'legend.fontsize': 8,
        'text.color': INK, 'axes.labelcolor': MUTED, 'axes.edgecolor': LINE, 'axes.linewidth': 0.8,
        'xtick.color': LINE, 'ytick.color': LINE, 'xtick.labelcolor': MUTED, 'ytick.labelcolor': MUTED,
        'xtick.major.size': 3, 'ytick.major.size': 0, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': LINE, 'grid.linestyle': (0, (2, 3)),
        'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.titlelocation': 'left',
        'axes.titlecolor': INK, 'lines.linewidth': 1.8, 'lines.solid_capstyle': 'round',
        'legend.frameon': False, 'figure.dpi': 150, 'savefig.dpi': 300, 'pdf.fonttype': 42,
    })


def save(fig, out_dir, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'{name}.{ext}'), transparent=False, facecolor='white')
    plt.close(fig)
    print(f"Wrote {name}.pdf/.png")


# ---------------------------------------------------------------- analysis, as in kobayashi16.py

def analyse(path, age, thresh, th, min_limb_r2=k.MIN_LIMB_R2, Th=None):
    """ Every episode of one collected CSV, through the functions of kobayashi16.py. An episode
    analysis_kobayashi rejects (trunk fit, or with 'min_limb_r2' a moving limb's) has stats None.
    'th' is T_H, the stationary window. 03.11.2026 'Th' is the synchronous band: None = th (the old
    behaviour, which kobayashi16_boundary.py relies on), 'auto' = 10 % of the max |dT| of this CSV
    as in 'kobayashi16.py --th auto', or a number in ms. """
    out = []
    df = pd.read_csv(path, index_col=['Run', 'Episode', 'Time'])
    for (run, ep), d in df.groupby(['Run', 'Episode']):
        d = k.crop_until_milestone(d, 'Side_Lying')
        if len(d) <= k.MIN_SAMPLES:
            continue
        d = k.relabel_right_left_limbs_in_rolling_direction(d)
        k.reorient_rollover(d)
        d = d.droplevel(['Run', 'Episode'])[LIMBS]
        d.index = np.round(d.index.values, 6)
        fs = 1000.0 / np.diff(d.index.values)[0]
        f = d.apply(lambda s: smooth_x_butterworth(s.values, fs=fs))
        e = {'age': age, 'run': int(run), 'ep': int(ep), 't': d.index.values, 'raw': d, 'filt': f, 'fit': {}}
        for limb in LIMBS:
            rec, (b0, b1), (lo, hi) = k.fit_normalized_to_sigmoid(f[limb].copy())
            e['fit'][limb] = dict(b0=b0, b1=b1, lo=lo, hi=hi, r2=r2_score(f[limb], rec), T=-b0 / b1,
                                  V=k.calculate_max_sigmoid_velocity(b1))
        e['stats'] = k.analysis_kobayashi(f.copy(), thresh=thresh, T_H=th, min_limb_r2=min_limb_r2,
                                          Th=None if Th == 'auto' else Th)
        out.append(e)
    analysed = [e['stats'] for e in out if e['stats'] is not None]
    if Th == 'auto':
        Th = k.kobayashi_th(analysed)
        for stats in analysed:
            k.label_timings(stats, Th)
    for stats in analysed:
        stats['Support_Pattern'] = k.classify_support(stats)

        # If trunk fit is OK, but a limb fit is not, then we still classify support pattern, but
        # we do not classify movement patterns.
        if not stats['R2_Limb_Failed']:
            stats['Movement_Pattern_Ext'] = k.classify_movement_extended(stats)
            stats['Movement_Pattern'] = k.classify_movement(stats)
    print(f"Age {age}: {len(out)} episodes, {len(analysed)} analysed support, {sum(a['R2_Limb_Failed'] for a in analysed)} analysed movement.")
    return out


def old_ols_fit(series):
    """ The thesis-era fit: clip to [1e-5, 1 - 1e-5], logit, ordinary least squares. """
    y = (series.values - series.min()) / (series.max() - series.min())
    y = np.clip(y, 1e-5, 1 - 1e-5)
    b1, b0 = np.polyfit(series.index.values, np.log(y / (1 - y)), 1)
    return b0, b1


sigmoid = lambda b0, b1, t: 1.0 / (1.0 + np.exp(-(b0 + b1 * t)))


# ---------------------------------------------------------------- pipeline figures

def direct_labels(ax, x, ys, min_gap):
    """ Limb names at the right end of their curves, pushed apart vertically by at least
    'min_gap' (data units) so they never overlap. """
    items = sorted(ys.items(), key=lambda kv: kv[1])
    placed = []
    for limb, y in items:
        if placed and y - placed[-1][1] < min_gap:
            y = placed[-1][1] + min_gap
        placed.append((limb, y))
    for limb, y in placed:
        ax.annotate(limb, (x, y), xytext=(4, 0), textcoords='offset points', va='center', ha='left',
                    color=LIMB_COLORS[limb], fontsize=8, fontweight='normal', annotation_clip=False)


def fig_strip_displacement(e, strip_dir, out_dir, width):
    meta = json.load(open(os.path.join(strip_dir, 'roll_strip.json')))
    strip = plt.imread(os.path.join(strip_dir, 'roll_strip.png'))
    t = e['t']
    times = np.array(meta['strip_times_ms'])
    n = len(times)
    spacing = (times[-1] - times[0]) / (n - 1)
    h_img = width * strip.shape[0] / strip.shape[1] * 0.92
    fig = plt.figure(figsize=(width, h_img + 2.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[h_img, 2.1], hspace=0.08, left=0.1, right=0.94, top=0.99, bottom=0.14)
    ax_img, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    x0, x1 = times[0] - spacing / 2, times[-1] + spacing / 2
    ax_img.imshow(strip, extent=(x0, x1, 0, 1), aspect='auto', interpolation='lanczos')
    ax_img.set_xlim(x0, x1)
    ax_img.axis('off')
    for limb in LIMBS:
        ax.plot(t, e['raw'][limb].values, color=LIMB_COLORS[limb], lw=1.8)
    for tm in times:
        ax.axvline(tm, color=LINE, lw=0.8, zorder=0)
    ax.set_xlim(x0, x1)
    ax.set_xlabel('Time [ms]')
    ax.set_ylabel('Lateral displacement [mm]')
    lo, hi = e['raw'].values.min(), e['raw'].values.max()
    direct_labels(ax, t[-1], {l: e['raw'][l].values[-1] for l in LIMBS}, (hi - lo) * 0.075)
    save(fig, out_dir, 'roll_strip_displacement')


# 22.10.2026 The pipeline panels draw into a Figure *or* a SubFigure, so that fig_pipeline can stack
# them into one figure (filter -> sigmoid -> stationary) without a second copy of the plotting code.
def small_multiples(fig, n=5):
    axes = fig.subplots(1, n, sharex=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.27, wspace=0.42)
    return axes


def fig_filter(e, out_dir, width):
    fig = plt.figure(figsize=(width, FILTER_H))
    draw_filter(fig, e)
    save(fig, out_dir, 'pipeline_filter')


def draw_filter(fig, e):
    axes = small_multiples(fig)
    t = e['t']
    for ax, limb in zip(axes, LIMBS):
        c = LIMB_COLORS[limb]
        ax.scatter(t, e['raw'][limb].values, s=4, color=c, alpha=0.45, lw=0)
        ax.plot(t, e['filt'][limb].values, color=c, lw=1.5)
        ax.set_title(limb, color=c, fontweight='normal')
        ax.set_xticks([0, 200, 400])
    axes[0].set_ylabel('[mm]')
    fig.supxlabel('Time [ms]', fontsize=9, color=MUTED, y=0.0, va='bottom')


def fig_fits(e, out_dir, width, with_ols):
    fig = plt.figure(figsize=(width, FITS_H))
    draw_fits(fig, e, with_ols)
    save(fig, out_dir, 'pipeline_sigmoid_fits_ols' if with_ols else 'pipeline_sigmoid_fits')


def draw_fits(fig, e, with_ols):
    axes = small_multiples(fig)
    t = e['t']
    tt = np.linspace(t[0], t[-1], 200)
    T_TR = e['fit']['TR']['T']
    stats = e['stats']
    for ax, limb in zip(axes, LIMBS):
        F, c = e['fit'][limb], LIMB_COLORS[limb]
        used = limb in ('TR', 'CA', 'CL') or (stats is not None and not stats[f'Stationary_{limb}'])
        # LP 24.10.2026 Always alpha=1, do not 'hide' a stationary limb.
        alpha = 1.0 # if used else 0.35
        yn = (e['filt'][limb].values - F['lo']) / (F['hi'] - F['lo'])
        ax.scatter(t, yn, s=4, color=c, alpha=0.5 * alpha, lw=0)
        ax.plot(tt, sigmoid(F['b0'], F['b1'], tt), color=c, lw=1.6, alpha=alpha)
        if with_ols:
            b0, b1 = old_ols_fit(e['filt'][limb])
            ax.plot(tt, sigmoid(b0, b1, tt), color=INK, lw=1.0, ls=(0, (3, 2)), alpha=0.8)
        if t[0] <= F['T'] <= t[-1]:
            ax.axvline(F['T'], color=c, lw=0.9, ls=(0, (2, 2)), alpha=alpha)
        if limb != 'TR':
            ax.axvline(T_TR, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        ax.set_ylim(-0.08, 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticks([0, 200, 400])
        ax.set_title(limb, color=c, fontweight='normal', alpha=max(alpha, 0.6))
        #ax.text(0.03, 0.97, f"$R^2$ {F['r2']:.2f}\nV {F['V']:.1f}/s", transform=ax.transAxes, va='top',
        #        fontsize=7, color=MUTED)
    axes[0].set_ylabel('Normalised')
    fig.supxlabel('Time [ms]', fontsize=9, color=MUTED, y=0.0, va='bottom')


def fig_stationary(e, out_dir, width, thresh):
    fig = plt.figure(figsize=(width, STATIONARY_H))
    draw_stationary(fig, e, thresh)
    save(fig, out_dir, 'pipeline_stationary')


def draw_stationary(fig, e, thresh):
    stats, t = e['stats'], e['t']
    T_TR, th = stats['T_TR'], stats['T_H']
    a, b = max(T_TR - th, 0), min(T_TR + th, t[-1])
    v = k.calculate_velocities_df(e['filt'])
    m = (t >= a) & (t <= b)
    axes = fig.subplots(1, 2, sharey=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.2, wspace=0.28)
    for ax, limb in zip(axes, ('IA', 'IL')):
        c, vm = LIMB_COLORS[limb], v[limb].values[m].mean()
        ax.axhspan(-thresh, thresh, color=BAND_WARN, lw=0)
        ax.axvspan(a, b, color=BAND, lw=0)
        ax.axvline(T_TR, color=INK, lw=0.9, ls=(0, (4, 3)))
        ax.axhline(0, color=LINE, lw=0.8)
        ax.plot(t, v[limb].values, color=c, lw=1.6)
        ax.plot([a, b], [vm, vm], color=INK, lw=2.2, solid_capstyle='butt')
        state = 'stationary' if stats[f'Stationary_{limb}'] else 'moving'
        ax.set_title(f"{limb}: {vm:.0f} mm/s, {state}", color=c, fontweight='normal')
        ax.set_xlabel('Time [ms]')
        lo, hi = min(v[limb].min(), -thresh, vm), max(v[limb].max(), thresh, vm)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.16 * (hi - lo))
        ax.text(T_TR, hi + 0.14 * (hi - lo), r' $T_\mathrm{TR}$', ha='left', va='top', fontsize=7.5, color=INK)
    axes[0].set_ylabel('v [mm/s]')


FILTER_H, FITS_H, STATIONARY_H, ARROW_H = 1.95, 2.05, 2.0, 0.42


def fig_pipeline(e, out_dir, width, thresh):
    """ Filter, sigmoid fit and stationary test stacked, with an arrow naming each step between them. """
    heights = [FILTER_H, ARROW_H, FITS_H, ARROW_H, STATIONARY_H]
    fig = plt.figure(figsize=(width, sum(heights)))
    filt, gap1, fits, gap2, stat = fig.subfigures(len(heights), 1, height_ratios=heights, hspace=0)
    draw_filter(filt, e)
    draw_fits(fits, e, with_ols=False)
    draw_stationary(stat, e, thresh)
    th = e['stats']['T_H']
    #steps = ((gap1, 'Sigmoid fit per marker (GLM): onset time T, velocity V'),
    steps = ((gap1, 'Sigmoid fit per marker'),
             (gap2, rf'IA, IL: mean v within $T_\mathrm{{TR}} \pm {th:.0f}$ ms vs. $\pm {thresh:.0f}$ mm/s'))
    for gap, label in steps:
        gap.add_artist(FancyArrowPatch((0.5, 0.92), (0.5, 0.08), transform=gap.transSubfigure,
                                       arrowstyle='-|>', mutation_scale=11, lw=1.3, color=MUTED))
        gap.text(0.53, 0.5, label, transform=gap.transSubfigure, ha='left', va='center', fontsize=7.5, color=MUTED)
    save(fig, out_dir, 'pipeline_overview')


def fig_timing(e, out_dir, width):
    stats = e['stats']
    rows = ['IA', 'IL', 'CA', 'CL']
    dts = {l: stats[f'T_{l}'] - stats['T_TR'] for l in rows
           if not (l in ('IA', 'IL') and stats[f'Stationary_{l}'])}
    th = stats['Th']
    lim = max(200, *(abs(v) for v in dts.values())) * 1.12
    fig, ax = plt.subplots(figsize=(width, 1.75))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.25)
    ax.axvspan(-th, th, color=BAND, lw=0)
    ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 3)))
    ax.grid(False)
    names = {'leading': 'leading', 'synchronous': 'synchronous', 'following': 'following'}
    for i, limb in enumerate(rows):
        y = len(rows) - 1 - i
        ax.axhline(y, color=LINE, lw=0.6, ls=(0, (2, 3)), zorder=0)
        if limb not in dts:
            ax.text(-th - 6, y, 'stationary', ha='right', va='center', fontsize=7.5, color=MUTED)
            continue
        x = np.clip(dts[limb], -lim, lim)
        ax.scatter([x], [y], s=46, color=LIMB_COLORS[limb], zorder=3, lw=0)
        ax.annotate(f"{dts[limb]:+.0f} ms, {names[stats[f'Timing_{limb}']]}", (x, y), xytext=(0, 7),
                    textcoords='offset points', ha='center', fontsize=7.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows[::-1])
    for tick, limb in zip(ax.get_yticklabels(), rows[::-1]):
        tick.set_color(LIMB_COLORS[limb])
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(r'$\Delta T = T_\mathrm{limb} - T_\mathrm{TR}$ [ms]')
    for x, s, ha in ((-lim, ' leading', 'left'), (lim, 'following ', 'right'), (0, 'synchronous', 'center')):
        ax.text(x, len(rows) - 0.35, s, ha=ha, va='bottom', fontsize=7.5, color=MUTED)
    save(fig, out_dir, 'pipeline_timing')


# ---------------------------------------------------------------- result figures

def pct(n, total):
    return 100.0 * n / total if total else 0.0


def support_pct(es):
    return np.array([pct(sum(e['stats']['Support_Pattern'] == p for e in es), len(es)) for p in k.SUPPORT_PATTERNS])


# 22.10.2026 One MIMo bar per pattern: X* (CL leading) is folded into X and the tick says so
# (B/B*), instead of stacking X* on top in a second shade.
# 03.11.2026 X* is stacked on top of X again, but hatched in the same colour rather than in a
# second shade, so the bar's total (and the JS divergence, which compares the totals) is
# unchanged and the ticks are Kobayashi's plain A-F. The legend names the hatching.
MOVEMENT_TICKS = list('ABCDEF')
# 31.10.2026 --no_star: only Kobayashi's original A-F, X* goes into R like any other combination.
STAR = True
STAR_HATCH = '//////'


def movement_ticks():
    return MOVEMENT_TICKS


def movement_split(es, star=None):
    """ Shares of X and of X* among the episodes that are not R, per pattern A-F, plus the R share
    of all episodes. Without STAR (or star=False) the X* count as R and the second array is all
    zero. """
    ext = [e['stats']['Movement_Pattern_Ext'] for e in es if not e['stats']['R2_Limb_Failed']]
    if not (STAR if star is None else star):
        ext = ['R' if p.endswith('*') else p for p in ext]
    non_r = [p for p in ext if p != 'R']
    base = np.array([pct(non_r.count(p), len(non_r)) for p in 'ABCDEF'])
    star = np.array([pct(non_r.count(p + '*'), len(non_r)) for p in 'ABCDEF'])
    return base, star, pct(len(ext) - len(non_r), len(ext))


def movement_folded(es):
    """ Share of A-F among the episodes that are not R, X* counted as X (or as R without STAR). """
    base, star, r_share = movement_split(es)
    return base + star, r_share


def tint(color, amount=0.3):
    """ 'color' mixed with white, 'amount' of the colour left: the ground of a hatched bar. """
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - amount * (1 - rgb))


def hatched_bar(ax, x, heights, width, color, bottom=0):
    """ The X* part of a bar: hatched in 'color' on a pale tint of it, no outline. """
    with plt.rc_context({'hatch.color': color, 'hatch.linewidth': 0.7}):
        ax.bar(x, heights, width, bottom=bottom, color=tint(color), edgecolor=color, hatch=STAR_HATCH, lw=0)


def star_handle(color):
    return Rectangle((0, 0), 1, 1, facecolor=tint(color), edgecolor=color, hatch=STAR_HATCH, lw=0)


def js_divergence(p, q):
    """ Squared Jensen-Shannon distance x 100, natural log -- what kobayashi16_statistics.py prints. """
    # 03.11.2026 Undefined when one side has no episode at all (e.g. MIMo without the star patterns
    # at Th 20 ms: every roll is R); it used to come out as a negative number.
    if np.sum(p) <= 0 or np.sum(q) <= 0:
        return np.nan
    p, q = np.asarray(p, float) / np.sum(p), np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2
    kl = lambda a: np.sum(np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.where(m > 0, m, 1)), 0))
    return 100 * (kl(p) + kl(q)) / 2


def load_ref(refdata, kind, study, age):
    """ A study's pattern shares, or None. 03.11.2026 Movement patterns under STAR come from
    movement_ext_<study>_age<age>.npy (kobayashi_table1.py) where it exists: (2, 6), X and X*, in %
    of the study's trials, normalised here over A-F plus X* -- the denominator MIMo's bars use. The
    plain movement_<study> files are normalised over A-F alone. """
    if kind == 'movement' and STAR:
        path = os.path.join(refdata, f'movement_ext_{study}_age{age}.npy')
        if os.path.exists(path):
            ext = np.load(path)
            return 100 * ext / ext.sum()
    path = os.path.join(refdata, f'{kind}_{study}_age{age}.npy')
    return np.load(path) if os.path.exists(path) else None


def fig_patterns(data, refdata, out_dir, width):
    others = {6: 'siegel', 9: '21'}
    fig, axes = plt.subplots(2, 2, figsize=(width, 3.6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.84, bottom=0.08, hspace=0.62, wspace=0.08)
    for col, age in enumerate((6, 9)):
        es = [e for e in data[age] if e['stats'] is not None]
        for row, kind in enumerate(('support', 'movement')):
            ax = axes[row, col]
            cats = SUPPORT_SHORT if kind == 'support' else movement_ticks()
            x = np.arange(len(cats))
            kob = load_ref(refdata, kind, '16', age)
            other = load_ref(refdata, kind, others[age], age)
            groups = [('kob', kob)] + ([('other', other)] if other is not None else []) + [('mimo', None)]
            w = 0.8 / len(groups)
            for j, (name, vals) in enumerate(groups):
                xs = x - 0.4 + w * (j + 0.5)
                if name == 'mimo':
                    if kind == 'support':
                        mimo = support_pct(es)
                        ax.bar(xs, mimo, w * 0.92, color=MIMO, lw=0)
                    else:
                        base, star, r_share = movement_split(es)
                        mimo = base + star
                        ax.bar(xs, base, w * 0.92, color=MIMO, lw=0)
                        if STAR:
                            hatched_bar(ax, xs, star, w * 0.92, MIMO, bottom=base)
                else:
                    c = KOB if name == 'kob' else OTHER
                    if vals.ndim == 2:  # X and X* from movement_ext
                        ax.bar(xs, vals[0], w * 0.92, color=c, lw=0)
                        hatched_bar(ax, xs, vals[1], w * 0.92, c, bottom=vals[0])
                    else:
                        ax.bar(xs, vals, w * 0.92, color=c, lw=0)
            title = f"{'Support' if kind == 'support' else 'Movement'} patterns, {age} m.o."
            # 03.11.2026 JS for every pair of the three, not only Kobayashi-MIMo. Movement under
            # STAR as "X (Y)": X without the star patterns -- the plain A-F refdata against MIMo
            # with X* counted as R, i.e. what --no_star plots -- and Y with them, X and X* summed
            # on every side, i.e. the bar heights in this figure. Siegel has no X* breakdown, so
            # its X and Y use the same A-F.
            folded = {'Kob': kob.sum(axis=0) if kob.ndim == 2 else kob, 'MIMo': mimo}
            if other is not None:
                folded['Other'] = other.sum(axis=0) if other.ndim == 2 else other
            plain = None
            if kind == 'movement' and STAR:
                plain = {'Kob': np.load(os.path.join(refdata, f'movement_16_age{age}.npy')),
                         'MIMo': movement_split(es, star=False)[0]}
                if other is not None:
                    plain['Other'] = np.load(os.path.join(refdata, f'movement_{others[age]}_age{age}.npy'))
            lines = []
            for a, b in (('Kob', 'MIMo'), ('Kob', 'Other'), ('Other', 'MIMo')):
                if a not in folded or b not in folded:
                    continue
                fmt = lambda v: '\u2013' if np.isnan(v) else f'{v:.1f}'
                js = fmt(js_divergence(folded[a], folded[b]))
                if plain is not None:
                    js = f"{fmt(js_divergence(plain[a], plain[b]))} ({js})"
                lines.append(f"JS {a}\u2013{b} {js}")
                print(f"{kind} {age} m.o.: JS {a}-{b} {js}")
            if kind == 'movement':
                lines.append(f"R {r_share:.0f} %")
            sub = '\n'.join(lines)
            ax.set_title(title, fontweight='normal')
            # 03.11.2026 Inside the axes, top right, instead of above it next to the title.
            ax.text(0.98, 0.97, sub, transform=ax.transAxes, ha='right', va='top', fontsize=7.5,
                    color=MUTED, linespacing=1.3)
            ax.set_xticks(x)
            ax.set_xticklabels(cats)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            if col == 0:
                ax.set_ylabel('Rolls [%]')
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (KOB, OTHER, MIMO)]
    labels = ['Kobayashi 2016', 'Other', 'MIMo']
    if STAR:
        handles.append(star_handle(MUTED))
        labels.append('hatched: CL leading (X*)')
    fig.legend(handles, labels, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.54, 1.0),
               handlelength=1.0, columnspacing=1.2)
    save(fig, out_dir, 'patterns')


def fig_patterns_by_age(data, out_dir, width):
    """ MIMo only: support (left) and movement patterns (right), one bar per age. Movement shares are
    among the non-R episodes like in fig_patterns, so the R share goes into the legend. """
    ages = sorted(data)
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.8), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.7, bottom=0.12, wspace=0.08)
    w = 0.8 / len(ages)
    labels = []
    for j, age in enumerate(ages):
        es = [e for e in data[age] if e['stats'] is not None]
        base, star, r_share = movement_split(es)
        labels.append(f'{age} m.o. (n {len(es)}, R {r_share:.0f} %)')
        xs = np.arange(6) - 0.4 + w * (j + 0.5)
        axes[0].bar(xs, support_pct(es), w * 0.9, color=AGE_COLORS[age], lw=0)
        axes[1].bar(xs, base, w * 0.9, color=AGE_COLORS[age], lw=0)
        if STAR:
            hatched_bar(axes[1], xs, star, w * 0.9, AGE_COLORS[age], bottom=base)
    for ax, title, cats in ((axes[0], 'Support patterns', SUPPORT_SHORT), (axes[1], 'Movement patterns', movement_ticks())):
        ax.set_title(title, fontweight='normal')
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(cats)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
    axes[0].set_ylabel('Rolls [%]')
    handles = [Rectangle((0, 0), 1, 1, color=AGE_COLORS[a]) for a in ages]
    if STAR:
        handles.append(star_handle(MUTED))
        labels.append('hatched: CL leading (X*)')
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.54, 1.0), handlelength=1.0,
               columnspacing=1.2)
    save(fig, out_dir, 'patterns_by_age')


# 22.10.2026 Kobayashi et al. (2021) Fig. 4 for MIMo: one row per seed (their infant), one cell per
# episode (their trial). Kobayashi's underline marks a roll against the encouraged direction, which
# MIMo has no counterpart of; here it marks X*, the CL-leading variant counted as X in fig_patterns.
PATTERN_COLORS = {'A': '#86c9ec', 'B': '#7cc02a', 'C': '#fcc874', 'D': '#f08228', 'E': '#f4aed3',
                  'F': '#b273d2', 'o': '#d8dbe0'}
DOT = '\u2022'


def collect_tries(log_path):
    """ Per run, whether each try rolled, from the collect log: the CSV only holds the rolls,
    numbered consecutively, so it cannot say which tries failed or list a run that never rolled. """
    tries, run = {}, None
    for line in open(log_path):
        if line.startswith('Found run '):
            run = int(line.split()[2].rstrip('!'))
            tries[run] = []
        elif line.startswith('Success!') or line.startswith('No Success!'):
            tries[run].append(line.startswith('Success!'))
    return tries


def roll_directions(csv_path):
    """ Whether each collected roll went to the left, including the ones too short to analyse. """
    df = pd.read_csv(csv_path, index_col=['Run', 'Episode', 'Time'])
    out = {}
    for (run, ep), d in df.groupby(['Run', 'Episode']):
        cropped = k.crop_until_milestone(d, 'Side_Lying')
        out[int(run), int(ep)] = bool(k.is_roll_to_left(cropped if len(cropped) else d))
    return out


def pattern_cell(ax, x, y, left, color, cut=0.2):
    """ A cell with the corner of the rolling side cut into a point, as in Kobayashi's figure. """
    if left:
        xy = [(x + cut, y), (x + 1, y), (x + 1, y + 1), (x + cut, y + 1), (x, y + 0.5)]
    else:
        xy = [(x, y), (x + 1 - cut, y), (x + 1, y + 0.5), (x + 1 - cut, y + 1), (x, y + 1)]
    ax.add_patch(Polygon(xy, closed=True, facecolor=color, edgecolor=LINE, lw=0.6))


def fig_individual(data, age, csv_path, out_dir, width):
    log_path = os.path.join(os.path.dirname(csv_path), 'collect.log')
    if not os.path.exists(log_path):
        print(f"No {log_path}; skipping individual_patterns_age{age}")
        return
    tries = collect_tries(log_path)
    left_of = roll_directions(csv_path)
    by_key = {(e['run'], e['ep']): e for e in data[age]}
    runs = sorted(tries)
    n_try = max(len(v) for v in tries.values())
    row_h = 0.24
    fig = plt.figure(figsize=(width, row_h * (len(runs) + 4.8)))
    ax = fig.add_axes([0.01, 0.0, 0.98, 1.0])
    ax.set_xlim(-1.2, n_try + 0.05)
    ax.set_ylim(len(runs) + 3.9, -0.9)
    ax.axis('off')
    ax.text(n_try / 2, -0.45, 'Episode', ha='center', va='center', fontsize=8.5, color=INK)
    ax.text(-0.6, 0.05, 'Run', ha='center', va='center', fontsize=8.5, color=INK)
    for j in range(n_try):
        ax.text(j + 0.5, 0.5, j + 1, ha='center', va='center', fontsize=8, color=MUTED)
    for i, run in enumerate(runs):
        y = i + 1
        ax.text(-0.6, y + 0.5, run, ha='center', va='center', fontsize=8, color=MUTED)
        ep = 0
        for j in range(n_try):
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor='none', edgecolor=LINE, lw=0.6))
            if j >= len(tries[run]) or not tries[run][j]:
                ax.plot([j, j + 1], [y + 1, y], color=LINE, lw=0.8)
                continue
            ep += 1
            e = by_key.get((run, ep))
            if e is None or e['stats'] is None or e['stats']['R2_Limb_Failed']:
                # Rolled, but too short to analyse (cropped at side lying) or rejected by the analysis.
                pattern_cell(ax, j, y, left_of[run, ep], 'white')
                ax.text(j + 0.5, y + 0.5, DOT, ha='center', va='center', fontsize=11, color=INK)
                continue
            ext = e['stats']['Movement_Pattern_Ext']
            # 30.10.2026 Labelled with the pattern itself: R instead of 'o', and the star of the
            # CL-leading variants instead of an underline. The colour stays per base pattern.
            pattern_cell(ax, j, y, left_of[run, ep], PATTERN_COLORS['o' if ext == 'R' else ext.rstrip('*')])
            ax.text(j + 0.5, y + 0.52, ext, ha='center', va='center', fontsize=8.5, color=INK)
    # Key below the table, in the table's own units so its cells look like the table's.
    y = len(runs) + 1.5
    for x, left, label in ((0, True, 'rolled left'), (3.4, False, 'rolled right')):
        pattern_cell(ax, x, y, left, PATTERN_COLORS['o'])
        ax.text(x + 1.15, y + 0.5, label, va='center', fontsize=7.5, color=MUTED)
    ax.add_patch(Rectangle((6.8, y), 1, 1, facecolor='none', edgecolor=LINE, lw=0.6))
    ax.plot([6.8, 7.8], [y + 1, y], color=LINE, lw=0.8)
    ax.text(7.95, y + 0.5, 'no roll', va='center', fontsize=7.5, color=MUTED)
    y += 1.3
    pattern_cell(ax, 0, y, True, 'white')
    ax.text(0.5, y + 0.5, DOT, ha='center', va='center', fontsize=11, color=INK)
    ax.text(1.15, y + 0.5, 'rolled, not analysable', va='center', fontsize=7.5, color=MUTED)
    if STAR:
        pattern_cell(ax, 3.4, y, True, PATTERN_COLORS['B'])
        ax.text(3.9, y + 0.52, 'B*', ha='center', va='center', fontsize=8.5, color=INK)
        ax.text(4.55, y + 0.5, 'CL leading the trunk (B*, D*, E*, F*)', va='center', fontsize=7.5, color=MUTED)
    save(fig, out_dir, f'individual_patterns_age{age}')


def fig_velocities(data, out_dir, width):
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.4), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.17, wspace=0.08)
    ages = sorted(data)
    rng = np.random.default_rng(0)
    for ax, limb in zip(axes, ('TR', 'CA', 'CL')):
        means = []
        for i, age in enumerate(ages):
            vs = np.array([e['fit'][limb]['V'] for e in data[age] if e['stats'] is not None])
            mu, sd = vs.mean(), vs.std(ddof=1)
            means.append(mu)
            ax.scatter(i - 0.18 + rng.uniform(-0.09, 0.09, len(vs)), np.clip(vs, 0, 10), s=3,
                       color=AGE_COLORS[age], alpha=0.3, lw=0)
            ax.errorbar(i + 0.1, mu, yerr=sd, fmt='o', color=AGE_COLORS[age], ms=5, capsize=0, elinewidth=1.6)
        ax.plot(np.arange(len(ages)) + 0.1, means, color=LINE, lw=1.4, ls=(0, (4, 3)), zorder=0)
        ax.axhline(KOBAYASHI_V[limb], color=KOB, lw=1.2, ls=(0, (5, 3)))
        ax.text(-0.45, KOBAYASHI_V[limb] + 0.15, f'Kobayashi {KOBAYASHI_V[limb]:.2f}', fontsize=7, color=KOB)
        ax.set_title({'TR': 'Torso', 'CA': 'Contra. arm', 'CL': 'Contra. leg'}[limb], color=LIMB_COLORS[limb],
                     fontweight='normal')
        ax.set_xticks(range(len(ages)))
        ax.set_xticklabels(ages)
        ax.set_xlim(-0.55, len(ages) - 0.45)
        ax.set_ylim(0, 10)
        ax.set_xlabel('Age [months]')
    axes[0].set_ylabel('Normalised velocity [1/s]')
    save(fig, out_dir, 'normalized_velocities')


def fig_dt(data, out_dir, width, ages=(6, 9)):
    limbs = ['CL', 'CA', 'IL', 'IA']
    fig, axes = plt.subplots(len(ages), 4, figsize=(width, 1.5 * len(ages) + 0.5), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.14, hspace=0.55, wspace=0.3)
    axes = np.atleast_2d(axes)
    # The x range follows the band, so that +-Th stays inside it.
    th_max = max(e['stats']['Th'] for age in ages for e in data[age] if e['stats'] is not None and not e['stats']['R2_Limb_Failed'])
    lim = max(300.0, 100.0 * np.ceil(2 * th_max / 100.0))
    bins = np.arange(-lim, lim + 1, 20)
    for r, age in enumerate(ages):
        es = [e['stats'] for e in data[age] if e['stats'] is not None]
        for c, limb in enumerate(limbs):
            ax = axes[r, c]
            vs = np.array([s[f'T_{limb}'] - s['T_TR'] for s in es
                           if not (limb in ('IA', 'IL') and s[f'Stationary_{limb}'])])
            th = es[0]['Th']  # 03.11.2026 the synchronous band, not the stationary window
            ax.axvspan(-th, th, color=BAND, lw=0)
            ax.hist(np.clip(vs, -lim + 0.1, lim - 0.1), bins=bins, color=LIMB_COLORS[limb], alpha=0.85, lw=0)
            #if limb == 'CL':
            #    ax.axvline(KOBAYASHI_DT_CL_MS * th / KOBAYASHI_RANGE_MS, color=KOB, lw=1.2, ls=(0, (5, 3)))
            lead, fol = pct((vs < -th).sum(), len(vs)), pct((vs > th).sum(), len(vs))
            ax.set_title(f'{limb}, {age} m.o.', color=LIMB_COLORS[limb], fontweight='normal')
            ax.text(0.98, 0.97, f'n {len(vs)}\nlead {lead:.0f} %\nfol {fol:.0f} %', transform=ax.transAxes,
                    ha='right', va='top', fontsize=6, color=MUTED, linespacing=1.15)
            ax.set_xticks([-lim, 0, lim])
        axes[r, 0].set_ylabel('Rolls')
    fig.supxlabel(r'$\Delta T = T_\mathrm{limb} - T_\mathrm{TR}$ [ms]', fontsize=9, color=MUTED, y=0.0, va='bottom')
    save(fig, out_dir, 'dt_distributions')


def fig_timescale(data, out_dir, width):
    fig, ax = plt.subplots(figsize=(width, 2.2))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.2)
    t = np.linspace(-1.5, 1.5, 400)
    ax.plot(t, 1 / (1 + np.exp(-4 * KOBAYASHI_V['TR'] * t)), color=KOB, lw=1.8, ls=(0, (5, 3)))
    labels = [(f"Infants (Kobayashi): V {KOBAYASHI_V['TR']:.2f}/s, 10–90 % in {1100 / KOBAYASHI_V['TR']:.0f} ms", KOB)]
    for age in sorted(data):
        V = np.mean([e['fit']['TR']['V'] for e in data[age] if e['stats'] is not None])
        ax.plot(t, 1 / (1 + np.exp(-4 * V * t)), color=AGE_COLORS[age], lw=1.8)
        labels.append((f"MIMo {age} m.o.: V {V:.2f}/s, {1100 / V:.0f} ms", AGE_COLORS[age]))
    for i, (s, c) in enumerate(labels):
        ax.text(-1.45, 0.95 - i * 0.13, s, color=c, fontsize=7.5, va='top')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r'Time relative to $T_\mathrm{TR}$ [s]')
    ax.set_ylabel('Torso, normalised')
    save(fig, out_dir, 'timescale')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default=os.path.join(HERE, 'figures'))
    parser.add_argument('--refdata', default=DEFAULT_REFDATA,
                        help="Directory with Kobayashi's and the other studies' pattern .npy files.")
    parser.add_argument('--strip_dir', default=os.path.join(HERE, 'figures'),
                        help="Where kobayashi16_render.py wrote roll_strip.png/.json.")
    parser.add_argument('--example', default='9,16,8', help="age,run,episode of the pipeline example.")
    parser.add_argument('--width', type=float, default=5.6, help="Figure width in inches.")
    # 24.10.2026 Kobayashi's own parameters (100 mm/s, 250 ms) were the default here.
    # 29.10.2026 Back to 300 mm/s and 83 ms (Kobayashi's, scaled to MIMo's 3x faster roll), the
    # defaults of kobayashi16.py and kobayashi16_boundary.py; pass 100/250 for Kobayashi's own.
    # 03.11.2026 Kobayashi's 100 mm/s / 250 ms again, fixed, as in kobayashi16.py; the synchronous
    # band is --th, by default kobayashi16.DEFAULT_TH (10 % of the max dT at 6 and 9 months).
    parser.add_argument('--thresh', type=float, default=100.0, help="Stationary threshold [mm/s].")
    parser.add_argument('--range', type=float, default=250.0,
                        help="T_H, half-width of the stationary window around T_TR [ms].")
    parser.add_argument('--th', type=lambda v: v if v == 'auto' else float(v), default=k.DEFAULT_TH,
                        help="Th, half-width of the synchronous band [ms]; 'auto' = 10 %% of the max |dT| per age.")
    # 29.10.2026 Kobayashi's limb R^2 check, on by default like in kobayashi16.py.
    parser.add_argument('--min_limb_r2', type=lambda v: None if v.lower() == 'none' else float(v),
                        default=k.MIN_LIMB_R2, help="R^2 <= this on a moving limb excludes the episode; 'none' = off.")
    parser.add_argument('--no_star', action='store_true',
                        help="Movement patterns: only Kobayashi's A-F, the CL-leading variants X* count as R.")
    args = parser.parse_args()
    STAR = not args.no_star
    os.makedirs(args.out_dir, exist_ok=True)
    setup_style()

    data = {age: analyse(path, age, args.thresh, args.range, args.min_limb_r2, Th=args.th)
            for age, path in DEFAULT_SOURCES.items()}
    age, run, ep = (int(v) for v in args.example.split(','))
    example = next(e for e in data[age] if e['run'] == run and e['ep'] == ep)

    fig_strip_displacement(example, args.strip_dir, args.out_dir, args.width)
    fig_filter(example, args.out_dir, args.width)
    fig_fits(example, args.out_dir, args.width, with_ols=False)
    fig_fits(example, args.out_dir, args.width, with_ols=True)
    fig_stationary(example, args.out_dir, args.width, args.thresh)
    fig_pipeline(example, args.out_dir, args.width, args.thresh)
    fig_timing(example, args.out_dir, args.width)
    fig_patterns(data, args.refdata, args.out_dir, args.width)
    fig_patterns_by_age(data, args.out_dir, args.width)
    for age, path in DEFAULT_SOURCES.items():
        fig_individual(data, age, path, args.out_dir, args.width)
    fig_velocities(data, args.out_dir, args.width)
    fig_dt(data, args.out_dir, args.width)
    fig_timescale(data, args.out_dir, args.width)
