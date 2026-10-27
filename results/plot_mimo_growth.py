""" MIMo's body length over the first nine months, on a time axis in days, against Lampl's Case 1.

20.10.2026 The thesis figure for the saltatory MGC. Three things on one day axis:

* MIMo's growth curve as 'mimoGrowth' grows him -- measured, not tabulated: one base scene grown to
  each age in memory and measured with :func:`mimoEnv.eval_energy.body_length` (lowest to highest
  point upright at qpos0, exact per geom type). That is crown-heel length with the feet at 90 deg,
  i.e. what a length board measures, which is what Lampl measured.
* An MGC ladder, drawn by the real :func:`make_curriculum_callback` -- by default over Case 1's own
  window (days 90-218, 14 rungs = 13 saltations) -- or the ladder a trained run recorded in its
  'mgc.yml' ('--run_dir'). Training time is mapped linearly onto that window, the convention of
  'results/mgc_growth_curve.ipynb'.
* Lampl (1993), Fig. 1, "Daily Length, Case 1", digitised in :mod:`results.lampl`.

Both plateau series are drawn as Lampl draws them: horizontal bars, nothing joining them.

Dense minor ticks and a grid on both axes, so a value can be read off the printed page. The page is
saved at exactly '--width' x '--height' (not cropped), so '\\includegraphics' needs no scale.

    python results/plot_mimo_growth.py
    python results/plot_mimo_growth.py --interval_cv=0.55 --jump_cv=0.32 --seed=3
    python results/plot_mimo_growth.py --run_dir=models/roll_over/<date>/supine/<run>
"""

import argparse
import pathlib
import sys
import types

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Importing icdlplot applies the thesis/ICDL rcParams as a side effect.
from results.icdlplot import COLORS
from results.lampl import (CASE1_PLATEAUS, CASE1_FIRST_DAY, CASE1_LAST_DAY, case1_statistics,
                           statistics, print_statistics)
from mimoEnv.envs.morphological_curriculum import DAYS_PER_MONTH, make_curriculum_callback

SCENE = ROOT / "mimoEnv/assets/roll_over/prone/scene_act_9_body_9.xml"
COL_MIMO, COL_LADDER, COL_LAMPL = COLORS[1], COLORS[9], "black"


def mimo_length_cm(ages, scene=SCENE):
    """ MIMo's crown-heel length in cm at each age (months), grown in memory and measured exactly.

    ~10 ms per age with the textures stripped, which changes no geometry.
    """
    import mujoco
    from mimoGrowth.spec import apply_growth, strip_textures
    from mimoEnv.eval_energy import body_length

    spec = mujoco.MjSpec.from_file(str(scene))
    strip_textures(spec)
    out = []
    for age in np.atleast_1d(ages):
        apply_growth(spec, float(age), path_scene=str(scene))
        out.append(100.0 * body_length(spec.compile()))
    return np.asarray(out)


def day_axis(ax, major=30, minor=5, months=True, month_major=1, month_minor=0.25):
    """ Days of age on x, every '--minor' days ticked, and a grid fine enough to read values off.

    With ``months`` a second axis on top labels the same ticks in months (30 days each).
    """
    ax.xaxis.set_major_locator(MultipleLocator(major))
    ax.xaxis.set_minor_locator(MultipleLocator(minor))
    ax.grid(which="major", color="0.75", lw=0.6)
    ax.grid(which="minor", color="0.9", lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(which="minor", length=2)
    if months:
        top = ax.secondary_xaxis("top", functions=(lambda d: d / DAYS_PER_MONTH,
                                                   lambda m: m * DAYS_PER_MONTH))
        top.xaxis.set_major_locator(MultipleLocator(month_major))
        top.xaxis.set_minor_locator(MultipleLocator(month_minor))
        top.tick_params(which="minor", length=2)
        top.set_xlabel("age (months)")
    return ax


def length_axis(ax, major=2, minor=0.5):
    ax.yaxis.set_major_locator(MultipleLocator(major))
    ax.yaxis.set_minor_locator(MultipleLocator(minor))
    ax.tick_params(which="minor", length=2)
    return ax


def ladder_from_flags(stages, start_day, end_day, interval_cv=0.0, jump_cv=0.0, seed=0,
                      train_for=1_000_000):
    """ The ladder '--mgc=growth' would draw with these flags, as (start day, end day, age) rows.

    Built by the real callback, so the plot cannot drift from what training does.
    """
    args = types.SimpleNamespace(mgc="growth", mgc_stages=stages, train_for=train_for,
                                 mgc_stochastic_interval=20_000, mgc_interval_cv=interval_cv,
                                 mgc_jump_cv=jump_cv, mgc_seed=seed, mgc_start_day=start_day,
                                 mgc_end_day=end_day)
    cb = make_curriculum_callback(args)
    return rungs_to_days(cb.rung_starts, cb.sequence, cb.phase_steps * len(cb.ages))


def ladder_from_run(run_dir):
    """ The ladder a trained run planned, from its 'mgc.yml'. """
    import yaml
    run_dir = pathlib.Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    record_path = run_dir / "mgc.yml"
    if not record_path.is_file():
        raise FileNotFoundError(f"{record_path} does not exist -- only runs from 11.09.2026 on "
                                f"keep one, and only with --mgc=growth|inverse.")
    with open(record_path) as f:
        record = yaml.safe_load(f)
    if not record.get("planned"):
        raise ValueError(f"{record_path} has no planned ladder (--mgc={record['mgc']}).")
    planned = record["planned"]
    return rungs_to_days([r["step"] for r in planned], [r["age"] for r in planned],
                         record["phase_steps"] * len(planned))


def rungs_to_days(starts, ages, total_steps):
    """ Map training steps linearly onto days of age, from the youngest to the oldest rung. """
    ages = np.asarray(ages, dtype=float)
    first, last = DAYS_PER_MONTH * ages.min(), DAYS_PER_MONTH * ages.max()
    start_days = first + (last - first) * np.asarray(starts, dtype=float) / total_steps
    end_days = np.r_[start_days[1:], last]
    return np.column_stack([start_days, end_days, ages])


def ladder_statistics(ladder):
    """ The same two quantities Lampl reports, for a ladder, in cm and days of age. """
    lengths = mimo_length_cm(ladder[:, 2])
    return statistics(np.diff(lengths), np.diff(ladder[:, 0])[1:])


def plot(ladder=None, width=5.9, height=3.6, xmax=270, ladder_label=None):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")

    days = np.linspace(0, xmax, 2 * xmax + 1)
    ax.plot(days, mimo_length_cm(days / DAYS_PER_MONTH), color=COL_MIMO, lw=1.5, zorder=2,
            label="MIMo (mimoGrowth)")
    if ladder is not None:
        ax.hlines(mimo_length_cm(ladder[:, 2]), ladder[:, 0], ladder[:, 1], colors=COL_LADDER,
                  lw=2.0, zorder=3, label=ladder_label or f"MIMo, MGC ({len(ladder)} rungs)")
    ax.hlines(CASE1_PLATEAUS[:, 2], CASE1_PLATEAUS[:, 0], CASE1_PLATEAUS[:, 1], colors=COL_LAMPL,
              lw=2.0, zorder=4, label="Lampl (1993), Case 1")

    day_axis(ax)
    length_axis(ax)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("age (days)")
    ax.set_ylabel("length (cm)")
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, edgecolor="none")
    return fig, ax


def save_uncropped(fig, path):
    """ Save at exactly the figure size, so '\\includegraphics' needs no scale factor.

    'bbox_inches=None' would not do it: it means "use the rcParam", and icdlplot sets
    'savefig.bbox' to 'tight' (which turned a 5.9 in request into 6.02 in).
    """
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stages", type=int, default=14,
                        help="Rungs of the drawn ladder. Default 14, i.e. Case 1's 13 saltations.")
    parser.add_argument("--start_day", type=float, default=CASE1_FIRST_DAY,
                        help="First rung, days of age. Default: Case 1's first day (90).")
    parser.add_argument("--end_day", type=float, default=CASE1_LAST_DAY,
                        help="Last rung, days of age. Default: Case 1's last day (218).")
    parser.add_argument("--interval_cv", type=float, default=0.0, help="As --mgc_interval_cv.")
    parser.add_argument("--jump_cv", type=float, default=0.0, help="As --mgc_jump_cv.")
    parser.add_argument("--seed", type=int, default=0, help="As --mgc_seed.")
    parser.add_argument("--run_dir", default=None,
                        help="Draw this run's recorded ladder ('mgc.yml') instead of the flags.")
    parser.add_argument("--no_ladder", action="store_true", help="Only MIMo's curve and Case 1.")
    parser.add_argument("--xmax", type=float, default=270, help="Last day on the axis (9 months).")
    parser.add_argument("--width", type=float, default=5.9,
                        help="Inches. 5.9 is the text width of A4 with 3 cm margins.")
    parser.add_argument("--height", type=float, default=3.6, help="Inches.")
    parser.add_argument("--out", default=str(ROOT / "results/pdf/mimo_growth_lampl_case1.pdf"))
    args = parser.parse_args()

    ladder, label = None, None
    if args.run_dir:
        ladder = ladder_from_run(args.run_dir)
        label = f"MIMo, MGC ({pathlib.Path(args.run_dir).name})"
    elif not args.no_ladder:
        ladder = ladder_from_flags(args.stages, args.start_day, args.end_day, args.interval_cv,
                                   args.jump_cv, args.seed)

    print("MIMo length:", "  ".join(f"{d:g} d {l:.2f} cm" for d, l in
                                    zip((0, 30, 90, 218, 270),
                                        mimo_length_cm(np.array([0, 30, 90, 218, 270]) / 30))))
    print_statistics(case1_statistics(), "Lampl (1993), Case 1 (digitised)")
    if ladder is not None:
        print_statistics(ladder_statistics(ladder),
                         f"MIMo MGC ladder, day {ladder[0, 0]:g}-{ladder[-1, 1]:g}")

    fig, _ = plot(ladder, args.width, args.height, args.xmax, label)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_uncropped(fig, out)
    print("written:", out)


if __name__ == "__main__":
    main()
