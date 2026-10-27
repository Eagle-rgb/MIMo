"""Server-side chart rendering.

Charts are PNGs from matplotlib rather than a JS charting library: the same code that draws a
curve here is the code in results/, so a curve in the app and a curve in the thesis cannot drift.

Colour follows the dataviz reference palette, in fixed slot order, never cycled. These are line
charts, so the adjacent pairlist applies and all eight slots are usable; the three light-mode
slots that sit below 3:1 on the surface are covered by the relief rule -- every series is direct-
labelled and a legend is always present, so identity is never carried by colour alone.
"""

import contextlib
import contextvars
import importlib.util
import io
import json
import math
import re
from pathlib import Path

from cycler import Cycler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from . import db
from .config import SETTINGS

# 22.10.2026 The app's own two palettes -- eight categorical slots per theme plus a sequential
# blue for the age grid -- are gone, with the screen style they belonged to. Every figure is drawn
# in results/icdlplot.py's inks now (thesis_colors(), age_colors(), ink()), so the app cannot show
# one palette and the exported PDF another. The 'theme' arguments below are kept and ignored: a
# figure is a figure on paper, and the app's dark theme stops at its edge.

HEADLINE_TAG = "rollout/ep_rho_max_mean"

# Axis names for a document, where 'ep_rho_max_mean' means nothing to the reader.
PRETTY_Y = {
    "rollout/success_rate": "Mean Success Rate",
    "rollout/ep_rho_max_mean": "Mean Rotation $\\rho_{max}$",
    "rollout/side_lying_success_rate": "Side-Lying Rate",
    "rollout/ep_rew_mean": "Mean Episode Reward",
    "rollout/ep_len_mean": "Mean Episode Length",
    "eval/roll_rate": "Roll Rate",
}


def _series_key(key):
    """The identity of one aggregated series: date|posture|model_name."""
    return "|".join("" if part is None else str(part) for part in key)

# Paper style for exported figures. The base is read from results/icdlplot.py itself rather than
# restated here, so a change there (lines.linewidth 3 -> 2, say) reaches the app without an edit:
# the module is executed inside an rc_context and the rcParams it touched are the diff. Executing
# it plainly would apply serif type and 300 dpi to the on-screen charts too, because rcParams are
# process-global.
#
# On top of that sits paper_rc.yml, the overrides the Settings dialog writes -- a file under
# .mimolab/, not a row in the index, because the index is a cache that can be deleted at any time
# and a style is not something to lose that way.
ICDL_PATH = Path(__file__).resolve().parent.parent / "results" / "icdlplot.py"

# fonttype 42 embeds TrueType rather than matplotlib's default Type 3, which several thesis and
# journal templates reject outright. Not negotiable from either source, so it is applied last.
# savefig.bbox is pinned to None rather than merely refused: 'savefig(bbox_inches=None)' means
# "use the rcParam", not "no cropping", so leaving it unset would let icdlplot.py's own
# savefig.bbox='tight' crop an exported figure away from the width it was asked for.
RC_ENFORCED = {"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None}

# Dropped from both sources. savefig.bbox="tight" is set in icdlplot.py and would trim the page
# down to whatever the content happens to need, so a figure asked for at 2.8 in comes out at some
# other width and \includegraphics needs a scale factor again -- the thing the column setting
# exists to avoid. _emit also passes bbox_inches=None, so this is belt and braces. 'backend' would
# swap the renderer out from under a running server.
RC_BLOCKED = {"savefig.bbox", "savefig.pad_inches", "backend", "interactive"}

_ICDL_CACHE = {}


def _icdl():
    """What results/icdlplot.py defines: (rcParams diff, palette), cached on the file's mtime.

    22.10.2026 The palette is read from the module's own names (CYCLE, COLORS) rather than from
    the rcParams, because the age ramp is not an rcParam at all -- and for the same reason the
    style is read from the file: a figure drawn here has to use the inks a results/ script uses,
    not a copy of them that drifts on the next edit there.
    """
    try:
        mtime = ICDL_PATH.stat().st_mtime
    except OSError:
        return {}, {}
    if _ICDL_CACHE.get("mtime") == mtime:
        return dict(_ICDL_CACHE["rc"]), dict(_ICDL_CACHE["palette"])

    rc, palette = {}, {}
    try:
        with matplotlib.rc_context():
            before = dict(matplotlib.rcParams)
            spec = importlib.util.spec_from_file_location("mimolab_icdlplot", ICDL_PATH)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            rc = {k: v for k, v in matplotlib.rcParams.items()
                  if before.get(k) != v and k not in RC_BLOCKED}
            palette = {
                "cycle": [matplotlib.colors.to_hex(c) for c in getattr(module, "CYCLE", [])],
                "ages": {int(age): matplotlib.colors.to_hex(c)
                         for age, c in getattr(module, "COLORS", {}).items()},
                # The named chrome inks, for the few marks that are neither a series nor an
                # rcParam: a reference line, a shaded span, the "+n more" entry in a legend.
                "inks": {name: matplotlib.colors.to_hex(getattr(module, name))
                         for name in ("INK", "MUTED", "SLATE", "PALE", "LINE", "SUNK")
                         if isinstance(getattr(module, name, None), str)},
            }
    except Exception:
        # A syntax error in the analysis script must not take the app's charts down with it.
        rc, palette = {}, {}
    _ICDL_CACHE.update(mtime=mtime, rc=rc, palette=palette)
    return dict(rc), dict(palette)


def icdl_rc():
    """The rcParams results/icdlplot.py sets, read live from the file (cached on its mtime)."""
    return _icdl()[0]


def validate_rc(mapping):
    """Split a mapping into rcParams matplotlib accepts and human-readable complaints."""
    clean, errors = {}, []
    for key, value in (mapping or {}).items():
        key = str(key).strip()
        if key in RC_BLOCKED:
            errors.append(f"{key}: not settable here -- it would change the page size or backend")
            continue
        if key not in matplotlib.rcParams:
            errors.append(f"{key}: not an rcParam")
            continue
        try:
            matplotlib.rcParams.validate[key](value)
        except Exception as exc:                      # matplotlib raises ValueError or KeyError
            errors.append(f"{key}: {exc}")
            continue
        clean[key] = value
    return clean, errors


def rc_overrides_text():
    """The raw text of paper_rc.yml, as typed. Empty when nothing was ever saved."""
    try:
        return SETTINGS.rc_path.read_text()
    except OSError:
        return ""


def rc_overrides():
    """The saved overrides, parsed and validated. Invalid entries are dropped, never raised."""
    text = rc_overrides_text().strip()
    if not text:
        return {}
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    clean, _errors = validate_rc(parsed)
    return clean


def save_rc_overrides(text):
    """Persist the Settings dialog's text. Returns the complaints; nothing is written if any."""
    text = text or ""
    try:
        parsed = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError as exc:
        return [f"could not parse: {exc}"]
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        return ["expected 'key: value' lines (YAML or JSON), not a list or a bare value"]
    _clean, errors = validate_rc(parsed)
    if errors:
        return errors
    SETTINGS.ensure_dirs()
    SETTINGS.rc_path.write_text(text)
    return []


def paper_rc():
    """The effective paper style: icdlplot.py, then the saved overrides, then what is enforced."""
    rc = icdl_rc()
    rc.update(rc_overrides())
    rc.update(RC_ENFORCED)
    return rc


def rc_json(rc=None):
    """The paper style as a JSON object, for handing to a results/ script on its command line.

    22.10.2026 Not every rcParam is a JSON value, and one of them took the whole DCEE export
    down: icdlplot.py sets 'axes.prop_cycle', and json.dumps answers a Cycler with "Object of
    type Cycler is not JSON serializable", so the figure never got drawn. A cycler travels as the
    string matplotlib's own matplotlibrc syntax uses, which rcParams.update() parses back into
    one; a tuple (grid.linestyle) arrives as a list, which matplotlib accepts. Anything else that
    will not serialise is dropped rather than guessed at -- the receiving script imports
    icdlplot.py itself, so a dropped key falls back to the house style, not to the default style.
    """
    out = {}
    for key, value in (paper_rc() if rc is None else rc).items():
        if isinstance(value, Cycler):
            value = " + ".join(f"cycler({name!r}, {list(values)!r})"
                               for name, values in value.by_key().items())
        try:
            json.dumps(value)
        except TypeError:
            continue
        out[key] = value
    return json.dumps(out)


# The thesis text block is 5.6 in wide, so "2 columns" is the full text width and "1 column" is
# half of it. results/training_plot_no_sig.py draws a 5.6 x 3 in figure; the reference figure
# (results/proprio_ablations/26-08-12_proprio_ablations.pdf) is that shape. A figure is rendered
# at its final size so \includegraphics needs no scaling -- scaling is what makes the type in one
# figure disagree with the type in the next, and it is why the preview is drawn at this size too
# rather than as a larger drawing of the same data. (A second, wider set of sizes for the screen
# style lived beside this one until 22.10.2026.)
THESIS_SIZES = {"single": (2.8, 2.6), "double": (5.6, 2.9)}

# A figure that has to match a neighbour on the page, or a wide one for a landscape plate, is not
# covered by two presets -- so an explicit size wins over the column. Clamped: below ~1.5 in the
# 10 pt type and the tick labels do not fit, and above 20 in a PDF page stops being a figure.
SIZE_LIMITS = (1.5, 20.0)

# A preview is the page rasterised, so it is the page size at a screen-readable resolution rather
# than a bigger drawing: at 110 dpi a 5.6 in figure is 616 px and the browser upscales it.
PREVIEW_DPI = 200


def clamp_size(width, height):
    """An explicit figure size in inches, or None if neither dimension was given."""
    if width is None and height is None:
        return None
    lo, hi = SIZE_LIMITS
    width = float(width) if width else float(height) * 1.4
    height = float(height) if height else width / 1.4
    return (min(max(width, lo), hi), min(max(height, lo), hi))

# 22.10.2026 The thesis palette is results/icdlplot.py's CYCLE, read from the file the way the
# rcParams are. It was matplotlib's tab cycle reordered to orange / grey / green / blue, after the
# old reference figure (example_plot.png) -- which is why the learning curves came out of here in
# a different palette than the DCEE grid and the success bars they sit beside in the document.
# The tail is the rest of the tab cycle, for a selection wider than the house cycle.
TAB_TAIL = ["#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf"]

# What a paper figure falls back to when icdlplot.py cannot be read at all -- a syntax error while
# it is being edited must not leave a chart with no colours. The old reference figure's four.
FALLBACK_COLORS = ["#ff7f0e", "#7f7f7f", "#2ca02c", "#1f77b4"] + TAB_TAIL


def thesis_colors():
    """Series colours for a paper figure, in the order colour follows position in."""
    cycle = _icdl()[1].get("cycle") or []
    if not cycle:
        return list(FALLBACK_COLORS)
    return cycle + [c for c in TAB_TAIL if c not in cycle]


def age_colors():
    """icdlplot.py's age ramp as {1: hex, 3: hex, 6: hex, 9: hex} -- the ink the age figures use."""
    return _icdl()[1].get("ages") or {}


# What a mark falls back to when icdlplot.py cannot be read; the house values as of 22.10.2026.
FALLBACK_INKS = {"INK": "#18202b", "MUTED": "#5a6574", "SLATE": "#6d7686",
                 "PALE": "#bcc4cf", "LINE": "#d5dbe2", "SUNK": "#e9edf1"}
SLATE_FALLBACK = FALLBACK_INKS["SLATE"]


def ink(name):
    """One of icdlplot.py's named chrome inks: INK, MUTED, SLATE, PALE, LINE, SUNK."""
    return (_icdl()[1].get("inks") or {}).get(name) or FALLBACK_INKS[name]


def picker_colors():
    """What the per-series colour picker offers: the thesis palette, then the age ramp.

    A series colour normally follows its position in the legend; an explicit pick overrides that,
    and is validated against this list rather than trusted, so a hand-edited URL cannot push an
    arbitrary string into matplotlib. An age whose ink is already in the palette (age 1 is
    icdlplot's SLATE) is not repeated -- two entries would mean two swatches for one ink.
    """
    colors = thesis_colors()
    return colors + [c for c in age_colors().values() if c not in colors]


def valid_color(value):
    """A colour from the picker, or None. Case-insensitive; unknown values are dropped."""
    if not value:
        return None
    value = value.strip().lower()
    return value if value in picker_colors() else None

# Render options for the request being served. A ContextVar rather than module state because
# matplotlib's rcParams are global and FastAPI serves sync handlers on a threadpool: two
# concurrent exports would otherwise fight over the style.
_OPTS = contextvars.ContextVar("mimolab_render_opts", default=None)


def _opts():
    return _OPTS.get() or {"fmt": "png", "size": None, "exact": False}


@contextlib.contextmanager
def render_as(fmt="png", column=None, size=None):
    """Render everything inside this block as 'fmt', at the thesis size for 'column'.

    22.10.2026 There is one style and it is results/icdlplot.py's. The app used to draw its charts
    in a screen style -- sans type, the data-viz palette, a framed axes, its own grid -- and only
    switch to the paper style for an export or when the Analysis page was set to "thesis". So the
    figure on the page was never the figure that came out of the export, which is the one thing a
    preview has to be. Every chart is now rendered inside the paper rcParams, so what the browser
    shows is the PDF, rasterised.

    An explicit 'size' (a (width, height) pair in inches) overrides the column preset; without
    either, the figure keeps _figure's default proportions.
    """
    exact = bool(size)
    size = size or (THESIS_SIZES.get(column) if column else None)
    token = _OPTS.set({"fmt": fmt, "size": size, "exact": exact})
    try:
        with plt.rc_context(paper_rc()):
            yield
    finally:
        _OPTS.reset(token)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", (text or "chart").lower()).strip("_")


# Model names in this fork run long ("sac_her_sparse_goal_lohi_curriculum_nodone_entropy92_
# lrlinearsched"). Untruncated they drag the figure to three times its width, because
# bbox_inches="tight" expands to fit the direct labels.
LABEL_MAX = 26


def shorten(name, limit=LABEL_MAX):
    if name is None:
        return "?"
    if len(name) <= limit:
        return name
    return name[:limit - 1] + "\u2026"


def elide_middle(name, limit=LABEL_MAX):
    """Shorten from the middle, keeping both ends.

    Names here differ at the tail as often as at the head ('..._curriculum' vs
    '..._curriculum_nodone' vs '..._nodone_entropy92_lrlinearsched'), so left-anchored truncation
    collapses distinct experiments to the same label.
    """
    if name is None:
        return "?"
    if len(name) <= limit:
        return name
    head = max(4, (limit - 1) * 4 // 10)
    tail = limit - 1 - head
    return name[:head] + "\u2026" + name[-tail:]


def distinguish(names):
    """Label runs by what differs between them, not by what they share.

    Model names in this fork are built by accretion, so a selection often shares a long prefix
    ('sac_her_sparse_goal_lohi_curriculum...'). Truncating those from the left yields three
    identical labels. Strip the common leading and trailing underscore-tokens instead, and label
    with the part that actually distinguishes the experiments.
    """
    names = list(names)
    if len(names) < 2:
        return {n: shorten(n) for n in names}

    split = [(n or "").split("_") for n in names]
    head = 0
    while all(len(t) > head + 1 for t in split) and len({t[head] for t in split}) == 1:
        head += 1
    tail = 0
    while (all(len(t) > head + tail + 1 for t in split)
           and len({t[len(t) - 1 - tail] for t in split}) == 1):
        tail += 1

    out = {}
    for name, tokens in zip(names, split):
        core = "_".join(tokens[head:len(tokens) - tail]) or name
        out[name] = elide_middle(core)
    return out

# Tags whose meaning is easy to misread. Surfaced as a caption on the chart itself, because the
# mistake this prevents (reading success_rate as a roll rate) already happened.
TAG_NOTES = {
    "rollout/success_rate":
        "scored against the SAMPLED goal, which can be as low as 0.25 -- not a roll rate",
    "rollout/ep_rho_max_mean":
        "episode maximum rotation; the quantity comparable to eval_rollover.py",
    "rollout/goal_high_effective":
        "goal curriculum, removed 25.08.2026 -- only runs trained before then have this curve",
    "rollout/side_lying_success_rate":
        "final step of the episode, not the maximum",
}


def _figure(theme=None, width=9.0, height=4.6):
    """A figure in the house style. 'theme' is accepted and ignored -- see the note above."""
    size = _opts()["size"]
    if size:
        # A figure is placed at its final size, so both dimensions are prescribed.
        width, height = size
    # Laid out constrained so everything fits *inside* the requested size. With bbox_inches="tight"
    # the page grows to whatever the legend and labels need, and a figure asked for at 3.5 in comes
    # out at 7.65 in -- useless for a column.
    fig, ax = plt.subplots(figsize=(width, height), dpi=PREVIEW_DPI, layout="constrained")
    # 22.10.2026 The chrome is results/icdlplot.py's and nothing else: top and right spines
    # dropped, the rest and the x ticks in its pale grey, no y tick marks, and a dashed horizontal
    # grid the values are read off. All of that is in the rcParams this runs under, so following
    # the house style means touching none of it. The app used to frame the axes on all four sides
    # in ink and draw its own grid on both of them, after example_plot.png -- which is what made a
    # learning curve look like a different figure family than the DCEE grid and the success bars
    # beside it on the page.
    return fig, ax


def _emit(fig):
    opts = _opts()
    buf = io.BytesIO()
    if opts["fmt"] == "pdf":
        # Opaque white, not transparent: a transparent PDF dropped into a document picks up
        # whatever is behind it, and the axis labels are near-black.
        fig.savefig(buf, format="pdf", dpi=300, facecolor="white", edgecolor="none",
                    bbox_inches=None)
    else:
        # 22.10.2026 The PNG is the same page, rasterised: white like the PDF (a transparent
        # figure in the app's dark theme showed grey-on-dark type that is not what the document
        # gets), uncropped (a tight box moves the margins, so the preview would be a different
        # layout than the export), at PREVIEW_DPI so a 5.6 in page is still sharp in the browser.
        fig.savefig(buf, format="png", dpi=PREVIEW_DPI, facecolor="white", edgecolor="none",
                    bbox_inches=None)
    plt.close(fig)
    return buf.getvalue()


def _placeholder(theme, message):
    fig, ax = _figure(theme, height=2.2)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", color=ink("MUTED"), fontsize=10)
    return _emit(fig)


def _smooth(values, window):
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def _common_grid(series, points=200):
    """Resample runs onto one step grid so seeds with different logging cadence can be averaged."""
    lo = max(s[0][0] for s in series)
    hi = min(s[0][-1] for s in series)
    if hi <= lo:
        return None, None
    grid = np.linspace(lo, hi, points)
    stacked = np.vstack([np.interp(grid, np.asarray(steps), np.asarray(vals))
                         for steps, vals in series])
    return grid, stacked


def _order_index(order):
    """Rank a series key by its position in an explicit order; unlisted keys keep the tail."""
    ranks = {key: i for i, key in enumerate(order or [])}
    return lambda key: ranks.get(key, len(ranks) + 1)


def curve(run_ids, tag, theme="light", aggregate=False, smooth=1, title=None,
          label_overrides=None, band="minmax", xlabel=None, ylabel=None, ylim=None,
          legend_title=None, legend_loc=None, order=None, color_overrides=None):
    """Training curves for a set of runs.

    aggregate=False draws one line per run; aggregate=True collapses each experiment group
    (same date/posture/model name) to a mean with a min-max band across its seeds.

    'order' is a list of series keys ('date|posture|model_name'). It fixes the order of the
    legend -- and with it the colour each series gets, because colour follows position. Sorting
    is stable, so anything not named keeps its place behind the named ones.

    'color_overrides' maps a series key to an explicit colour, for the series where position is
    the wrong answer -- an age ramp, or a baseline that has to stay grey across every figure.
    """
    series = []
    for run_id in run_ids:
        steps, vals = db.series(run_id, tag)
        if steps:
            series.append((run_id, steps, vals))

    if not series:
        return _placeholder(theme, f"no '{tag}' logged for this selection")

    label_overrides = label_overrides or {}
    fig, ax = _figure(theme)
    # results/icdlplot.py's palette, here as in the thesis. The band is the line's own colour at
    # low alpha -- these are line inks already and need no separate pale variant.
    colors = thesis_colors()
    color_overrides = color_overrides or {}

    def series_ink(index, key):
        """The colour of series 'index': its picked colour, else its position in the palette."""
        return color_overrides.get(key) or colors[index % len(colors)]

    if aggregate:
        groups = {}
        for run_id, steps, vals in series:
            row = db.one("SELECT date, posture, model_name FROM runs WHERE run_id=?", (run_id,))
            key = (row["date"], row["posture"], row["model_name"]) if row else (None, None, run_id)
            groups.setdefault(key, []).append((steps, vals))
        items = list(groups.items())
        if order:
            rank = _order_index(order)
            items.sort(key=lambda kv: rank(_series_key(kv[0])))
            groups = dict(items)
        names = distinguish([k[2] for k in groups])
        # A model_name can repeat across dates ('ep100' on 26-08-21 and 26-08-22) and across
        # postures ('ep100_18' prone and supine on the same day). Labelling on the name alone
        # paints two different experiments identically, which is worse than a long label -- so
        # append whichever key components actually vary inside each colliding set, and nothing
        # more. A group key is (date, posture, model_name).
        seen = {}
        for key in groups:
            seen.setdefault(names.get(key[2], key[2]), []).append(key)
        labels = {}
        for base, keys in seen.items():
            if len(keys) == 1:
                labels[keys[0]] = base
                continue
            vary_posture = len({k[1] for k in keys}) > 1
            vary_date = len({k[0] for k in keys}) > 1
            for key in keys:
                extra = []
                if vary_posture:
                    extra.append(key[1])
                if vary_date:
                    extra.append(key[0] or "?")
                labels[key] = " ".join([base] + extra) if extra else base
        # A 9th series is never a generated hue: fold the tail rather than cycling the palette.
        folded = items[len(colors):]
        items = items[:len(colors)]
        for i, (key, members) in enumerate(items):
            grid, stacked = _common_grid(members)
            if grid is None:
                continue
            mean = _smooth(stacked.mean(axis=0), smooth)
            if band == "std":
                # results/training_plot_no_sig.py draws mean +- std, clipped: a rate cannot leave
                # [0, 1], and an unclipped band implies runs that were never possible.
                spread = stacked.std(axis=0)
                lower, upper = np.clip(mean - spread, 0.0, 1.0), np.clip(mean + spread, 0.0, 1.0)
            else:
                lower, upper = stacked.min(axis=0), stacked.max(axis=0)
            # 'ep100_18 prone' already says prone; only add the posture when it is not there.
            # An explicit label wins outright: for a thesis legend the reader wants
            # 'qpos+torque', not the run directory's name and seed count.
            override = label_overrides.get(_series_key(key))
            if override:
                label = override
            else:
                base_label = labels[key]
                detail = (f"n={len(members)}" if key[1] in base_label
                          else f"{key[1]}, n={len(members)}")
                label = f"{base_label} ({detail})"
            shade = series_ink(i, _series_key(key))
            ax.fill_between(grid, lower, upper, color=shade, alpha=0.30, linewidth=0)
            # linewidth=None takes rcParams['lines.linewidth'], i.e. icdlplot's.
            ax.plot(grid, mean, color=shade, label=label, solid_capstyle="round")
        if folded:
            n = sum(len(m) for _, m in folded)
            ax.plot([], [], color=ink("PALE"),
                    label=f"+{len(folded)} more groups ({n} runs) not shown")
    else:
        keys = {}
        for run_id, _, _ in series:
            row = db.one("SELECT date, posture, model_name FROM runs WHERE run_id=?", (run_id,))
            keys[run_id] = _series_key(
                (row["date"], row["posture"], row["model_name"]) if row else (None, None, run_id))
        if order:
            rank = _order_index(order)
            series.sort(key=lambda item: rank(keys[item[0]]))
        shown = series[:len(colors)]
        meta = {run_id: db.one(
            "SELECT model_name, seed_idx, posture FROM runs WHERE run_id=?", (run_id,))
            for run_id, _, _ in shown}
        names = distinguish([(meta[r]["model_name"] if meta[r] else r) for r, _, _ in shown])
        for i, (run_id, steps, vals) in enumerate(shown):
            row = meta[run_id]
            label = run_id
            if row:
                seed = "" if row["seed_idx"] is None else f" #{row['seed_idx']}"
                label = (label_overrides.get(run_id)
                         or f"{names.get(row['model_name'], shorten(row['model_name']))}{seed}")
            ax.plot(np.asarray(steps), _smooth(np.asarray(vals), smooth),
                    color=series_ink(i, keys.get(run_id, "")),
                    label=label, solid_capstyle="round")
        if len(series) > len(shown):
            ax.plot([], [], color=ink("PALE"),
                    label=f"+{len(series) - len(shown)} more runs not shown")

    # 22.10.2026 The axis labels, the title and the grid are icdlplot's rcParams -- its muted grey
    # for the labels, its ink for the title. Passing a colour, a size or a grid style here is
    # exactly how this chart used to override the house style, so it passes none of them. The tag
    # name as a bold sans title and the italic caption under it went the same way: they were
    # screen furniture, and the page they are previewing has neither.
    ax.set_xlabel(xlabel or "Steps")
    ax.set_ylabel(ylabel or PRETTY_Y.get(tag, tag.split("/")[-1]))
    if ylim:
        ax.set_ylim(*ylim)
    ax.margins(x=0.02)
    # No title unless one is asked for: the figure gets its caption from the document, and a
    # title inside the graphic duplicates it on the page.
    if title:
        ax.set_title(title, loc="center")

    # Legend below the axes by default, never over the data -- but an explicit placement wins in
    # every style. legend_loc used to be read on the thesis path alone, so choosing "upper left"
    # for a screen chart or a plain PDF export silently kept the legend under the axes and the
    # control looked broken. Same for the legend title, which now applies wherever the legend goes.
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        # Inside the axes: at 2.8 in a legend below them eats a third of the height. Frameless,
        # which is icdlplot's legend.frameon=False -- the placement is the user's choice, so it
        # goes where the data is not, and "best" is matplotlib finding that spot itself.
        legend = ax.legend(handles, legend_labels, loc=legend_loc or "best",
                           title=legend_title, borderpad=0.4, labelspacing=0.3,
                           handlelength=1.6)
        # Constrained layout counts an in-axes legend as content and shrinks the axes to fit it,
        # so a long legend at single-column width squeezes the plot into a third of the page. The
        # legend sits *over* the axes and the data area stays full width -- which is the whole
        # point of placing it inside. Its colours are the rcParams' (icdlplot sets
        # legend.labelcolor), like every other piece of chrome.
        legend.set_in_layout(False)
    return _emit(fig)


def goal_response(rows, theme="light", title=None):
    """Policy response to a lied-to desired_goal -- the output of --policy_goal_sweep.

    'rows' is [(fed_goal, rolled, side, rho_mean), ...].
    """
    if not rows:
        return _placeholder(theme, "no sweep results yet")

    rows = sorted(rows)
    x = np.array([r[0] for r in rows])
    fig, ax = _figure(theme, height=4.2)
    colors = thesis_colors()

    ax.plot(x, [r[3] for r in rows], color=colors[0], marker="o",
            markersize=5, label="rho_max (mean)", solid_capstyle="round")
    ax.plot(x, [r[1] for r in rows], color=colors[1], marker="s",
            markersize=4.5, label="roll rate", solid_capstyle="round")
    ax.plot(x, [r[2] for r in rows], color=colors[2], marker="^",
            markersize=4.5, label="side-lying rate", solid_capstyle="round")

    ax.axvline(0.95, color=ink("PALE"), linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(0.95, 1.005, " real goal", transform=ax.get_xaxis_transform(), va="bottom")

    ax.set_xlabel("desired_goal fed to the policy")
    ax.set_ylabel("score")
    ax.set_title(title or "Goal response", loc="center")
    ax.legend(loc="best").set_in_layout(False)
    return _emit(fig)


def age_grid(grid, theme="light", ages=(1, 3, 6, 9), title=None):
    """morph x physio as a heatmap. Sequential single hue: this is magnitude, not identity."""
    from matplotlib.colors import LinearSegmentedColormap

    ages = list(ages)
    matrix = np.full((len(ages), len(ages)), np.nan)
    counts = np.zeros((len(ages), len(ages)), dtype=int)
    for i, morph in enumerate(ages):
        for j, physio in enumerate(ages):
            cell = grid.get(morph, {}).get(physio)
            if cell and cell.get("rho") is not None:
                matrix[i, j] = cell["rho"]
                counts[i, j] = cell["n"]

    if np.all(np.isnan(matrix)):
        return _placeholder(theme, "no runs with both ages recorded in this selection")

    fig, ax = _figure(theme, width=5.6, height=4.8)
    # The grid is cells; icdlplot's horizontal rules across them would only be noise. Same line as
    # results/plot_dcee_grid.py, which is the figure this one previews.
    ax.grid(False)
    # 22.10.2026 icdlplot's age ramp, the two ends results/plot_dcee_grid.py interpolates between,
    # instead of a blue sequential scale of this app's own.
    ramp = age_colors()
    cmap = LinearSegmentedColormap.from_list("mimo_age", [ramp.get(1, SLATE_FALLBACK),
                                                          ramp.get(9, "#ff7f0e")])
    cmap.set_bad(ink("SUNK"))
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0, vmax=1, aspect="auto")

    for i in range(len(ages)):
        for j in range(len(ages)):
            if np.isnan(matrix[i, j]):
                ax.text(j, i, "--", ha="center", va="center", fontsize=9)
                continue
            # Ink flips on the dark half of the ramp so the label stays legible on its cell.
            cell_ink = "#ffffff" if matrix[i, j] > 0.55 else ink("INK")
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color=cell_ink,
                    fontsize=10)
            ax.text(j, i + 0.28, f"n={counts[i, j]}", ha="center", va="center", color=cell_ink,
                    fontsize=7.5, alpha=0.85)

    ax.set_xticks(range(len(ages)), [f"{a} mo" for a in ages])
    ax.set_yticks(range(len(ages)), [f"{a} mo" for a in ages])
    ax.set_xlabel("physiological age (actuation)")
    ax.set_ylabel("morphological age (body)")
    ax.set_title(title or "Best rho_max by embodiment", loc="center")
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.outline.set_visible(False)
    return _emit(fig)


def horizon_warning(run_ids):
    """Runs at different episode_steps are scored over lengths they never saw. Say so."""
    rows = db.query(
        f"SELECT DISTINCT episode_steps FROM runs WHERE run_id IN ({','.join('?' * len(run_ids))})",
        run_ids) if run_ids else []
    horizons = sorted({(r["episode_steps"] or 500) for r in rows})
    if len(horizons) > 1:
        return ("This selection mixes episode horizons (" +
                ", ".join(str(h) for h in horizons) +
                " steps). Curves are not directly comparable across them.")
    return None


# ---------------------------------------------------------------------------------------------
# Evaluation bar chart
# ---------------------------------------------------------------------------------------------

def dcee_grid(sources, out_path, metric="successful", threshold=0.75, width=None, height=None,
              title=None, panel_titles=None, colorbar=True, cbar_fraction=None, cbar_label=None,
              python=None, cwd=None):
    """Draw the cross-embodiment grid by calling results/plot_dcee_grid.py.

    Same reasoning as eval_bars: the script is what produces the thesis figure from the
    --embodiment_grid payload, so drawing it a second time here would give the document two
    versions of one figure. 'sources' is a list of payload paths, one panel each.

    The paper rcParams travel with the call, so the Settings dialog reaches a figure that is drawn
    in another process -- otherwise the app would show one style and the exported PDF another.
    """
    import subprocess

    if not sources:
        raise ValueError("no embodiment grid selected")

    size = THESIS_SIZES.get("single" if len(sources) == 1 else "double") or THESIS_SIZES["single"]
    argv = [python or "python", "results/plot_dcee_grid.py",
            f"--out={out_path}", f"--metric={metric}", f"--threshold={threshold}",
            f"--width={width or size[0]:.3f}",
            f"--height={height or (size[0] if len(sources) == 1 else size[1]):.3f}",
            f"--rcparams={rc_json()}"]
    if title:
        argv.append(f"--title={title}")
    if panel_titles is not None:
        # An empty value is meaningful -- it is how the caller asks for no panel title at all --
        # so this tests for None, not for truthiness.
        argv.append(f"--panel_titles={','.join(panel_titles)}")
    if not colorbar:
        argv.append("--no_colorbar")
    if cbar_fraction is not None:
        argv.append(f"--cbar_fraction={cbar_fraction}")
    if cbar_label:
        argv.append(f"--cbar_label={cbar_label}")
    for path in sources:
        argv.append("--json")
        argv.append(str(path))

    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=180)
    try:
        with open(out_path, "rb") as fh:
            return fh.read()
    except OSError:
        raise RuntimeError((proc.stderr or proc.stdout
                            or "plot_dcee_grid.py produced nothing")[-2000:])


def eval_bars(sources, out_path, metric="successful", threshold=0.75, xlabel="", ylabel=None,
              annotate=False, column="single", height=3.0, title=None, sort="given",
              colors=None, width=None, cells=None, python=None, cwd=None):
    """Draw the success bar chart by calling results/plot_eval_success.py.

    Deliberately a subprocess rather than a reimplementation: that script already produces the
    thesis figure from exactly the --group JSON the evaluation writes, and a second implementation
    of the same chart would drift from the one the document is built with. 'sources' is a list of
    (label, json_path).

    Returns the raw bytes of the rendered file.
    """
    import subprocess
    import json as _json

    # 'cells' are embodiment-sweep payloads: one bar per evaluated cell, labelled by the age it
    # was scored at. That is the CEE figure, and it reuses this path so the bars, the colours and
    # the exact page size are the ones the thesis bar chart already has.
    cells = list(cells or [])
    if not sources and not cells:
        raise ValueError("no evaluation files selected")

    # The script lays one panel out per posture and multiplies the width by their number, so the
    # target column width has to be divided by however many postures the payloads contain.
    postures = set()
    for _label, path in list(sources) + [(None, c) for c in cells]:
        try:
            with open(path) as fh:
                payload = _json.load(fh)
        except (OSError, ValueError):
            continue
        for row in payload.get("rows", []):
            if row.get("starting_position"):
                postures.add(row["starting_position"])
    # An explicit width is the width of the whole figure, like the one in the Figure panel, so it
    # is divided the same way the column preset is.
    total_width = width or (THESIS_SIZES.get(column) or THESIS_SIZES["single"])[0]
    panel_width = total_width / max(1, len(postures))

    argv = [python or "python", "results/plot_eval_success.py",
            f"--out={out_path}", f"--metric={metric}", f"--threshold={threshold}",
            f"--panel_width={panel_width:.3f}", f"--height={height}", f"--sort={sort}"]
    if xlabel is not None:
        argv.append(f"--xlabel={xlabel}")
    if ylabel:
        argv.append(f"--ylabel={ylabel}")
    if title:
        argv.append(f"--title={title}")
    if annotate:
        argv.append("--annotate")
    # Keyed on the bar label, which is what the script groups by: two sources sharing a label are
    # one bar. The label travels with the source below, so both sides agree on the key.
    for label, value in (colors or {}).items():
        argv.append(f"--color={label}={value}")
    for label, path in sources:
        argv.append("--json")
        argv.append(f"{label}={path}" if label else str(path))
    for path in cells:
        argv.append("--cells")
        argv.append(str(path))

    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=180)
    try:
        with open(out_path, "rb") as fh:
            return fh.read()
    except OSError:
        raise RuntimeError((proc.stderr or proc.stdout or "plot_eval_success.py produced nothing")[-2000:])
