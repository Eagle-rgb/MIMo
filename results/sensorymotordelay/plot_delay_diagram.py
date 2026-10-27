""" Process diagram of the sensorimotor delays (--sensory_delay, --motor_delay) around MIMo.

20.10.2026 Thesis figure for sec:sensorimotor_delay, also used in the presentation. One env step
as a loop: the sensors write o_t into the sensory delay buffer, MIMo's policy acts on the oldest
entry o_{t-d_s} (and on the undelayed goal), its action enters the motor delay buffer, the oldest
entry a_{t-d_m} drives the actuation model, and the physics step produces the state the sensors
read next. What is drawn is what 'MIMoEnv._delayed_observation' / '_delayed_action' do:

* both buffers are deques of length d+1, so 'delay=d' is exactly d steps;
* the sensory buffer is emptied at reset, so steps 0..d_s return the reset observation o_0;
* the motor buffer is pre-filled with d_m 'neutral_action()'s, so the first d_m steps are neutral;
* 'desired_goal' bypasses the sensory buffer -- it is the task, not something MIMo senses.

The observation is what the delay runs (26-10-18_*delay*) actually see: proprioception and
vestibular, no touch, no vision. MIMo himself is the RGBA still from 'render_mimo_cutout.py',
so this script needs no MuJoCo env.

The page is saved at exactly '--width' x '--height' (not cropped), so '\\includegraphics' needs
no scale factor -- 5.9 in is the text width under the thesis' 3 cm margins on A4.

    python results/sensorymotordelay/plot_delay_diagram.py
    python results/sensorymotordelay/plot_delay_diagram.py --png_dpi=600
"""

import argparse
import pathlib
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

# Importing icdlplot applies the thesis/ICDL rcParams as a side effect.
from results.icdlplot import COLORS  # noqa: E402

COL_SENSE = "#3a6ea5"
COL_MOTOR = COLORS[6]
COL_WORLD = "#666666"
X_MAX = 100.0


def tint(colour, amount):
    """ 'colour' mixed with white; amount 0 is white, 1 the colour itself. """
    from matplotlib.colors import to_rgb
    return tuple(1 - amount * (1 - c) for c in to_rgb(colour))


def box(ax, x, y, w, h, colour, title, lines=(), fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=tint(colour, 0.12), ec=colour, lw=1.2, zorder=2))
    n = len(lines)
    top = y + h / 2 + 2.0 * n / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=fs, weight="bold",
            color=colour, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 3.0 * (i + 1) + 0.4, line, ha="center", va="center",
                fontsize=fs - 1, zorder=3)


def fifo(ax, x, y, labels, colour, cell_w=5.6, cell_h=7.0):
    """ A shift register drawn as cells, newest on the left, oldest (the output) on the right. """
    for i, label in enumerate(labels):
        out = i == len(labels) - 1
        ax.add_patch(Rectangle((x + i * cell_w, y - cell_h / 2), cell_w, cell_h,
                               fc=tint(colour, 0.45 if out else 0.12), ec=colour, lw=1.0,
                               zorder=2))
        ax.text(x + (i + 0.5) * cell_w, y, label, ha="center", va="center", fontsize=8,
                zorder=3)
    return x + len(labels) * cell_w


def arrow(ax, points, colour, ls="-", lw=1.4):
    """ A polyline with an arrow head on its last segment. """
    points = np.asarray(points, dtype=float)
    if len(points) > 2:
        ax.plot(points[:-1, 0], points[:-1, 1], color=colour, lw=lw, ls=ls,
                solid_capstyle="butt", zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=9,
                                 color=colour, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=1))


def draw(width, height, mimo_png):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    y_max = X_MAX * height / width
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, y_max)
    ax.set_aspect("equal")
    ax.axis("off")

    box_h = 12.0
    y_loop = 3.0 + box_h / 2     # the return path: actuation -> physics -> sensors
    sw = 21.0                    # width of the two buffers and of the boxes under them

    # MIMo, the policy, fills the space above the return path; the forward path runs through
    # his hands.
    img = plt.imread(mimo_png)
    my = y_loop + box_h / 2 + 6.0
    mh = y_max - 1.0 - my
    mw = mh * img.shape[1] / img.shape[0]
    mx = X_MAX / 2 - mw / 2
    y_row = my + 0.56 * mh
    ax.imshow(img, extent=(mx, mx + mw, my, my + mh), zorder=4, interpolation="lanczos")
    ax.text(mx + mw / 2, my - 2.2, r"policy $a_t = \pi_\theta(o_{t-d_s},\, g)$", ha="center",
            va="center", fontsize=8.5)

    # Sensors, bottom left: o_t enters the sensory buffer from below.
    sx = 2.5
    box(ax, sx, y_loop - box_h / 2, sw, box_h, COL_SENSE, "sensors",
        ("proprioception,", r"vestibular $\rightarrow o_t$"))

    # Sensory delay buffer.
    bx = sx
    b_end = fifo(ax, bx, y_row, [r"$o_t$", r"$o_{t-1}$", r"$\cdots$", r"$o_{t-d_s}$"], COL_SENSE,
                 cell_w=sw / 4)
    ax.text((bx + b_end) / 2, y_row + 7.6, "sensory delay", ha="center", va="center",
            fontsize=9, weight="bold", color=COL_SENSE)
    ax.text((bx + b_end) / 2, y_row + 4.9, r"FIFO, $d_s$ steps", ha="center", va="center",
            fontsize=7.5)
    ax.text((bx + b_end) / 2 + 2.0, y_row - 5.3, r"steps $0\ldots d_s$ repeat $o_0$", ha="center",
            va="center", fontsize=7, style="italic", color="0.3")
    arrow(ax, [(bx + sw / 8, y_loop + box_h / 2), (bx + sw / 8, y_row - 3.5)], COL_SENSE)
    arrow(ax, [(b_end, y_row), (mx + 0.01 * mw, y_row)], COL_SENSE)

    # The goal is the task, not a sensation: it bypasses the sensory buffer.
    y_goal = my + 0.91 * mh
    ax.text(bx, y_goal, r"goal $g$ (not delayed)", ha="left", va="center", fontsize=7.5,
            color="0.3")
    arrow(ax, [(bx + 20.0, y_goal), (mx + 0.33 * mw, y_goal)], "0.45", ls=(0, (3, 2)), lw=1.0)

    # Motor delay buffer.
    cx = X_MAX - 2.5 - sw
    c_end = fifo(ax, cx, y_row, [r"$a_t$", r"$a_{t-1}$", r"$\cdots$", r"$a_{t-d_m}$"], COL_MOTOR,
                 cell_w=sw / 4)
    ax.text((cx + c_end) / 2, y_row + 7.6, "motor delay", ha="center", va="center",
            fontsize=9, weight="bold", color=COL_MOTOR)
    ax.text((cx + c_end) / 2, y_row + 4.9, r"FIFO, $d_m$ steps", ha="center", va="center",
            fontsize=7.5)
    ax.text((cx + c_end) / 2 - 2.0, y_row - 5.3, r"prefilled: $d_m \times$ neutral",
            ha="center", va="center", fontsize=7, style="italic", color="0.3")
    arrow(ax, [(mx + 0.90 * mw, y_row), (cx, y_row)], COL_MOTOR)

    # Actuation, bottom right: a_{t-d_m} leaves the motor buffer downwards.
    arrow(ax, [(c_end - sw / 8, y_row - 3.5), (c_end - sw / 8, y_loop + box_h / 2)], COL_MOTOR)
    box(ax, cx, y_loop - box_h / 2, sw, box_h, COL_MOTOR, "actuation",
        ("spring-damper", r"$\tau_t = \mathrm{gear} \odot a_{t-d_m}$"))

    # Physics in the middle of the return path, under MIMo.
    pw = 22.0
    px = X_MAX / 2 - pw / 2
    box(ax, px, y_loop - box_h / 2, pw, box_h, COL_WORLD, "MuJoCo physics",
        (r"one step $\Delta t = 10$ ms", r"($2 \times 5$ ms substeps)"))
    arrow(ax, [(cx, y_loop), (px + pw, y_loop)], COL_MOTOR)
    ax.text((cx + px + pw) / 2, y_loop + 0.8, r"$\tau_t$", ha="center", va="bottom", fontsize=8.5)
    arrow(ax, [(px, y_loop), (sx + sw, y_loop)], COL_WORLD)
    ax.text((px + sx + sw) / 2, y_loop + 0.8, r"$s_{t+1}$", ha="center", va="bottom",
            fontsize=8.5)
    ax.text((px + sx + sw) / 2, y_loop - 0.8, r"$t \leftarrow t+1$", ha="center", va="top",
            fontsize=7.5, color="0.3")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--width', type=float, default=5.9, help="Page width in inches.")
    parser.add_argument('--height', type=float, default=3.6, help="Page height in inches.")
    parser.add_argument('--mimo', default=str(HERE / 'mimo_supine_topdown.png'),
                        help="RGBA still from render_mimo_cutout.py.")
    parser.add_argument('--png_dpi', type=int, default=400)
    parser.add_argument('--out', default=str(HERE / 'sensorimotor_delay_diagram'),
                        help="Output path without extension; writes .pdf and .png.")
    args = parser.parse_args()

    fig = draw(args.width, args.height, args.mimo)
    # 'bbox_inches=None' means "use the rcParam", and icdlplot sets 'savefig.bbox' to 'tight'
    # (a 5.9 x 3.6 in request came out 6.1 x 3.8 in), hence the explicit 'standard'.
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(args.out + '.pdf')
        fig.savefig(args.out + '.png', dpi=args.png_dpi)
    print(f"wrote {args.out}.pdf and .png")


if __name__ == '__main__':
    main()
