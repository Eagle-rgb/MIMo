"""Age strip: MIMo lying supine at several ages, top-down, cut out, side by side at true scale.

10.11.2026 For the thesis, as the age counterpart of the missing-limb strip
(img/missinglimbs/mimolimb_strip.png) and smaller than the roll strips (5.6 x 3 in). One env is
built and grown to each age in turn (morph = physio, i.e. MIMo aged as a whole) via
set_embodiment, reset into the supine start posture (ISR off, the 30 settle steps included, so
this is exactly what an episode starts from) and rendered with roll_strip's camera:
eval_noise_baseline.make_frame_source(..., 'top', transparent=True), i.e. the illustrations.py
top-down free camera, azimuth flipped for supine so the head is up, floor and skybox removed by
the segmentation pass.

**The scale is the same for every age.** The camera stands at a fixed distance (1.1 m above the
floor plane) and only re-centres, so render pixels per metre are identical across ages; the
composite then applies one resize factor to all of them, chosen so the tallest (oldest) MIMo
fills '--fill' of the figure height. The copies stand on a common baseline (feet at the bottom),
so the growth reads directly off the figure, and their centres are spaced evenly over the width.

The figure comes out at exactly '--figsize' (default 5.6 x 1.8 in, the text width) at '--dpi',
so \\includegraphics needs no scale factor.

Usage:
    MUJOCO_GL=osmesa python results/age_strip.py
    MUJOCO_GL=osmesa python results/age_strip.py --ages=1,3,6,9 --figsize=5.6,1.8
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def render_ages(ages, size, seed):
    """{age: RGBA crop} of MIMo lying supine, all at the same render scale."""
    import gymnasium as gym

    import mimoEnv  # noqa: F401  (registers the envs)
    from mimoEnv.eval_noise_baseline import make_frame_source

    env = gym.make('MIMoRollOver-v0', starting_position='supine', isr=False, touch_params=None,
                   done_active=False, age_morph=ages[0], age_physio=ages[0]).unwrapped
    crops = {}
    try:
        for age in ages:
            env.set_embodiment(age, age)
            # The scenes cap the offscreen framebuffer at 800 px. A visual setting only.
            gl = env.model.vis.global_
            gl.offwidth, gl.offheight = max(gl.offwidth, size), max(gl.offheight, size)
            env.reset(seed=seed)
            grab, close = make_frame_source(env, 'top', size, transparent=True)
            try:
                frame = grab()
            finally:
                close()
            ys, xs = np.nonzero(frame[:, :, 3])
            if ys.min() == 0 or xs.min() == 0 or ys.max() == size - 1 or xs.max() == size - 1:
                raise SystemExit(f"Age {age}: MIMo touches the frame edge; raise --size.")
            crop = frame[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
            # Paint the cut-away floor white, for anything that ignores the alpha channel.
            crop[crop[:, :, 3] == 0, :3] = 255
            crops[age] = crop
            print(f"age {age:g}: {crop.shape[1]} x {crop.shape[0]} px")
    finally:
        env.close()
    return crops


def compose(crops, figsize, dpi, fill):
    """One RGBA canvas of exactly figsize * dpi px, copies feet-aligned and evenly spaced."""
    from PIL import Image

    width, height = int(round(figsize[0] * dpi)), int(round(figsize[1] * dpi))
    tallest = max(c.shape[0] for c in crops.values())
    scale = fill * height / tallest
    margin = (height - tallest * scale) / 2
    canvas = Image.new('RGBA', (width, height), (255, 255, 255, 0))
    n = len(crops)
    for k, crop in enumerate(crops.values()):
        h, w = crop.shape[:2]
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        tile = Image.fromarray(crop).resize((sw, sh), Image.LANCZOS)
        cx = (k + 0.5) * width / n
        x, y = int(round(cx - sw / 2)), int(round(height - margin - sh))
        if x < 0 or x + sw > width:
            raise SystemExit(f"Copy {k + 1} ({sw / dpi:.2f} in wide) does not fit its "
                             f"{figsize[0] / n:.2f} in slot; widen --figsize or lower --fill.")
        canvas.alpha_composite(tile, (x, y))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ages', default='1,3,6,9', help="Comma separated ages in months.")
    parser.add_argument('--size', type=int, default=1400, help="Render edge length in px.")
    parser.add_argument('--figsize', default='5.6,1.8', help="Figure size in inches, 'w,h'.")
    parser.add_argument('--dpi', type=int, default=600)
    parser.add_argument('--fill', type=float, default=0.98,
                        help="Share of the figure height the oldest MIMo fills.")
    parser.add_argument('--seed', type=int, default=0, help="Reset seed (joint noise).")
    parser.add_argument('--out', default=None, help="Output directory.")
    args = parser.parse_args()

    ages = [float(a) for a in args.ages.split(',')]
    figsize = tuple(float(v) for v in args.figsize.split(','))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'age_strip')
    os.makedirs(out, exist_ok=True)

    crops = render_ages(ages, args.size, args.seed)
    from PIL import Image
    for age, crop in crops.items():
        Image.fromarray(crop).save(os.path.join(out, f"supine_age{age:g}.png"))
    canvas = compose(crops, figsize, args.dpi, args.fill)
    path = os.path.join(out, 'supine_age_strip.png')
    canvas.save(path, dpi=(args.dpi, args.dpi))
    print(f"{figsize[0]} x {figsize[1]} in at {args.dpi} dpi -> {path}")


if __name__ == '__main__':
    main()
