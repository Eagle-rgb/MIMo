"""Roll strip: N top-down stills of one trained policy's roll, overlapped into one movement figure.

20.10.2026 For the thesis figure (supine-to-prone and prone-to-supine). One evaluation episode is
replayed under the eval_rollover protocol (ISR off, goal pinned, deterministic actions, seed
1000 + episode) and every step is rendered with the camera of illustrations.py's frame_1..4
stills: top-down, re-centred on MIMo each frame, azimuth flipped for supine so the head is up.

The cutout is eval_noise_baseline's: a second render pass in segmentation mode, and a pixel is
MIMo when its geom does not belong to the worldbody (body 0 is exactly floor and skybox). So the
floor and its shadows go, MIMo keeps his own shading.

The frames are spaced evenly over steps 0 .. the first step with rho >= 0.95, like
eval_noise_baseline's --keyframes: frame 0 is the start posture, the last one the roll.
'--after' extends the window by that many steps so the settled end posture is in it too.

All stills are cropped to the *same* box -- the union of MIMo's silhouettes over the chosen
frames -- so the scale is identical across the strip.

The strip is a chronophotograph, not a row of tiles: the frames are shifted left to right by a
constant step and alpha-composited, later frames on top, so the copies overlap and read as one
movement. The step is solved for so that the composite fills '--figsize' exactly (5.6 x 3 in by
default, the thesis text width); a row of 30 separate tiles would be ~17000 px wide. '--fade'
lets the early frames recede so the end posture stands out.

Usage:
    MUJOCO_GL=osmesa python results/roll_strip.py \
        --model=models/roll_over/26-08-19/supine/26-08-19_supine_ep100_run_0/model_1.zip
    # re-lay out the stills already on disk, without simulating again
    python results/roll_strip.py --from_frames=results/roll_strip/supine --fade=0.4
"""
import argparse
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def protocol_args(episode_steps=None):
    """The namespace resolve_run expects, with every override unset."""
    return SimpleNamespace(starting_position=None, goal=None, episode_steps=episode_steps,
                           physio_age=None, morph_age=None, rigid_floor=False,
                           floor_softness=None, floor_friction=None, floor_solimp_width=None,
                           missing_limb=None, missing_limb_mode=None, ghost_obs=None)


def record_episode(model, env, seed, episode_steps, size):
    """Run one episode and return (RGBA frames, rho per frame). Frame i is the state after step i."""
    from mimoEnv.eval_noise_baseline import make_frame_source

    # The scenes cap the offscreen framebuffer at 800 px. It is a visual setting only, so raising
    # it on the compiled model leaves the physics untouched.
    gl = env.model.vis.global_
    gl.offwidth, gl.offheight = max(gl.offwidth, size), max(gl.offheight, size)
    grab, close = make_frame_source(env, 'top', size, transparent=True)
    obs, _ = env.reset(seed=seed)
    frames = [grab()]
    trace = [float(env.get_achieved_goal_cos_mean()[0])]
    try:
        for _ in range(episode_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, *_ = env.step(action)
            frames.append(grab())
            trace.append(float(env.get_achieved_goal_cos_mean()[0]))
    finally:
        close()
    return frames, np.asarray(trace)


def union_box(frames, pad):
    """Bounding box (y0, y1, x0, x1) of the alpha channel over all frames, padded."""
    mask = np.any([f[:, :, 3] > 0 for f in frames], axis=0)
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (max(ys.min() - pad, 0), min(ys.max() + pad + 1, h),
            max(xs.min() - pad, 0), min(xs.max() + pad + 1, w))


def outlined(frame, width, grey):
    """The frame with a 'width' px contour of value 'grey' drawn around its silhouette.

    At 95 % overlap thirty copies of MIMo otherwise merge into one band of colour; the contour is
    what lets the eye separate them.
    """
    import cv2

    if width <= 0:
        return frame
    alpha = frame[:, :, 3]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    ring = (cv2.dilate(alpha, kernel) > 0) & (alpha == 0)
    out = frame.copy()
    out[ring] = (grey, grey, grey, 255)
    return out


def overlap(frames, step, fade, outline=0, grey=60):
    """Composite the frames shifted by 'step' px each, later ones on top ("over" operator).

    'fade' is the opacity of the first frame; it rises linearly to 1 for the last. Premultiplied
    alpha, so a half-transparent copy over another blends rather than darkens.
    """
    frames = [outlined(f, outline, grey) for f in frames]
    h, w = frames[0].shape[:2]
    n = len(frames)
    canvas = np.zeros((h, w + int(np.ceil(step * (n - 1))), 4))
    for k, frame in enumerate(frames):
        x = int(round(k * step))
        a = frame[:, :, 3:] / 255.0 * (fade + (1 - fade) * k / max(n - 1, 1))
        region = canvas[:, x:x + w]
        region[:, :, :3] = frame[:, :, :3] / 255.0 * a + region[:, :, :3] * (1 - a)
        region[:, :, 3:] = a + region[:, :, 3:] * (1 - a)
    rgb = np.where(canvas[:, :, 3:] > 0, canvas[:, :, :3] / np.maximum(canvas[:, :, 3:], 1e-9), 1.0)
    out = np.dstack([rgb, canvas[:, :, 3]])
    # Crop to what is actually drawn: the shared crop box is padded for the widest frame.
    ys, xs = np.nonzero(out[:, :, 3] > 0)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def fit_step(frames, aspect, fade):
    """The shift that makes the composite's width/height equal 'aspect'.

    Width grows monotonically with the step, so a bisection is enough. If even no overlap at all
    is narrower than 'aspect', the frames are laid side by side and the figure gets side margins.
    """
    width = frames[0].shape[1]
    low, high = 0.0, float(width)
    for _ in range(30):
        mid = (low + high) / 2
        h, w = overlap(frames, mid, fade).shape[:2]
        low, high = (mid, high) if w / h < aspect else (low, mid)
    return low


def fit_ppi(image, figsize):
    """Render pixels per inch at which 'image' just fits into 'figsize'."""
    h, w = image.shape[:2]
    return max(w / figsize[0], h / figsize[1])


def save_figure(image, figsize, dpi, path_stem, ppi):
    """Write the composite at exactly 'figsize' (no tight bbox), centred, transparent around it.

    'ppi' is the scale in render pixels per inch. Passing it rather than always fitting is what
    lets two strips (supine and prone) come out at the same size of MIMo.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image, interpolation='lanczos')
    h, w = image.shape[:2]
    half_w, half_h = figsize[0] * ppi / 2, figsize[1] * ppi / 2
    if w > 2 * half_w + 1 or h > 2 * half_h + 1:
        raise SystemExit(f"At {ppi:.0f} px/in the strip ({w / ppi:.2f} x {h / ppi:.2f} in) does "
                         f"not fit into {figsize[0]} x {figsize[1]} in.")
    cx, cy = (w - 1) / 2, (h - 1) / 2
    ax.set_xlim(cx - half_w, cx + half_w)
    ax.set_ylim(cy + half_h, cy - half_h)
    ax.set_aspect('equal')
    ax.axis('off')
    for suffix in ('pdf', 'png'):
        fig.savefig(f"{path_stem}.{suffix}", dpi=dpi, transparent=True)
    plt.close(fig)


def load_frames(directory):
    """The stills and metadata a previous run wrote into 'directory'."""
    import cv2

    (meta_path,) = glob.glob(os.path.join(directory, '*_frames.json'))
    with open(meta_path) as handle:
        meta = json.load(handle)
    prefix = meta_path[:-len('_frames.json')]
    frames = [cv2.cvtColor(cv2.imread(f"{prefix}_frame{k + 1:02d}.png", cv2.IMREAD_UNCHANGED),
                           cv2.COLOR_BGRA2RGBA) for k in range(len(meta['frames']))]
    return frames, meta, prefix


def simulate_frames(args):
    """Replay the episode and write the stills plus their metadata; returns what load_frames does."""
    import cv2

    import mimoEnv  # noqa: F401  (registers the envs)
    from mimoEnv.eval_rollover import ROLL_THRESHOLD, build_env, load_policy, resolve_run

    config, start, goal, episode_steps = resolve_run(args.model, protocol_args())
    env = build_env(config, start, goal)
    model = load_policy(args.model, config.get('algorithm', 'PPO'), env)
    frames, trace = record_episode(model, env, 1000 + args.episode, episode_steps, args.size)
    dt = env.dt
    env.close()

    rolled = np.flatnonzero(trace >= ROLL_THRESHOLD)
    if not rolled.size:
        raise SystemExit(f"Episode {args.episode} never reached rho {ROLL_THRESHOLD} "
                         f"(max {trace.max():.3f}); pick another --episode.")
    last = min(int(rolled[0]) + args.after, len(frames) - 1)
    wanted = [int(round(i)) for i in np.linspace(0, last, args.frames)]

    chosen = [frames[i] for i in wanted]
    y0, y1, x0, x1 = union_box(chosen, args.pad)
    chosen = [f[y0:y1, x0:x1].copy() for f in chosen]
    # The cutout only sets alpha; the floor is still in the RGB underneath. Anything that ignores
    # the channel (some previewers, a JPEG export) would show it, so it is painted white.
    for frame in chosen:
        frame[frame[:, :, 3] == 0, :3] = 255

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roll_strip', start)
    os.makedirs(out, exist_ok=True)
    prefix = os.path.join(out, f"{start}")
    for k, frame in enumerate(chosen):
        cv2.imwrite(f"{prefix}_frame{k + 1:02d}.png", cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA))

    meta = dict(model=os.path.abspath(args.model), starting_position=start,
                seed=1000 + args.episode, first_roll_step=int(rolled[0]), dt=dt,
                frames=[dict(frame=k + 1, step=i, t=round(i * dt, 4), rho=round(trace[i], 4))
                        for k, i in enumerate(wanted)])
    with open(f"{prefix}_frames.json", 'w') as handle:
        json.dump(meta, handle, indent=2)
    print(f"{start}: roll at step {rolled[0]} ({rolled[0] * dt:.2f} s), "
          f"{len(wanted)} frames over steps 0..{last}, tile {x1 - x0}x{y1 - y0} px -> {out}")
    return chosen, meta, prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model')
    source.add_argument('--from_frames', metavar='DIR',
                        help="Reuse the stills a previous run wrote into DIR; no simulation.")
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--episode', type=int, default=0,
                        help="Evaluation episode index; the env is seeded with 1000 + this.")
    parser.add_argument('--after', type=int, default=0,
                        help="Extend the window this many steps past the first rho >= 0.95.")
    parser.add_argument('--size', type=int, default=1000, help="Render edge length in px.")
    parser.add_argument('--pad', type=int, default=6, help="Padding around the crop in px.")
    parser.add_argument('--figsize', default='5.6,3', help="Figure size in inches, 'w,h'.")
    parser.add_argument('--dpi', type=int, default=600)
    # 20.10.2026 Default 1: at 30 frames and ~95 % overlap a fade lets the translucent early copies
    # blend into a muddy band, while opaque copies with a contour stay separable.
    parser.add_argument('--fade', type=float, default=1.0,
                        help="Opacity of the first frame, rising linearly to 1 for the last. "
                             "1 keeps every frame opaque.")
    parser.add_argument('--outline', type=int, default=3,
                        help="Width in px (at render resolution) of the dark contour around each "
                             "copy; 0 for none.")
    parser.add_argument('--height', type=float, default=1.0,
                        help="Share of the figure height MIMo fills. Below 1 he is drawn smaller "
                             "and, at the same figure width, the copies spread further apart.")
    parser.add_argument('--like', metavar='JSON',
                        help="Take shift and scale from another strip's <name>.json instead of "
                             "fitting, so two strips match (overrides --height).")
    parser.add_argument('--every', type=int, default=1,
                        help="Use only every N-th still, counted back from the last so the roll "
                             "itself stays in. The strip is then named <posture>_strip<count>.")
    parser.add_argument('--out', default=None,
                        help="Output directory (default: results/roll_strip/<posture>).")
    args = parser.parse_args()

    if args.from_frames:
        frames, meta, prefix = load_frames(args.from_frames)
    else:
        frames, meta, prefix = simulate_frames(args)

    figsize = tuple(float(v) for v in args.figsize.split(','))
    if args.out and args.from_frames:
        os.makedirs(args.out, exist_ok=True)
        prefix = os.path.join(args.out, os.path.basename(prefix))
    name = f"{prefix}_strip"
    if args.every > 1:
        # Counted back from the last still: the end of the roll is the frame the figure must have,
        # while the first two stills are both the start posture and barely differ.
        frames = frames[::-1][::args.every][::-1]
        name += str(len(frames))
    if args.like:
        # Shift and scale from another strip, so e.g. the prone figure matches the supine one.
        # Both postures are rendered by the same camera at the same distance and size, so equal
        # pixels mean equal metres.
        with open(args.like) as handle:
            like = json.load(handle)
        step, ppi = like['step_px'], like['ppi']
        image = overlap(frames, step, args.fade, args.outline)
    else:
        step = fit_step(frames, figsize[0] / (figsize[1] * args.height), args.fade)
        image = overlap(frames, step, args.fade, args.outline)
        ppi = fit_ppi(image, (figsize[0], figsize[1] * args.height))
    save_figure(image, figsize, args.dpi, name, ppi)
    with open(f"{name}.json", 'w') as handle:
        json.dump(dict(frames=len(frames), step_px=step, ppi=ppi, figsize=figsize,
                       steps=[f['step'] for f in meta['frames']][::-1][::args.every][::-1]),
                  handle, indent=2)
    print(f"strip: {len(frames)} frames, shift {step:.1f} px = {step / ppi:.3f} in "
          f"({100 * (1 - step / frames[0].shape[1]):.0f} % overlap), MIMo "
          f"{image.shape[1] / ppi:.2f} x {image.shape[0] / ppi:.2f} in of "
          f"{figsize[0]}x{figsize[1]} in -> {name}.pdf/.png")


if __name__ == '__main__':
    main()
