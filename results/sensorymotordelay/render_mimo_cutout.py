""" MIMo supine, top-down, smiling, as an RGBA cutout for the sensorimotor delay figure.

20.10.2026 The centre piece of 'plot_delay_diagram.py'. Rendered once and saved, so the figure
itself needs no MuJoCo env (one env is ~3.6 GB) and can be re-laid-out in seconds.

* Age 9, supine, no ISR -- the reset pose every delay run starts from -- then '--settle' null
  action steps so the limbs lie on the floor instead of hanging where the reset placed them.
* Top-down camera of 'render.utils' (azimuth flipped for supine, so the head is at the top).
* Face swapped to 'happy' via 'swap_facial_expression'; the textures must therefore be kept.
* Background cut away with a segmentation pass: a pixel is MIMo if its geom does not belong to the
  worldbody (body 0 = floor and skybox), the rule of 'eval_noise_baseline.make_frame_source'.

    MUJOCO_GL=osmesa python results/sensorymotordelay/render_mimo_cutout.py
"""

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
HERE = pathlib.Path(__file__).resolve().parent


def render_cutout(size, settle, distance):
    import gymnasium as gym
    import mujoco
    import mimoEnv  # noqa: F401  (registers the envs)
    from render.utils import create_top_down_camera, render_top_down

    env = gym.make('MIMoRollOver-v0', starting_position='supine', isr=False,
                   age_morph=9, age_physio=9).unwrapped
    env.reset(seed=0)
    neutral = env.actuation_model.neutral_action()
    for _ in range(settle):
        env.step(neutral)
    env.swap_facial_expression("happy")
    mujoco.mj_forward(env.model, env.data)

    # The scene's offscreen buffer is smaller than a print-resolution still.
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, size)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, size)
    renderer = mujoco.Renderer(env.model, height=size, width=size)
    cam = create_top_down_camera('supine')
    cam.distance = distance
    rgb = render_top_down(env.data, renderer, cam)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(env.data, camera=cam)
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    renderer.close()

    objid, objtype = seg[:, :, 0], seg[:, :, 1]
    is_geom = (objtype == mujoco.mjtObj.mjOBJ_GEOM) & (objid >= 0)
    on_mimo = is_geom & (env.model.geom_bodyid[np.clip(objid, 0, None)] != 0)
    rgba = np.dstack([rgb, np.where(on_mimo, 255, 0).astype(np.uint8)])

    # Crop to MIMo plus a small margin, so the figure can place him by his own extent.
    ys, xs = np.nonzero(on_mimo)
    pad = size // 50
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, size)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, size)
    env.close()
    return rgba[y0:y1, x0:x1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--size', type=int, default=1600, help="Render edge length in pixels.")
    parser.add_argument('--settle', type=int, default=150,
                        help="Null-action steps after reset before the still is taken.")
    parser.add_argument('--distance', type=float, default=1.25, help="Camera distance in metres.")
    parser.add_argument('--out', default=str(HERE / 'mimo_supine_topdown.png'))
    args = parser.parse_args()

    from PIL import Image
    rgba = render_cutout(args.size, args.settle, args.distance)
    Image.fromarray(rgba).save(args.out)
    print(f"wrote {args.out} ({rgba.shape[1]}x{rgba.shape[0]})")


if __name__ == '__main__':
    main()
