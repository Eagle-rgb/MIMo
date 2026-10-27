""" Renders MIMo with the five Kobayashi markers on a transparent background, for figures.

22.10.2026 Re-plays one collected episode -- same run, same seed, deterministic policy, i.e.
exactly what 'kobayashi16_collect_episodes.py' recorded -- and writes

* 'mimo_markers.png': a three-quarter view of MIMo in his starting pose,
* 'roll_strip.png' plus 'roll_strip_<i>.png': top-down frames evenly spaced from the reset to side
  lying, the stretch the Kobayashi analysis uses,
* 'roll_strip.json': the time of every strip frame and the markers' y displacement over the
  episode, so a plot can mark the frames on the displacement curves.

The episode's index i maps to seed i - 1, because the collection seeds try n with 'seed0 + n' and
numbers only the successful tries -- valid as long as every try of that run rolled, which is
checked against the recorded displacement at the end ('--check_csv').

The cutout comes from a segmentation pass, as in 'eval_noise_baseline.py': a pixel is MIMo if it
shows a geom of a body other than the worldbody (floor and skybox are body 0), or a site. Both
passes run at 'SUPERSAMPLE' times the output size and the result is downsampled, which turns the
binary mask into an antialiased edge. Floor reflections are switched off, or the mirrored MIMo in
the floor would be counted as MIMo by the segmentation pass.

The markers are coloured per limb in the colours of 'kobayashi16_figures.py', assigned by the roll
direction of the episode (ipsilateral = the side MIMo rolls onto). Sites carry no physics, so
recolouring and enlarging them changes nothing in the simulation.
"""
import argparse
import json
import os

import mujoco
import numpy as np
import pandas as pd
from PIL import Image

from mimoEnv.eval_rollover import build_env, load_run_config
from results.kobayashi.kobayashi16_collect_episodes import load_policy

LIMB_COLORS = {'TR': '#1d2633', 'IA': '#d4531b', 'IL': '#b98a00', 'CA': '#2a64c9', 'CL': '#11907a'}
SITES = {'TR': 'KOBAYASHI_Torso',
         'Left Wrist': 'KOBAYASHI_LWrist', 'Left Ankle': 'KOBAYASHI_LAnkle',
         'Right Wrist': 'KOBAYASHI_RWrist', 'Right Ankle': 'KOBAYASHI_RAnkle'}
SUPERSAMPLE = 2
MARKER_RADIUS = 0.016  # m
# The top-down strip is a telephoto shot instead of an orthographic one: 'MjvCamera.orthographic'
# is ignored for a free camera under MuJoCo 3.11 (the scene camera still reports 0), and the global
# flag would also need fovy in metres. From 6 m with a 1.0 m field the perspective changes MIMo's
# 0.14 m thickness by 2 %, which no figure shows.
STRIP_DISTANCE_M = 6.0
STRIP_FIELD_M = 1.0  # MIMo is 0.71 m long at age 9.
STRIP_FOVY_DEG = float(np.degrees(2 * np.arctan(STRIP_FIELD_M / 2 / STRIP_DISTANCE_M)))


def limb_of_site(roll_left):
    """ Site key -> IA/IL/CA/CL for a roll to the left (True) or right (False). """
    ipsi, contra = ('Left', 'Right') if roll_left else ('Right', 'Left')
    return {'TR': 'TR', f'{ipsi} Wrist': 'IA', f'{ipsi} Ankle': 'IL',
            f'{contra} Wrist': 'CA', f'{contra} Ankle': 'CL'}


def hex_rgba(color):
    return [int(color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)] + [1.0]


class CutoutRenderer:
    """ RGB pass plus segmentation pass, combined into an antialiased RGBA image.

    **One renderer, one GL context.** Every 'mujoco.Renderer' is its own context and uploads all
    textures into it -- ~1 GB here, since the env keeps the face textures for rendering. The first
    version of this script built four (an RGB and a segmentation renderer for each of two image
    sizes) and the OOM killer took the whole terminal down on a 16 GB machine (22.10.2026). Both
    passes therefore go through the same renderer, and every image is rendered at the same pixel
    size and resized afterwards.

    No multisampling: it blends the id colours of the segmentation pass at every edge into ids
    that belong to no object (measured: geom 45 of 38). The edge is antialiased by rendering at
    'SUPERSAMPLE' times the output size and downsampling instead. """

    def __init__(self, model, render_px):
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, render_px)
        model.vis.global_.offheight = max(model.vis.global_.offheight, render_px)
        model.vis.quality.offsamples = 0
        self.model = model
        self.renderer = mujoco.Renderer(model, height=render_px, width=render_px)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        self.geom_bodyid = model.geom_bodyid
        self.option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self.option)
        self.option.sitegroup[:] = 1

    def render(self, data, camera, out_px, fovy):
        """ 'fovy' in degrees. MuJoCo reads a free camera's field of view from the model, not from
        the camera, so it is set here for every image. """
        self.model.vis.global_.fovy = fovy
        self.renderer.update_scene(data, camera=camera, scene_option=self.option)
        rgb = self.renderer.render()
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(data, camera=camera, scene_option=self.option)
            segmentation = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()
        objid, objtype = segmentation[:, :, 0], segmentation[:, :, 1]
        is_geom = (objtype == mujoco.mjtObj.mjOBJ_GEOM) & (objid >= 0) & (objid < len(self.geom_bodyid))
        # Clipped on both ends: site pixels carry site ids (up to nsite - 1 > ngeom) and the lookup
        # runs over every pixel before the mask discards them.
        on_mimo = is_geom & (self.geom_bodyid[np.clip(objid, 0, len(self.geom_bodyid) - 1)] != 0)
        on_mimo |= (objtype == mujoco.mjtObj.mjOBJ_SITE) & (objid >= 0)
        rgba = np.dstack([rgb, np.where(on_mimo, 255, 0).astype(np.uint8)])
        return Image.fromarray(rgba, 'RGBA').resize((out_px, out_px), Image.LANCZOS)


def crop_to_alpha(images, pad):
    """ Crops every image to the union of their alpha bounding boxes, plus 'pad' pixels. """
    boxes = np.array([im.getchannel('A').getbbox() for im in images])
    l, t = boxes[:, :2].min(axis=0)
    r, b = boxes[:, 2:].max(axis=0)
    w, h = images[0].size
    box = (max(l - pad, 0), max(t - pad, 0), min(r + pad, w), min(b + pad, h))
    return [im.crop(box) for im in images]


def strip_tiles(frames, pad, gap):
    """ One tile per frame: all tiles share the same height band (the union over all frames), and
    each is centred horizontally on its own frame's MIMo, so the sideways travel does not stretch
    the strip. Returns the tiles and the strip they make side by side with 'gap' pixels between. """
    boxes = np.array([im.getchannel('A').getbbox() for im in frames])
    top, bottom = boxes[:, 1].min() - pad, boxes[:, 3].max() + pad
    width = int((boxes[:, 2] - boxes[:, 0]).max() + 2 * pad)
    tiles = []
    for im, (l, t, r, b) in zip(frames, boxes):
        cx = (l + r) // 2
        tiles.append(im.crop((cx - width // 2, top, cx - width // 2 + width, bottom)))
    strip = Image.new('RGBA', (len(tiles) * width + (len(tiles) - 1) * gap, bottom - top), (0, 0, 0, 0))
    for i, tile in enumerate(tiles):
        strip.paste(tile, (i * (width + gap), 0))
    return tiles, strip


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', required=True, help="Run directory holding model_1.zip and data.yml.")
    parser.add_argument('--episode', type=int, required=True,
                        help="Episode number as in the collected CSV (1-based); seeds episode - 1.")
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--n_strip', type=int, default=10, help="Number of frames in the roll strip.")
    parser.add_argument('--size', type=int, default=1200, help="Output edge length of the hero render in px.")
    parser.add_argument('--strip_size', type=int, default=800, help="Edge length of one top-down frame in px.")
    parser.add_argument('--check_csv', help="Collected CSV to verify the replay against, with --run.")
    parser.add_argument('--run', type=int, help="Run number in --check_csv.")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    config = load_run_config(os.path.join(args.run_dir, 'model_1.zip'))
    env = build_env(config, 'supine', None)
    model = load_policy(os.path.join(args.run_dir, 'model_1.zip'), env,
                        algorithm=config.get('algorithm', 'PPO'))
    ids = {k: mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, s) for k, s in SITES.items()}

    # Play the episode once to know the roll direction and when side lying is reached.
    def play(record=None):
        obs, _ = env.reset(seed=args.episode - 1)
        ref = {k: env.data.site_xpos[i][1] * 1000 for k, i in ids.items()}
        track = [{k: 0.0 for k in ids}]
        if record: record(0)
        step, side = 0, None
        while side is None:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)
            step += 1
            track.append({k: env.data.site_xpos[i][1] * 1000 - ref[k] for k, i in ids.items()})
            if record: record(step)
            if info['side_lying'] == 1.0:
                side = step
            if step > 500:
                raise RuntimeError("No side lying within 500 steps.")
        return track, side

    track, side = play()
    roll_left = track[-1]['TR'] >= 0
    limbs = limb_of_site(roll_left)
    # Every other site with a visible colour would be drawn too once all site groups are on.
    env.model.site_rgba[:, 3] = 0.0
    for key, i in ids.items():
        env.model.site_rgba[i] = hex_rgba(LIMB_COLORS[limbs[key]])
        env.model.site_size[i][0] = MARKER_RADIUS

    # The analysis crops at side lying, i.e. keeps steps 0 .. side - 1.
    strip_steps = sorted({int(s) for s in np.round(np.linspace(0, side - 1, args.n_strip))})

    cutout = CutoutRenderer(env.model, max(args.size, args.strip_size) * SUPERSAMPLE)
    hero_cam = mujoco.MjvCamera()
    hero_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    hero_cam.azimuth, hero_cam.elevation, hero_cam.distance = 155, -55, 1.05
    top_cam = mujoco.MjvCamera()
    top_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    top_cam.azimuth, top_cam.elevation, top_cam.distance = 180, -90, STRIP_DISTANCE_M
    images = {}

    def record(step):
        if step == 0:
            hero_cam.lookat[:] = env.data.body('hip').xpos
            hero_cam.lookat[2] += 0.02
            top_cam.lookat[:] = env.data.body('hip').xpos
            images['hero'] = cutout.render(env.data, hero_cam, args.size, fovy=45)
        if step in strip_steps:
            images[step] = cutout.render(env.data, top_cam, args.strip_size, fovy=STRIP_FOVY_DEG)

    track2, side2 = play(record)
    assert side2 == side and track2 == track, "The replay is not deterministic."

    hero_img = crop_to_alpha([images['hero']], pad=12)[0]
    hero_img.save(os.path.join(args.out_dir, 'mimo_markers.png'))
    tiles, strip = strip_tiles([images[s] for s in strip_steps], pad=10, gap=12)
    for i, tile in enumerate(tiles):
        tile.save(os.path.join(args.out_dir, f'roll_strip_{i}.png'))
    strip.save(os.path.join(args.out_dir, 'roll_strip.png'))

    dt = env.dt * 1000.0
    y = {limbs[k]: [round(entry[k] * (1 if roll_left else -1), 3) for entry in track] for k in ids}
    json.dump({'run_dir': os.path.abspath(args.run_dir), 'episode': args.episode, 'roll_left': bool(roll_left),
               'dt_ms': dt, 'side_lying_step': side, 'strip_steps': strip_steps,
               'strip_times_ms': [s * dt for s in strip_steps], 'y_mm': y},
              open(os.path.join(args.out_dir, 'roll_strip.json'), 'w'), indent=1)
    print(f"Side lying at step {side}, roll to the {'left' if roll_left else 'right'}, "
          f"strip steps {strip_steps}.")

    if args.check_csv:
        df = pd.read_csv(args.check_csv, index_col=['Run', 'Episode', 'Time']).loc[(args.run, args.episode)]
        n = min(len(df), len(track))
        err = max(abs(df[k].values[i] - track[i][k]) for k in ids for i in range(n))
        print(f"Max deviation from the collected episode over {n} steps: {err:.4f} mm")
