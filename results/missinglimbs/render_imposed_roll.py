"""Render MIMo in the imposed roll pose the tipping probe starts from.

Same placement as 'tipping_probe_all.impose_roll' -- the starting quaternion with euler[0] set
to the roll angle, lowered to FLOOR_CLEARANCE, at rest -- so the picture is literally the state
the probe measures from, not a reconstruction of it.

The camera looks along MIMo's long axis from his head end (azimuth 180), which is the view the
roll angle reads off; the default is the three-quarter version of it, where the remaining arm is
visible too. Azimuth 0 -- the same axial view from his feet -- is blocked by his head, which
fills the frame. Note what the head end means for sides: **his left is on the image left**.

Two files per pose: a cut-out with the floor and skybox removed through a segmentation pass
('geom_bodyid != 0' is the test for "this is MIMo", body 0 being the worldbody), matching the
other missing-limb figures, and one with the floor left in, because a roll angle is much easier
to judge against a horizon.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser('~/MIMo'))

import mujoco
import gymnasium as gym
from PIL import Image
import mimoEnv  # noqa: F401  (registers MIMoRollOver-v0)
from mimoEnv.envs.roll_over import FLOOR_CLEARANCE, parse_missing_limb
from mimoEnv.eval_rollover import LATERALITY_BODIES
from mimoEnv.utils import get_minimal_z_coordinate

# The scene declares <global offwidth="800" offheight="800"/>, which caps the offscreen buffer.
MAX_RENDER_SIZE = 800


def impose_roll(env, degrees):
    """Place MIMo in his starting posture rolled by 'degrees', resting on the floor, at rest."""
    qpos = env.data.qpos.copy()
    pitch = np.pi / 2.0 if env.starting_position == 'prone' else -np.pi / 2.0
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([np.deg2rad(degrees), pitch, 0.0]), 'xyz')
    qpos[3:7] = quat
    env.data.qpos[:] = qpos
    mujoco.mj_forward(env.model, env.data)
    env.data.qpos[2] += FLOOR_CLEARANCE - get_minimal_z_coordinate(env.model, env.data)
    env.set_state(env.data.qpos, np.zeros(env.data.qvel.shape))


def side_label(env):
    left_up = np.mean([env.data.body(b).xmat.reshape(3, 3)[2, 1] for b in LATERALITY_BODIES])
    return 'left' if left_up < 0 else 'right'


def render_pair(env, renderer, cam):
    """(rgb, rgba) of the current state: the plain render, and the same with MIMo cut out."""
    renderer.update_scene(env.data, camera=cam)
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(env.data, camera=cam)
    segmentation = renderer.render()[:, :, 0].copy()
    renderer.disable_segmentation_rendering()
    # Body 0 is the worldbody, i.e. exactly the floor and the skybox.
    visible = segmentation >= 0
    is_mimo = np.zeros(segmentation.shape, dtype=bool)
    is_mimo[visible] = env.model.geom_bodyid[segmentation[visible]] != 0
    rgba = np.dstack([rgb, np.where(is_mimo, 255, 0).astype(np.uint8)])
    return rgb, rgba


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--missing_limb', default=None, metavar='LIMB[+LIMB...]',
                        help="Limbs to remove, e.g. 'right_arm'; omit for the intact body.")
    parser.add_argument('--posture', default='supine', choices=('prone', 'supine'),
                        help="Starting posture the roll is imposed from.")
    parser.add_argument('--angles', default='-75,75',
                        help="Comma separated imposed roll angles in degrees.")
    # 180 looks along the long axis from MIMo's head, which is the view the roll angle reads
    # off; the default here is the three-quarter version of it, where the remaining arm is also
    # visible. A pure axial view from the feet (azimuth 0) is blocked by the head.
    parser.add_argument('--azimuth', type=float, default=215.0, help="Camera azimuth.")
    parser.add_argument('--elevation', type=float, default=-18.0, help="Camera elevation.")
    parser.add_argument('--distance', type=float, default=1.3,
                        help="Camera distance as a multiple of model.stat.extent.")
    parser.add_argument('--size', type=int, default=MAX_RENDER_SIZE, help="Render edge length.")
    parser.add_argument('--label', default='', help="Suffix for the file names, e.g. a view name.")
    parser.add_argument('--out_dir', required=True, help="Directory for the PNGs.")
    parser.add_argument('--seed', type=int, default=0, help="Reset seed.")
    args = parser.parse_args()

    if args.size > MAX_RENDER_SIZE:
        raise SystemExit(f'The scene caps the offscreen buffer at {MAX_RENDER_SIZE} px.')

    limb = parse_missing_limb(args.missing_limb)
    kwargs = dict(starting_position=args.posture, isr=False, touch_params=None, done_active=False)
    if limb is not None:
        kwargs.update(missing_limb=limb, missing_limb_mode='cut')
    env = gym.make('MIMoRollOver-v0', **kwargs).unwrapped
    env.reset(seed=args.seed)

    renderer = mujoco.Renderer(env.model, height=args.size, width=args.size)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.fixedcamid = -1
    cam.azimuth = args.azimuth
    cam.elevation = args.elevation
    cam.distance = args.distance * env.model.stat.extent

    os.makedirs(args.out_dir, exist_ok=True)
    tag = (limb or 'intact').replace('+', '_')
    for degrees in (float(a) for a in args.angles.split(',')):
        impose_roll(env, degrees)
        side = side_label(env)
        # Aim at MIMo only after he is placed, so he is centred in every pose.
        positions = env.data.geom_xpos[env.model.geom_bodyid != 0]
        cam.lookat[:] = (positions.min(axis=0) + positions.max(axis=0)) / 2.0
        rgb, rgba = render_pair(env, renderer, cam)
        rho = float(env.get_achieved_goal_cos_mean()[0])
        base = f'{args.posture}_{tag}_{abs(degrees):.0f}deg_{side}'
        if args.label:
            base += f'_{args.label}'
        Image.fromarray(rgba).save(os.path.join(args.out_dir, f'{base}.png'))
        Image.fromarray(rgb).save(os.path.join(args.out_dir, f'{base}_floor.png'))
        print(f'{degrees:+6.1f} deg -> {side:5} side down, rho {rho:.3f}, '
              f'{is_share(rgba):.1f} % MIMo -> {base}.png')
    env.close()


def is_share(rgba):
    return (rgba[..., 3] > 0).mean() * 100.0


if __name__ == '__main__':
    main()
