"""Film the tipping probe: the same imposed roll to the left and to the right, side by side.

This is 'tipping_probe_all.py' with a camera attached -- same imposition (the starting
quaternion with euler[0] set to the angle, lowered to FLOOR_CLEARANCE, at rest, no drop), same
neutral action, same horizon -- so what the video shows is literally what the probe scores, not
a re-staging of it.

Both branches are filmed with **one static camera** at the same pose, which is what makes the
two panels comparable: a camera that followed MIMo would hide that one branch travels and the
other does not. Step counter and the live rho are burned in, as 'eval_noise_baseline.py' does
for its rendered episodes, because a roll angle is guesswork off a still frame.

Writes one PNG sequence per branch plus the combined H.264 video. cv2's 'mp4v' is MPEG-4
Part 2 and no browser plays it, so the encode goes through ffmpeg's libx264 directly.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser('~/MIMo'))

import mujoco
import gymnasium as gym
from PIL import Image, ImageDraw, ImageFont
import matplotlib
import mimoEnv  # noqa: F401  (registers MIMoRollOver-v0)
from mimoEnv.envs.roll_over import FLOOR_CLEARANCE, parse_missing_limb
from mimoEnv.eval_rollover import LATERALITY_BODIES, ROLL_THRESHOLD
from mimoEnv.utils import get_minimal_z_coordinate

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')


def load_font(size):
    return ImageFont.truetype(os.path.join(FONT_DIR, 'DejaVuSans.ttf'), size)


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


def mimo_centre(env):
    positions = env.data.geom_xpos[env.model.geom_bodyid != 0]
    return (positions.min(axis=0) + positions.max(axis=0)) / 2.0


def film_branch(env, renderer, cam, neutral, degrees, steps, out_dir, title_font, text_font):
    """Impose the roll, settle under a neutral action, write one PNG per step. Returns rho."""
    os.makedirs(out_dir, exist_ok=True)
    env.reset(seed=0)
    impose_roll(env, degrees)
    side = side_label(env)
    rho_trace = []
    for step in range(steps + 1):
        rho = float(env.get_achieved_goal_cos_mean()[0])
        rho_trace.append(rho)
        renderer.update_scene(env.data, camera=cam)
        frame = Image.fromarray(renderer.render().copy())
        draw = ImageDraw.Draw(frame)
        draw.text((12, 8), f'tipped {side}', font=title_font, fill=(255, 255, 255))
        draw.text((12, 8 + title_font.size + 6),
                  f'step {step:3d}   rho {rho:.3f}', font=text_font, fill=(235, 235, 235))
        frame.save(os.path.join(out_dir, f'{step:04d}.png'))
        if step < steps:
            env.step(neutral)
    return side, np.array(rho_trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--missing_limb', default='right_arm', metavar='LIMB[+LIMB...]',
                        help="Limbs to remove; omit the flag's value for the intact body.")
    parser.add_argument('--posture', default='supine', choices=('prone', 'supine'),
                        help="Starting posture the roll is imposed from.")
    parser.add_argument('--angle', type=float, default=75.0, help="Imposed roll in degrees.")
    parser.add_argument('--steps', type=int, default=400,
                        help="Neutral-action steps after the imposition, as in the probe.")
    parser.add_argument('--fps', type=float, default=40.0,
                        help="Playback rate. One step is 10 ms, so 100 is real time.")
    parser.add_argument('--size', type=int, default=480, help="Panel edge length in pixels.")
    parser.add_argument('--azimuth', type=float, default=215.0, help="Camera azimuth.")
    parser.add_argument('--elevation', type=float, default=-18.0, help="Camera elevation.")
    parser.add_argument('--distance', type=float, default=1.45,
                        help="Camera distance as a multiple of model.stat.extent.")
    parser.add_argument('--frame_dir', required=True, help="Scratch directory for the PNGs.")
    parser.add_argument('--out', required=True, help="Output .mp4 path.")
    args = parser.parse_args()

    limb = parse_missing_limb(args.missing_limb)
    kwargs = dict(starting_position=args.posture, isr=False, touch_params=None, done_active=False)
    if limb is not None:
        kwargs.update(missing_limb=limb, missing_limb_mode='cut')
    env = gym.make('MIMoRollOver-v0', **kwargs).unwrapped
    neutral = env.actuation_model.neutral_action()

    renderer = mujoco.Renderer(env.model, height=args.size, width=args.size)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.fixedcamid = -1
    cam.azimuth = args.azimuth
    cam.elevation = args.elevation
    cam.distance = args.distance * env.model.stat.extent
    # Aimed once, at where MIMo lies in the starting posture, and then left alone: a static
    # camera is what lets the two panels be compared, and it shows how far he travels.
    env.reset(seed=0)
    cam.lookat[:] = mimo_centre(env)

    title_font, text_font = load_font(max(16, args.size // 22)), load_font(max(13, args.size // 28))
    panels = {}
    for sign in (-1, +1):
        out_dir = os.path.join(args.frame_dir, 'neg' if sign < 0 else 'pos')
        side, trace = film_branch(env, renderer, cam, neutral, sign * args.angle,
                                  args.steps, out_dir, title_font, text_font)
        panels[side] = (out_dir, trace)
        print(f'{sign * args.angle:+6.1f} deg -> tipped {side:5}: rho start {trace[0]:.3f}, '
              f'max {trace.max():.3f}, final {trace[-1]:.3f}, '
              f'{"completed" if trace[-1] >= ROLL_THRESHOLD else "fell back"}')
    env.close()

    # Left panel on the left, so the picture reads the way the table does.
    left_dir, right_dir = panels['left'][0], panels['right'][0]
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error',
                    '-framerate', str(args.fps), '-i', os.path.join(left_dir, '%04d.png'),
                    '-framerate', str(args.fps), '-i', os.path.join(right_dir, '%04d.png'),
                    '-filter_complex', 'hstack=inputs=2',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '20',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', args.out], check=True)
    shutil.rmtree(args.frame_dir, ignore_errors=True)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
