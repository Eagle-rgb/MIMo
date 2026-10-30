"""Does MIMo complete a 75 deg roll on his own, with no policy, per limb configuration?

The question behind it: when a trained seed always rolls to the same side, is that the body or
the policy? Impose a roll of +-angle about MIMo's longitudinal axis from the starting pose,
place him on the floor, and let him settle for 400 steps under a neutral action. If one branch
finishes the roll and the other falls back, the mechanics are asymmetric and the preference
needs no learning.

Three things this does differently from the first version of the probe (png/missing_limbs/probes):

* **Both postures.** 'euler[1]' is -pi/2 supine and +pi/2 prone, exactly as 'get_starting_quat'
  builds it, so the imposed roll is about the same body axis the environment's own ISR uses.
* **The side is measured, not read off the sign of the angle.** The two postures compose the
  roll about a body axis that has been turned by +-90 deg, so the same '+75' is not the same
  side in both. The label comes from 'mean(xmat[2, 1])' over hip and chest -- the repo's own
  rule in 'eval_rollover.LATERALITY_BODIES' -- evaluated right after the imposition.
* **rho_final is the answer, rho_max only context.** A body that swings up and falls back has
  not rolled; the first version's rho_max read 0.413 for the intact body at 75 deg, which is
  pure overshoot against a rho_final of 0.002.

'mju_euler2Quat(..., "xyz")' is intrinsic. scipy's lowercase "xyz" is extrinsic, composes the
roll the other way and leaves MIMo in the starting posture at every angle.

One env per process (~1.8 GB RSS with the textures stripped, and nothing here renders).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser('~/MIMo'))

import mujoco
import gymnasium as gym
import mimoEnv  # noqa: F401  (registers MIMoRollOver-v0)
from mimoEnv.envs.roll_over import FLOOR_CLEARANCE, parse_missing_limb
from mimoEnv.eval_rollover import LATERALITY_BODIES, ROLL_THRESHOLD, SIDE_LYING_THRESHOLD
from mimoEnv.utils import get_minimal_z_coordinate


def side_label(env):
    """'left' or 'right': which side is down, by the rule eval_rollover scores laterality with."""
    left_up = np.mean([env.data.body(body).xmat.reshape(3, 3)[2, 1] for body in LATERALITY_BODIES])
    # His left side going down is what "rolled left" means, so the sign is inverted here.
    return 'left' if left_up < 0 else 'right', float(left_up)


def impose_roll(env, degrees):
    """Re-place MIMo in his starting posture but rolled by 'degrees', resting on the floor, at rest.

    No drop: he is lowered to FLOOR_CLEARANCE, so no landing energy enters the result. That is
    the whole point -- the passive free rolls documented in CLAUDE.md were measured with a drop.
    """
    qpos = env.data.qpos.copy()
    pitch = np.pi / 2.0 if env.starting_position == 'prone' else -np.pi / 2.0
    euler = np.array([np.deg2rad(degrees), pitch, 0.0])
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, euler, 'xyz')
    qpos[3:7] = quat
    env.data.qpos[:] = qpos
    mujoco.mj_forward(env.model, env.data)
    env.data.qpos[2] += FLOOR_CLEARANCE - get_minimal_z_coordinate(env.model, env.data)
    env.set_state(env.data.qpos, np.zeros(env.data.qvel.shape))


def trial(env, neutral, degrees, seed, settle):
    """One imposed roll, settled under a neutral action. Returns what it reached and where."""
    env.reset(seed=seed)
    impose_roll(env, degrees)
    imposed_side, left_up = side_label(env)
    rho_start = float(env.get_achieved_goal_cos_mean()[0])
    rho_max = rho_start
    for _ in range(settle):
        env.step(neutral)
        rho_max = max(rho_max, float(env.get_achieved_goal_cos_mean()[0]))
    rho_final = float(env.get_achieved_goal_cos_mean()[0])
    final_side, _ = side_label(env)
    return dict(degrees=degrees, seed=seed, imposed_side=imposed_side, left_up=left_up,
                rho_start=rho_start, rho_max=rho_max, rho_final=rho_final,
                final_side=final_side)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--missing_limb', default=None, metavar='LIMB[+LIMB...]',
                        help="Limbs to remove, e.g. 'right_arm+left_leg'; omit for the intact body.")
    parser.add_argument('--posture', required=True, choices=('prone', 'supine'),
                        help="Starting posture the roll is imposed from.")
    parser.add_argument('--angle', type=float, default=75.0,
                        help="Imposed roll in degrees; both signs are run.")
    parser.add_argument('--seeds', type=int, default=5, help="Reset seeds per sign.")
    parser.add_argument('--settle', type=int, default=400,
                        help="Neutral-action steps after the imposition.")
    parser.add_argument('--json', default=None, help="Write the trials to this path.")
    args = parser.parse_args()

    limb = parse_missing_limb(args.missing_limb)
    kwargs = dict(starting_position=args.posture, isr=False, touch_params=None,
                  done_active=False, strip_textures=True)
    if limb is not None:
        kwargs.update(missing_limb=limb, missing_limb_mode='cut')
    env = gym.make('MIMoRollOver-v0', **kwargs).unwrapped
    neutral = env.actuation_model.neutral_action()

    trials = [trial(env, neutral, sign * args.angle, seed, args.settle)
              for sign in (+1, -1) for seed in range(args.seeds)]
    env.close()

    label = limb or 'intact'
    print(f'{label} / {args.posture} / {args.angle:.0f} deg')
    for side in ('left', 'right'):
        rows = [t for t in trials if t['imposed_side'] == side]
        if not rows:
            continue
        final = np.array([t['rho_final'] for t in rows])
        peak = np.array([t['rho_max'] for t in rows])
        rolled = int((final >= ROLL_THRESHOLD).sum())
        held = int((final >= SIDE_LYING_THRESHOLD).sum())
        print(f'  tipped {side:5}  rho_final {final.mean():.3f} +- {final.std():.3f}   '
              f'rho_max {peak.mean():.3f}   completed {rolled}/{len(rows)}   '
              f'past side lying {held}/{len(rows)}')

    if args.json:
        with open(args.json, 'w') as handle:
            json.dump(dict(missing_limb=limb, posture=args.posture, angle=args.angle,
                           seeds=args.seeds, settle=args.settle, trials=trials), handle, indent=1)
        print(f'wrote {args.json}')


if __name__ == '__main__':
    main()
