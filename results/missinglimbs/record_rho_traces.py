"""Record rho(t) for every seed of one experiment, under the eval_rollover protocol.

Why: the prone right-arm condition splits 8/8 into policies that roll towards the missing
arm (35.8 steps to the goal) and over the intact one (92.4 steps). A factor of 2.6 in
duration has to show up somewhere in the trajectory. The prediction is a plateau in the
slow group at the roll angle where the shoulder has to pass over the arm, and the same
plateau in *both* directions of the intact baseline.

One env for the whole experiment (3.6 GB each, so never two), textures stripped because
nothing renders here -- the compiled physics is bit-identical (embodiment_check.py
test_strip_textures). Episode seeds are 1000 + i, as in eval_rollover.evaluate, so these
trajectories belong to the episodes the reported numbers were computed from.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser('~/MIMo'))

import gymnasium as gym
import mimoEnv  # noqa: F401  (registers MIMoRollOver-v0)
from mimoEnv.eval_rollover import (ROLL_THRESHOLD, SIDE_LYING_THRESHOLD, LATERALITY_BODIES,
                                   env_kwargs, load_run_config, load_policy,
                                   starting_position_from_path)


def record_run(model_path, env, episodes, episode_steps, seed0=1000):
    """One run's rho(t), one row per episode, plus the direction and the step of first success."""
    config = load_run_config(model_path)
    model = load_policy(model_path, config.get('algorithm', 'PPO'), env)
    rho = np.full((episodes, episode_steps + 1), np.nan, dtype=np.float32)
    rho_hip = np.full_like(rho, np.nan)
    rho_chest = np.full_like(rho, np.nan)
    directions, first_success = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed0 + episode)
        # Index 0 is the state after the reset, i.e. before the first action.
        rho[episode, 0] = env.get_achieved_goal_cos_mean()[0]
        rho_hip[episode, 0] = env.get_relative_normalized_rotation('hip')
        rho_chest[episode, 0] = env.get_relative_normalized_rotation('chest')
        best = float(rho[episode, 0])
        hit, left_up, done = None, None, False
        step = 0
        while not done and step < episode_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            step += 1
            rho[episode, step] = env.get_achieved_goal_cos_mean()[0]
            rho_hip[episode, step] = env.get_relative_normalized_rotation('hip')
            rho_chest[episode, step] = env.get_relative_normalized_rotation('chest')
            best = max(best, float(rho[episode, step]))
            if hit is None and best >= ROLL_THRESHOLD:
                hit = step
            if left_up is None and best >= SIDE_LYING_THRESHOLD:
                left_up = np.mean([env.data.body(body).xmat.reshape(3, 3)[2, 1]
                                   for body in LATERALITY_BODIES])
            done = terminated or truncated
        first_success.append(hit if hit is not None else -1)
        # His left side going down is what "rolled left" means, so the sign is inverted.
        directions.append(('left' if left_up < 0 else 'right') if best >= ROLL_THRESHOLD else 'none')
    del model
    return dict(rho=rho, rho_hip=rho_hip, rho_chest=rho_chest,
                direction=np.array(directions), first_success=np.array(first_success))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--group', required=True,
                        help="Run prefix without the '_run_<n>' suffix.")
    parser.add_argument('--runs', default=None,
                        help="Comma separated run indices; default is every run of the group.")
    parser.add_argument('--episodes', type=int, default=10,
                        help="Episodes per run (eval_rollover reports 40; 10 is enough for a trace).")
    parser.add_argument('--episode_steps', type=int, default=500,
                        help="Episode horizon in steps.")
    parser.add_argument('--checkpoint', default='model_1.zip',
                        help="Checkpoint file name inside each run directory.")
    parser.add_argument('--out', required=True, help="Output .npz path.")
    args = parser.parse_args()

    run_dirs = sorted(glob.glob(f'{args.group}_run_*'),
                      key=lambda p: int(p.rsplit('_run_', 1)[1]))
    if args.runs is not None:
        wanted = {int(i) for i in args.runs.split(',')}
        run_dirs = [d for d in run_dirs if int(d.rsplit('_run_', 1)[1]) in wanted]
    if not run_dirs:
        raise SystemExit(f'No run directories for {args.group}')

    first_model = os.path.join(run_dirs[0], args.checkpoint)
    config = load_run_config(first_model)
    start = starting_position_from_path(first_model)
    kwargs = env_kwargs(config, start, 0.95)
    # Nothing renders here, so drop the 1.02 GB of texture (bit-identical physics).
    kwargs.pop('render_mode', None)
    kwargs['strip_textures'] = True
    print(f'{len(run_dirs)} runs, {start}, missing_limb={config.get("missing_limb")}', flush=True)
    env = gym.make('MIMoRollOver-v0', **kwargs).unwrapped

    out = {}
    for run_dir in run_dirs:
        index = int(run_dir.rsplit('_run_', 1)[1])
        model_path = os.path.join(run_dir, args.checkpoint)
        if not os.path.exists(model_path):
            print(f'run {index}: no {args.checkpoint}, skipped', flush=True)
            continue
        result = record_run(model_path, env, args.episodes, args.episode_steps)
        for key, value in result.items():
            out[f'run{index}_{key}'] = value
        hit = result['first_success']
        finished = hit[hit > 0]
        print(f'run {index:2d}: {result["direction"][0]:5} '
              f'steps {finished.mean() if len(finished) else float("nan"):6.1f} '
              f'({len(finished)}/{args.episodes} rolled)', flush=True)
    env.close()

    out['meta'] = json.dumps(dict(group=args.group, episodes=args.episodes,
                                  episode_steps=args.episode_steps,
                                  checkpoint=args.checkpoint, starting_position=start,
                                  missing_limb=config.get('missing_limb')))
    np.savez_compressed(args.out, **out)
    print(f'wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
