"""
31.10.2026 Does the roll of a 9-month-old still work in a body that is younger, weaker, or both?

run_policy.py asked whether a learned roll can be played back as a fixed action sequence on
OTHER START STATES. This script asks the same question for OTHER BODIES: the hybrids of the
DCEE grid, i.e. the strength (physiological age) of a 1- or 3-month-old combined with the body
(morphological age) of a 1-, 3-, 6- or 9-month-old.

Run it from the MIMo folder, after run_policy.py has written the age-9 recording:

    MUJOCO_GL=osmesa python results/openloop_study/run_hybrid.py \
        --model     models/roll_over/.../model_1.zip \
        --recording results/openloop_study/data/supine/run_0.npz \
        --out       results/openloop_study/data/hybrid/supine/run_0.npz

01.11.2026 Extended to the full DCEE grid (physio and morph 1/3/6/9, 16 bodies). If --out
already exists, only the bodies missing from it are run and the rest is kept, so the first
eight hybrids do not have to be repeated.

For every body (physio, morph) it does two things:

  POLICY  the network rolls on the hybrid body from the 10 start states. It sees the new body
          through its observation and can react to it (closed loop).
  REPLAY  the 10 action sequences the network produced on the AGE-9 body (the recording of
          run_policy.py, part 1) are played back on the hybrid body, all 10 x 10 combinations
          of recorded sequence i and start state j. The network is not used (open loop).

The age-9 body itself (physio 9, morph 9) is run too, as a check: there the policy and the
diagonal of the replay matrix must reproduce the recording exactly, because the simulation is
deterministic. The script prints whether they do.

Start state j comes from seed 1000 + j on every body, i.e. the same random joint offsets, but
on a body of a different size the resulting start posture is of course not the same one.

The plots are made in openloop_study.ipynb (section 5).
"""

import argparse
import os
import sys

import numpy as np
import gymnasium as gym

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_policy import run_episode, FIRST_SEED, ROLLED, N_STEPS, MIMO_FOLDER  # noqa: E402

sys.path.insert(0, MIMO_FOLDER)
import mimoEnv  # noqa: F401,E402  (registers the MIMo environments with gymnasium)
from mimoEnv.eval_rollover import (env_kwargs, load_policy, load_run_config,  # noqa: E402
                                   starting_position_from_path)

PHYSIO_AGES = [1, 3, 6, 9]     # strength
MORPH_AGES = [1, 3, 6, 9]      # body

# Everything stored per body; in the result file each has the body as its first axis.
PER_BODY = ["policy_rho_max", "policy_rolled_at_step", "policy_side", "policy_actions",
            "replay_matrix", "replay_rolled_at_step", "replay_side"]


def bodies():
    """ The (physio, morph) pairs to run: the whole DCEE grid, the age-9 body included. """
    return [(p, m) for p in PHYSIO_AGES for m in MORPH_AGES]


def load_existing(path):
    """ {(physio, morph): {key: value}} of a result file written before, {} if there is none. """
    if not os.path.exists(path):
        return {}
    old = np.load(path)
    return {(float(p), float(m)): {k: old[k][b] for k in PER_BODY}
            for b, (p, m) in enumerate(zip(old["physio"], old["morph"]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model_1.zip")
    parser.add_argument("--recording", required=True, help="The run_policy.py result of this model (.npz)")
    parser.add_argument("--out", required=True, help="Result file (.npz)")
    parser.add_argument("--starts", type=int, default=None, help="Make this smaller only for a quick test")
    args = parser.parse_args()

    recording = np.load(args.recording)
    if os.path.abspath(str(recording["model"])) != os.path.abspath(args.model):
        raise SystemExit(f"{args.recording} was recorded from {recording['model']}, not from {args.model}")
    sequences = recording["actions"].astype(float)          # (start, step, actuator), age-9 body
    n = len(sequences) if args.starts is None else args.starts
    seeds = [FIRST_SEED + j for j in range(n)]
    assert sequences.shape[1] == N_STEPS

    # --- Load the environment and the policy exactly like run_policy.py does. ---
    config = load_run_config(args.model)
    posture = starting_position_from_path(args.model)
    kwargs = env_kwargs(config, posture, ROLLED)
    kwargs["strip_textures"] = True                           # saves 2 GB of RAM, does not change the physics
    env = gym.make("MIMoRollOver-v0", **kwargs).unwrapped
    model = load_policy(args.model, config.get("algorithm", "PPO"), env)
    print(f"{args.model}\n  trained at physio {config.get('physio_age')} / morph {config.get('morph_age')}, "
          f"{posture}, rolls {'left' if recording['rolls_left'] else 'right'}", flush=True)

    def policy(t, obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    def replay(sequence):
        return lambda t, obs: sequence[t]

    pairs = bodies()
    done = load_existing(args.out)
    done = {body: cell for body, cell in done.items() if cell["policy_rho_max"].shape[0] == n}
    if done:
        print(f"  {len(done)} bodies already in {args.out}, kept", flush=True)
    other = ~np.eye(n, dtype=bool)

    for physio, morph in pairs:
        if (physio, morph) in done:
            continue
        env.set_embodiment(morph, physio)
        cell = dict(policy_rho_max=np.zeros(n),
                    policy_rolled_at_step=np.zeros(n, dtype=int),
                    policy_side=np.full(n, "none", dtype="<U5"),
                    policy_actions=np.zeros((n, N_STEPS, sequences.shape[2]), dtype=np.float32),
                    replay_matrix=np.zeros((n, n)),      # [recorded sequence i, start j]
                    replay_rolled_at_step=np.zeros((n, n), dtype=int),
                    replay_side=np.full((n, n), "none", dtype="<U5"))

        for j in range(n):
            e = run_episode(env, seeds[j], policy, stop_at_roll=False)
            cell["policy_rho_max"][j] = e["rho_max"]
            cell["policy_rolled_at_step"][j] = e["rolled_at_step"]
            cell["policy_side"][j] = e["side"]
            cell["policy_actions"][j] = e["actions"]

        for i in range(n):
            for j in range(n):
                e = run_episode(env, seeds[j], replay(sequences[i]))
                cell["replay_matrix"][i, j] = e["rho_max"]
                cell["replay_rolled_at_step"][i, j] = e["rolled_at_step"]
                cell["replay_side"][i, j] = e["side"]

        m = cell["replay_matrix"] >= ROLLED
        print(f"  physio {physio} / morph {morph}:  policy {100 * np.mean(cell['policy_rho_max'] >= ROLLED):5.1f} %   "
              f"replay own start {100 * np.mean(np.diag(m)):5.1f} %   other start {100 * np.mean(m[other]):5.1f} %",
              flush=True)
        done[(physio, morph)] = cell

    # The check: on the age-9 body everything must come out identical to the recording.
    cell = done[(9, 9)]
    same_policy = np.array_equal(cell["policy_rho_max"], recording["rho_max"][:n])
    same_actions = np.array_equal(cell["policy_actions"], recording["actions"][:n])
    same_replay = np.array_equal(cell["replay_matrix"], recording["replay_matrix"][:n, :n])
    print(f"  check against the recording: policy rho_max {'identical' if same_policy else 'DIFFERENT'}, "
          f"actions {'identical' if same_actions else 'DIFFERENT'}, "
          f"replay matrix {'identical' if same_replay else 'DIFFERENT'}", flush=True)

    out = dict(physio=np.array([p for p, _ in pairs], dtype=float),
               morph=np.array([m for _, m in pairs], dtype=float),
               check_identical=np.array(same_policy and same_actions and same_replay))
    for key in PER_BODY:
        out[key] = np.stack([done[body][key] for body in pairs])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, model=args.model, recording=args.recording, posture=posture,
                        rolls_left=recording["rolls_left"], **out)
    print(f"saved: {args.out}")
    env.close()


if __name__ == "__main__":
    main()
