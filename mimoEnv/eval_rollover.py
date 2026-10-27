""" Evaluate a saved roll-over policy under the protocol agreed for the HER experiments.

    MUJOCO_GL=osmesa python mimoEnv/eval_rollover.py --model=<path/to/model_1.zip> [--episodes=50]

or, for a whole training batch at once -- every '<save_path>_run_<i>' directory, one row each:

    MUJOCO_GL=osmesa python mimoEnv/eval_rollover.py \
        --group=models/roll_over/<yy-mm-dd>/<posture>/<yy-mm-dd>_<posture>_<name> \
        [--episodes=40] [--csv=<name>_test_success_rate.csv]

The protocol, and why each rule is there:

* **ISR off.** Initial state randomisation draws the starting roll from Beta(1, 3), so some
  episodes begin nearly rolled. Training logs of rho_max around 0.94 were pure ISR artefacts;
  without ISR the same policies read 0.26-0.36. Always evaluate with it off.
* **Goal pinned to 0.95.** Runs trained with --goal_low/--goal_high sample easy targets during
  training. Scoring against those would report a healthy success rate at zero real rolls.
* **Success measured as rho >= 0.95, aggregated per episode**, not read off 'terminated'. With
  --no_done_active nothing terminates at all, so 'terminated' would read a constant 0%.
* **Deterministic actions**, since the stochastic policy is a training device.

Reads the run's own data.yml so the evaluation environment matches how the model was trained.

The floor is read from the run's data.yml like everything else, and printed in the header
because it defines the task. Four flags override it: '--floor_softness',
'--floor_friction' and '--floor_solimp_width' evaluate on a surface the run never trained on
(the zero-shot direction -- how much does a compliant floor cost a rigid-floor policy), and
'--rigid_floor' is the inverse for scoring a compliant-floor run on the default surface.
'--floor_softness_sweep' does a whole range in one invocation, rebuilding the env per row.

'--seatback_angle'/'--base_angle' put the policy into the inclined device of Siegel et al. (2024)
('mimoEnv/siegel_device.py'), and '--siegel_sweep' runs the paper's four configurations in one
invocation, for one --model or a whole --group.

Group mode adds two rules on top:

* **The last checkpoint, not the best one.** 'model_best.zip' is the EvalCallback's pick under
  its own protocol, so a table of best checkpoints measures the checkpoint selection as much as
  the runs. --checkpoint=best is available when that is what you want.
* **A run counts as successful when it rolls in more than 75 % of its episodes** (40 by default),
  the convention used throughout the thesis. --success_threshold moves the line; the printed
  summary also carries the >90 % / <10 % banding that results/success_after_training_plot.py
  draws, and --csv writes the file that script reads.
"""
import argparse
import json
import os
import re

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import gymnasium as gym
import yaml

import mimoEnv  # noqa: F401  (registers MIMoRollOver-v0)
from mimoEnv.envs.roll_over import (AGES, LIMBS, LIMB_GROUPS, MISSING_LIMB_MODES,
                                    check_age, parse_missing_limb)

SIDE_LYING_THRESHOLD = 0.5
ROLL_THRESHOLD = 0.95
# The desired_goal a run trained with --goal_tolerance was conditioned on. Not a threshold:
# scoring stays 'rho_max >= ROLL_THRESHOLD' for every run, which is what keeps the numbers
# comparable across the two success rules.
FULL_ROLL_GOAL = 1.0
# Horizon registered for MIMoRollOver-v0 in mimoEnv/__init__.py. Runs trained with
# --episode_steps record their own in data.yml and are evaluated at that length instead:
# a policy that needs 300 steps to roll fails every episode if scored over 200.
DEFAULT_EPISODE_STEPS = 500


# 08.09.2026 Laterality: which side MIMo rolled over, and which end of the trunk led.
#
# Left is +y in *both* postures: 'get_starting_quat' rotates by +-90 deg about the global y axis,
# so prone and supine differ by a head-over-heels flip, not by a log roll. Measured at both reset
# poses, KOBAYASHI_LAnkle sits at y = +0.048 and KOBAYASHI_RAnkle at y = -0.048.
#
# rho cannot carry the direction. It is built from R[2, 0], the cosine between a body's local x
# axis and global z, and a cosine has no sign: rolled 90 deg left and 90 deg right both read 0.
# Under the mirror y -> -y, R[2, 0] is invariant and R[2, 1] -- the local y axis (his left) against
# global z -- flips. So rho is the symmetric half of the orientation and R[2, 1] the antisymmetric
# half; logging rho_hip and rho_chest gives the same direction-blind quantity twice. Measured on a
# left-rolling and a right-rolling seed, the rho traces are near-identical (0.15/0.35/0.61 against
# 0.13/0.38/0.63) while R[2, 1] mirrors cleanly (+0.44/+0.91/+0.92 against -0.35/-0.82/-0.95).
#
# Read at the first side-lying crossing, where |R[2, 1]| is near 1 and the sign is unambiguous.
# Not at the end of the episode: MIMo overshoots past 180 deg (measured 214-271 deg) and rocks
# back, so late samples pass through the second side lying and invert.
#
# The older heuristic -- the y displacement of KOBAYASHI_Torso between reset and the final step --
# agrees on all 24 rolls measured here, but it is an indirect proxy: it assumes he rolls rather
# than slides, and the site sits 5.2 cm in front of the upper_body origin, so the offset alone
# sweeps +-4.9 cm through y with *opposite* sign in the two postures. That is 15-25 % of the
# 20-35 cm the root travels, so it does not flip a decisive roll but biases a marginal one.
LATERALITY_BODIES = ('hip', 'chest')


def load_run_config(model_path):
    """Read the data.yml that sits next to a saved model, if there is one."""
    config_path = os.path.join(os.path.dirname(model_path), 'data.yml')
    if not os.path.exists(config_path):
        print(f"Warning! No data.yml next to {model_path}; falling back to defaults.")
        return {}
    with open(config_path) as handle:
        return yaml.safe_load(handle) or {}


def env_kwargs(config, starting_position, goal):
    """The gym.make kwargs for one run's evaluation environment.

    Split out of build_env so that group mode can compare two runs' environments without
    constructing them: one MIMo env is ~3.6 GB RSS, so the group loop keeps a single env alive
    and rebuilds it only when this dict actually changes.
    """
    proprio = config.get('proprio_params')
    kwargs = dict(
        starting_position=starting_position,
        pbrs=config.get('pbrs', False),
        pbrs_w=config.get('pbrs_w', 100),
        pen_factor=config.get('pen_factor', 0.02),
        pen_metabolic=config.get('pen_metabolic', False),
        nopen=config.get('nopen', False),
        sparse_reward=config.get('sparse_reward', False),
        # 26.08.2026 The goal function fixes the width of the goal space, so a run trained with
        # 'gravity' cannot even be loaded against a 'cos' env. Absent from every data.yml written
        # between 26.08.2026 and the readd, where it correctly reads as 'cos'.
        goal_function=config.get('goal_achievement_function', 'cos'),
        gravity_goal_eps=config.get('gravity_goal_eps',
                                    config.get('intrinsic_goal_eps', 0.15)),
        gravity_reference_samples=config.get('gravity_reference_samples',
                                             config.get('intrinsic_reference_samples', 20)),
        # 25.08.2026 Band instead of threshold, if the run was trained that way. Absent from
        # every data.yml written before that date, where it correctly reads as None.
        goal_tolerance=config.get('goal_tolerance'),
        achieved_goal_in_observation=config.get('achieved_goal_in_observation', False),
        age_physio=config.get('physio_age', 9),
        age_morph=config.get('morph_age', 9),
        # 02.09.2026 The floor is part of the task. Absent from every data.yml written before
        # this date, where None correctly reproduces the rigid floor those runs trained on.
        floor_softness=config.get('floor_softness'),
        floor_friction=config.get('floor_friction'),
        floor_solimp_width=config.get('floor_solimp_width'),
        # 04.10.2026 Incline of the floor in degrees. Absent from every data.yml written before
        # that date, where 0 is the level floor those runs trained on.
        slope=config.get('slope') or 0.0,
        # 11.10.2026 Start noise in degrees. Absent before that date, where None is 0.01 rad.
        init_noise_deg=config.get('init_noise'),
        # 27.10.2026 Arms along the trunk at reset. Absent before that date, where False is the
        # spread-arm reset every run trained from.
        arms_at_sides=config.get('arms_at_sides') or False,
        # 17.10.2026 Sensorimotor delays in env steps. Absent before that date, where 0 is what
        # every run trained with.
        sensory_delay=config.get('sensory_delay') or 0,
        motor_delay=config.get('motor_delay') or 0,
        # 06.10.2026 The Siegel device. Absent before that date, where None is no device.
        seatback_angle=config.get('seatback_angle'),
        base_angle=config.get('base_angle'),
        freeze_arm=config.get('freeze_arm', False),
        freeze_leg=config.get('freeze_leg', False),
        # 04.09.2026 Missing limb. Absent from every data.yml written before that date and
        # from every run with all limbs, where these defaults are exactly what the environment
        # does anyway.
        missing_limb=config.get('missing_limb'),
        missing_limb_mode=config.get('missing_limb_mode', 'cut'),
        ghost_obs=config.get('ghost_obs', 'rest'),
        # 05.09.2026 'none' makes the cos goal 2-D (rho_hip, rho_chest) instead of a pooled
        # scalar, so a run trained with it cannot even be loaded against the default 'mean' --
        # SB3 rejects the observation space. Absent from every data.yml written before the
        # option existed, where 'mean' correctly reproduces the scalar goal those runs used.
        cos_goal_pool=config.get('cos_goal_pool', 'mean'),
        # 05.09.2026 Legacy default on purpose. The muscle action space changed from [0, 1] to
        # [-1, 1] on that date; SB3 stores the action space inside the checkpoint and refuses to
        # load it against a different one. Every data.yml written before the change lacks the key,
        # and 'unit' is what those models were trained and saved with.
        muscle_action_space=config.get('muscle_action_space', 'unit'),
        ghost_reference_samples=config.get('ghost_reference_samples', 20),
        # Protocol: ISR off, goal pinned to the full roll, episodes never cut short by success
        # so that every episode gets the same number of chances.
        isr=False,
        # Pin the goal: runs trained with --goal_low/--goal_high saw easy targets during
        # training, and scoring against those would report success at zero real rolls.
        goal_low=goal,
        goal_high=goal,
        success_at_side_lying=False,
        done_active=False,
        render_mode='rgb_array',
    )
    # 02.09.2026 The actuation model defines the action space, so a run trained with --use_muscle
    # cannot be loaded against a spring-damper env. Absent from every data.yml written before this
    # date, where False correctly reproduces the spring-damper model those runs trained on.
    if config.get('use_muscle', False):
        from mimoActuation.muscle import MuscleModel
        kwargs['actuation_model'] = MuscleModel
    if config.get('touch', False):
        from mimoEnv.envs.roll_over import TOUCH_PARAMS
        kwargs['touch_params'] = TOUCH_PARAMS
    else:
        kwargs['touch_params'] = None
    if isinstance(proprio, dict):
        kwargs['proprio_params'] = proprio
    return kwargs


def goal_label(config, goal):
    """How to describe the environment's desired_goal in the printed header.

    'goal_low'/'goal_high' pin a scalar for 'cos', but the gravity goal ignores them: its target
    is the reference vector recorded in the opposite posture. Printing "goal=0.95" for such a run
    would name a number the environment never used.
    """
    if config.get('goal_achievement_function', 'cos') == 'gravity':
        return "opposite-posture reference (gravity)"
    return f"{goal:.2f}"


def delay_label(config):
    """', sensory 3 / motor 0 steps delay' for a delayed run, '' otherwise (18.10.2026)."""
    sensory, motor = config.get('sensory_delay') or 0, config.get('motor_delay') or 0
    if not (sensory or motor):
        return ""
    return f", sensory {sensory} / motor {motor} steps delay"


def floor_label(config):
    """How to describe the support surface in the printed header.

    Worth printing on every run, not only overridden ones: a compliant floor changes the task
    (it removes the bounce-assisted rolls a rigid floor grants), so a table of roll rates that
    does not say which floor it was measured on is not comparable to anything.
    """
    softness = config.get('floor_softness')
    friction = config.get('floor_friction')
    width = config.get('floor_solimp_width')
    # 04.10.2026 The incline is part of the surface, so it is named in the same line.
    slope = config.get('slope') or 0.0
    incline = f", slope {slope:+g} deg" if slope else ""
    # 06.10.2026 In the device MIMo does not lie on the floor at all, so that comes first.
    seatback, base = config.get('seatback_angle'), config.get('base_angle')
    if seatback is not None or base is not None:
        return (f"Siegel device, seatback {seatback or 0.0:g} deg / base {base or 0.0:g} deg"
                + incline)
    if softness is None and friction is None and width is None:
        return "rigid (scene default)" + incline
    parts = []
    if softness is not None:
        parts.append(f"solref={softness:g}")
    if width is not None:
        parts.append(f"solimp_width={width:g}")
    if friction is not None:
        parts.append(f"friction={friction:g}")
    return "compliant (" + ", ".join(parts) + ")" + incline


def build_env(config, starting_position, goal):
    return gym.make('MIMoRollOver-v0', **env_kwargs(config, starting_position, goal)).unwrapped


def parse_sweep(spec):
    """Parse '0.25:0.95:0.05' or '0.05,0.5,2.0' into a list of goal values to feed the policy."""
    if ':' in spec:
        low, high, step = (float(part) for part in spec.split(':'))
        if step <= 0:
            raise ValueError("Sweep step must be positive.")
        # +step/2 so the upper end is included despite floating point.
        return [round(v, 6) for v in np.arange(low, high + step / 2, step)]
    return [float(part) for part in spec.split(',')]


def load_policy(model_path, algorithm, env):
    """Load a saved policy for evaluation only.

    The env has to be passed: SB3 asserts on it for anything saved with a HerReplayBuffer
    ("You must pass an environment when using `HerReplayBuffer`"), because the buffer needs
    env.compute_reward to relabel. We never train here, so the buffer is shrunk to a single
    transition rather than reallocating the training-sized one.
    """
    import stable_baselines3 as sb3
    cls = getattr(sb3, algorithm)
    return cls.load(model_path, env=env, custom_objects={'buffer_size': 1, 'learning_starts': 0})


def evaluate(model, env, episodes, seed0=1000, policy_goal=None,
             episode_steps=DEFAULT_EPISODE_STEPS):
    """Roll out the policy and measure rho_max, the highest rotation reached in the episode.

    'policy_goal' lies to the policy: the environment keeps its own desired_goal for reward and
    success, but the observation handed to 'model.predict' carries this value instead. Since the
    input is then constant, the resulting behaviour cannot depend on what was actually asked for
    -- it is a goal-agnostic policy built from the goal-conditioned one, without retraining.

    Only 'desired_goal' is replaced. 'achieved_goal' and every sensor reading stay real, and
    rho_max is measured from the simulation, so the score is honest even though the input is not.

    'episode_steps' is the horizon. build_env returns the unwrapped environment, so the TimeLimit
    from the registration is gone and this loop is what ends an episode.

    LP 08.09.2026 Now also records the direction of the roll per episode: 'left', 'right', or
    'none' when MIMo never reached the goal. See the comment above LATERALITY_BODIES for why the
    direction is read off R[2, 1] rather than off rho or off the y displacement of
    KOBAYASHI_Torso. We read the direction of rolling when MIMo first reaches side lying. There,
    we take the mean of the upward part of the hip and chest y axis (the axis pointing left/right to
    the saggital x axis).
    """
    rolled, side, rho_max, steps, direction = [], [], [], [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed0 + episode)
        best = float(env.get_achieved_goal_cos_mean()[0])
        step = 0
        first_success = None
        left_up = None
        done = False
        while not done and step < episode_steps:
            if policy_goal is not None:
                obs = dict(obs)
                obs['desired_goal'] = np.full_like(np.asarray(obs['desired_goal'], dtype=np.float64),
                                                  policy_goal)
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            step += 1
            best = max(best, float(env.get_achieved_goal_cos_mean()[0]))
            if first_success is None and best >= ROLL_THRESHOLD:
                first_success = step
            if left_up is None and best >= SIDE_LYING_THRESHOLD:
                left_up = np.mean([env.data.body(body).xmat.reshape(3, 3)[2, 1]
                                   for body in LATERALITY_BODIES])
            done = terminated or truncated
        rolled.append(1.0 if best >= ROLL_THRESHOLD else 0.0)
        side.append(1.0 if best >= SIDE_LYING_THRESHOLD else 0.0)
        rho_max.append(best)
        steps.append(first_success if first_success is not None else np.nan)
        # His left side going down is what "rolled left" means, so the sign is inverted here.
        direction.append(('left' if left_up < 0 else 'right') if best >= ROLL_THRESHOLD else 'none')

    return dict(rolled=np.array(rolled), side=np.array(side),
                rho_max=np.array(rho_max), steps=np.array(steps, dtype=float),
                direction=np.array(direction))


def _row(results, policy_goal=None):
    """One result row, in the same numbers the table prints."""
    finished = results['steps'][~np.isnan(results['steps'])]
    left = int((results['direction'] == 'left').sum())
    right = int((results['direction'] == 'right').sum())
    return {
        'policy_goal': policy_goal,
        'rolled': float(results['rolled'].mean()),
        'side': float(results['side'].mean()),
        'rho_mean': float(results['rho_max'].mean()),
        'rho_min': float(results['rho_max'].min()),
        'rho_max': float(results['rho_max'].max()),
        'steps_mean': float(finished.mean()) if finished.size else None,
        'steps_std': float(finished.std()) if finished.size else None,
        'steps_n': int(finished.size),
        # Over the episodes that rolled: +1 always left, -1 always right, 0 an even split.
        'left': left,
        'right': right,
        'laterality': float((left - right) / (left + right)) if left + right else None,
    }


def write_json(path, payload):
    if not path:
        return
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(payload, fh, indent=2)


def starting_position_from_path(model_path):
    """Recover the starting posture from the save path.

    --roll_over_model_path_auto writes models/roll_over/<date>/<posture>/<date>_<posture>_<name>/,
    so the posture appears both as a directory component and in the run directory's name. Returns
    None when neither is present rather than guessing.
    """
    parts = os.path.abspath(model_path).split(os.sep)
    for part in reversed(parts):
        for posture in ('prone', 'supine'):
            if part == posture or re.search(rf'(^|[_-]){posture}([_-]|$)', part):
                return posture
    return None


def _is_alternating_run(model_path, config):
    """True when this checkpoint came from an alternating-posture run.

    'roll_over_starting_position' is on data.yml's deliberate exclusion list, so as with the two
    fixed postures the save path is the record: --roll_over_model_path_auto writes
    models/roll_over/<date>/alternating/<date>_alternating_<name>/. The config is still consulted
    first in case a future run does store the key.
    """
    if (config or {}).get('roll_over_starting_position') == 'alternating':
        return True
    parts = os.path.abspath(model_path).split(os.sep)
    return any(part == 'alternating' or re.search(r'(^|[_-])alternating([_-]|$)', part)
               for part in parts)


RUN_DIR_RE = re.compile(r'_run_(\d+)$')
# 'model_best.zip' is the EvalCallback's pick and 'model_intermediate_90.zip' the 90%-side-lying
# snapshot. Neither is a checkpoint of the training schedule, so neither counts as "the last one".
CHECKPOINT_RE = re.compile(r'^model_(\d+)\.zip$')
# A model is called successful when it rolls in more than this fraction of the evaluated episodes.
# The standard used throughout the thesis (results/success_after_training_plot.py bands the same
# per-run success rates for its stacked bars).
SUCCESS_THRESHOLD = 0.75


def discover_runs(spec):
    """Expand a group specification into the run directories it names, sorted by run index.

    'spec' may be

    * a run directory itself (it contains model_*.zip)  -- a group of one;
    * a directory holding '<...>_run_<i>' subdirectories -- all of them;
    * a path prefix, i.e. the run directory name without the '_run_<i>' tail, which is what
      --roll_over_model_path_auto builds from --save_model;
    * a shell glob.

    Directories without a usable checkpoint are not filtered here; pick_checkpoint reports them.
    """
    import glob as globlib

    candidates = []
    if os.path.isdir(spec):
        if globlib.glob(os.path.join(spec, 'model_*.zip')):
            return [os.path.abspath(spec)]
        candidates = [d for d in globlib.glob(os.path.join(spec, '*')) if os.path.isdir(d)]
        candidates = [d for d in candidates if RUN_DIR_RE.search(os.path.basename(d))]
    if not candidates:
        candidates = [d for d in globlib.glob(spec) if os.path.isdir(d)]
    if not candidates:
        # Prefix form: 'models/.../26-08-23_supine_td3_her_ep200' -> '..._run_0', '..._run_1', ...
        candidates = [d for d in globlib.glob(spec + '_run_*') if os.path.isdir(d)]

    def sort_key(path):
        # Group first, index second: a directory holding several sweeps stays readable instead of
        # interleaving run_0 of every suffix.
        name = os.path.basename(path)
        match = RUN_DIR_RE.search(name)
        return (name[:match.start()], 0, int(match.group(1))) if match else (name, 1, 0)

    return sorted((os.path.abspath(d) for d in candidates), key=sort_key)


def pick_checkpoint(run_dir, which='last'):
    """The checkpoint of 'run_dir' to evaluate. Returns None when there is none.

    'last' is the highest-numbered model_<n>.zip -- the end of training, deliberately *not*
    model_best.zip: 'best' is scored by the EvalCallback under its own protocol, and comparing
    runs by their best checkpoint measures the checkpoint selection as much as the run.
    """
    if which not in ('last', 'best'):
        path = os.path.join(run_dir, which)
        return path if os.path.exists(path) else None
    if which == 'best':
        path = os.path.join(run_dir, 'model_best.zip')
        return path if os.path.exists(path) else None
    numbered = []
    for name in os.listdir(run_dir):
        match = CHECKPOINT_RE.match(name)
        if match:
            numbered.append((int(match.group(1)), os.path.join(run_dir, name)))
    if not numbered:
        return None
    return max(numbered)[1]


def resolve_run(model_path, args, ages=None):
    """Everything the protocol needs for one model, read from its own data.yml.

    'ages' is an explicit (physio, morph) pair that overrides both the data.yml and the CLI. The
    embodiment grid passes it per cell rather than mutating args, so one parsed argv can drive
    sixteen different embodiments.
    """
    config = load_run_config(model_path)
    # 19.08.2026 'roll_over_starting_position' is deliberately not stored in data.yml (it
    # describes the invocation, not the model), so config.get() here always missed and every
    # prone run was silently evaluated as supine -- 198 checkpoints in models/ are affected.
    # The save path does record the posture, so read it from there before falling back.
    # 16.09.2026 A run trained with '--roll_over_starting_position=alternating' saves under
    # .../alternating/..., where 'starting_position_from_path' matches neither posture and
    # returns None -- so the fallback below would have evaluated it as supine, i.e. as one of
    # the two directions it was trained on, without saying so. Such a run has to be evaluated
    # once per direction, and which one is a decision for the caller, not a default.
    if args.starting_position is None and _is_alternating_run(model_path, config):
        raise SystemExit(
            "This run was trained with --roll_over_starting_position=alternating, so it has no "
            "single evaluation posture. Pass --starting_position=prone or "
            "--starting_position=supine and evaluate it once per direction.")
    start = (args.starting_position
             or config.get('roll_over_starting_position')
             or starting_position_from_path(model_path)
             or 'supine')
    if args.goal is not None:
        goal = args.goal
    elif config.get('side_lying', False):
        goal = SIDE_LYING_THRESHOLD
    elif config.get('goal_tolerance') is not None:
        # Trained with the band criterion, so its full-roll goal is 1.0 rather than 0.95. The
        # policy is conditioned on 'desired_goal'; pinning 0.95 here would feed it a number it
        # never saw. The reported score is unaffected either way -- 'evaluate' measures rho_max
        # off the simulation and never calls 'is_success'.
        goal = FULL_ROLL_GOAL
    else:
        goal = ROLL_THRESHOLD
    # A run trained with --episode_steps is scored over its own horizon, not the default.
    episode_steps = args.episode_steps or config.get('episode_steps') or DEFAULT_EPISODE_STEPS
    # 04.09.2026 '--missing_limb' deliberately overrides the data.yml. That is the zero-shot
    # transfer: evaluate an intact-trained policy (whose data.yml says 'missing_limb: null') on
    # a MIMo with a limb missing. Without the override that case would not be measurable at
    # all, because the protocol otherwise reads everything from the data.yml. It only makes
    # sense with 'ghost' -- a cut body has different spaces and the policy would not load --
    # so the override forces that mode unless one is given explicitly. '--missing_limb=none'
    # conversely forces the intact body for a run trained with a limb missing.
    # 02.09.2026 The floor overrides work the same way and for the same reason: evaluating an
    # intact-floor policy on a compliant floor is the zero-shot transfer the flags exist for, and
    # the protocol otherwise reads everything from the data.yml. '--rigid_floor' is the inverse,
    # for scoring a compliant-floor run on the rigid default.
    # 09.09.2026 '--morph_age'/'--physio_age' override the data.yml for exactly the same reason:
    # evaluating a policy trained at one embodiment on another *is* the cross-embodiment
    # measurement, and the protocol otherwise reads both ages from the run's own config. The ages
    # do not change the observation or action space, so the policy loads unchanged -- which is
    # what makes this zero-shot transfer rather than a different experiment.
    physio_override = ages[0] if ages else args.physio_age
    morph_override = ages[1] if ages else args.morph_age
    age_override = physio_override is not None or morph_override is not None
    # 04.10.2026 '--slope' follows the same pattern: unset keeps the incline the run trained
    # on, a value (0 included) scores the policy on another one. 'getattr' because the other
    # eval_* scripts hand their own namespace in here and do not all define the flag.
    slope_override = getattr(args, 'slope', None)
    floor_override = (args.rigid_floor
                      or args.floor_softness is not None
                      or args.floor_friction is not None
                      or args.floor_solimp_width is not None
                      or slope_override is not None
                      or getattr(args, 'init_noise', None) is not None
                      or getattr(args, 'arms_at_sides', None) is not None
                      or getattr(args, 'sensory_delay', None) is not None
                      or getattr(args, 'motor_delay', None) is not None
                      or getattr(args, 'seatback_angle', None) is not None
                      or getattr(args, 'base_angle', None) is not None)
    if (args.missing_limb is not None or args.ghost_obs is not None
            or floor_override or age_override):
        config = dict(config)
    if physio_override is not None:
        check_age(physio_override, "physio_age")
        config['physio_age'] = physio_override
    if morph_override is not None:
        check_age(morph_override, "morph_age")
        config['morph_age'] = morph_override
    if args.rigid_floor:
        config['floor_softness'] = None
        config['floor_friction'] = None
        config['floor_solimp_width'] = None
    if args.floor_softness is not None:
        config['floor_softness'] = args.floor_softness
    if args.floor_friction is not None:
        config['floor_friction'] = args.floor_friction
    if args.floor_solimp_width is not None:
        config['floor_solimp_width'] = args.floor_solimp_width
    if slope_override is not None:
        config['slope'] = slope_override
    # 11.10.2026 '--init_noise', same pattern: unset keeps the start noise the run trained
    # with, a value scores the policy from more (or less) scattered start postures.
    if getattr(args, 'init_noise', None) is not None:
        config['init_noise'] = args.init_noise
    # 27.10.2026 '--arms_at_sides' / '--no-arms_at_sides', same pattern: unset keeps the start
    # pose the run trained from.
    if getattr(args, 'arms_at_sides', None) is not None:
        config['arms_at_sides'] = args.arms_at_sides
    # 17.10.2026 The delays, same pattern: unset keeps the delays the run trained with, a value
    # (0 included) scores the policy under another one.
    for key in ('sensory_delay', 'motor_delay'):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    # 06.10.2026 The device, same pattern: unset keeps what the run trained in, a value puts
    # the policy into that configuration (a floor-trained run into the device, for instance).
    for key in ('seatback_angle', 'base_angle'):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    if args.missing_limb is not None:
        # Canonicalised here rather than in the constructor so a typo in a '--group' run fails
        # before the first env is built, not after the first checkpoint has been loaded.
        # 'none' parses to None, which is how the intact body is forced.
        config['missing_limb'] = parse_missing_limb(args.missing_limb)
        if config['missing_limb'] is not None:
            config['missing_limb_mode'] = args.missing_limb_mode or 'ghost'
    if args.ghost_obs is not None:
        config['ghost_obs'] = args.ghost_obs
    return config, start, goal, episode_steps


class _EnvCache:
    """Holds one evaluation env alive across runs, rebuilding it only when the config changes.

    A MIMo env costs ~3.6 GB RSS, so group mode may never hold two at once. Runs of the same
    sweep share their data.yml apart from the seed, so in practice this builds the env once.
    """

    def __init__(self):
        self._signature = None
        self._kwargs = None
        self._env = None

    def get(self, config, start, goal):
        kwargs = env_kwargs(config, start, goal)
        signature = json.dumps(kwargs, sort_keys=True, default=str)
        if signature == self._signature:
            return self._env
        # An embodiment grid changes nothing but the two ages, and the env can re-grow itself in
        # place -- 26 ms against ~4 s and 3.6 GB of churn for a rebuild, which over 16 cells is
        # the difference between a minute of overhead and none. This is the same call the
        # morphological curriculum makes between episodes, so the path is already exercised.
        if self._env is not None and self._differs_only_by_age(kwargs):
            self._env.set_embodiment(kwargs['age_morph'], kwargs['age_physio'])
            self._signature, self._kwargs = signature, kwargs
            return self._env
        self.close()
        self._env = build_env(config, start, goal)
        self._signature, self._kwargs = signature, kwargs
        return self._env

    def _differs_only_by_age(self, kwargs):
        if self._kwargs is None or not hasattr(self._env, "set_embodiment"):
            return False
        changed = {key for key in set(self._kwargs) | set(kwargs)
                   if self._kwargs.get(key) != kwargs.get(key)}
        return bool(changed) and changed <= {"age_morph", "age_physio"}

    def close(self):
        if self._env is not None:
            self._env.close()
        self._env, self._signature, self._kwargs = None, None, None


def evaluate_group(run_dirs, args, episodes, cache=None, ages=None, progress=None):
    """Evaluate the chosen checkpoint of every run and classify each one.

    Every run sees the same episode seeds, so the comparison between runs is paired.

    'cache' lets a caller keep one env across several calls -- the embodiment grid passes its own
    so that sixteen cells share a single env. 'progress' is (offset, total) for the printed
    counter, so a grid counts through all its runs instead of restarting at 1 in every cell.
    """
    own_cache = cache is None
    cache = cache or _EnvCache()
    offset, total = progress or (0, len(run_dirs))
    rows, skipped = [], []
    try:
        for index, run_dir in enumerate(run_dirs, start=1):
            name = os.path.basename(run_dir)
            model_path = pick_checkpoint(run_dir, args.checkpoint)
            if model_path is None:
                skipped.append((name, f"no checkpoint matching '{args.checkpoint}'"))
                continue
            config, start, goal, episode_steps = resolve_run(model_path, args, ages=ages)
            algorithm = config.get('algorithm', 'SAC')
            embodiment = (f"  act {config.get('physio_age', 9)} / body {config.get('morph_age', 9)}"
                          if ages else "")
            print(f"[{offset + index}/{total}] {name}  ({os.path.basename(model_path)}, "
                  f"{algorithm}, {start}, {episode_steps} steps{embodiment}{delay_label(config)})",
                  flush=True)
            env = cache.get(config, start, goal)
            model = load_policy(model_path, algorithm, env)
            results = evaluate(model, env, episodes, policy_goal=args.policy_goal,
                               episode_steps=episode_steps)
            row = _row(results, policy_goal=args.policy_goal)
            row.update(run=name, model=model_path, checkpoint=os.path.basename(model_path),
                       algorithm=algorithm, starting_position=start, goal=goal,
                       episode_steps=episode_steps, episodes=episodes,
                       successful=bool(row['rolled'] > args.success_threshold))
            row.update(age_physio=config.get('physio_age', 9),
                       age_morph=config.get('morph_age', 9))
            # 18.10.2026 Read off the env that was evaluated, not off the config, so the payload
            # proves which delays the policy actually ran under.
            row.update(sensory_delay=getattr(env, 'sensory_delay', 0),
                       motor_delay=getattr(env, 'motor_delay', 0))
            rows.append(row)
    finally:
        if own_cache:
            cache.close()
    return rows, skipped


def parse_ages(spec):
    """'1,3,6,9' -> [1.0, 3.0, 6.0, 9.0]. Validated here so a typo fails before the first env."""
    ages = [float(part) for part in str(spec).replace(' ', '').split(',') if part]
    if not ages:
        raise ValueError("--embodiment_grid needs at least one age")
    for age in ages:
        check_age(age, "embodiment_grid age")
    return ages


def embodiment_pairs(ages, coupled):
    """The (actuation, body) pairs a sweep visits.

    coupled=True is the **CEE** of results/cee/ and rbi_crossembodiment_statistics.sh: MIMo is
    aged as a whole, act = body, so four ages are four embodiments. coupled=False is the **DCEE**
    of rbi_dcee_success.sh, which varies the two independently and is therefore the 4x4 grid.
    Keeping both in one function is the point -- they differ only in which pairs are visited.
    """
    if coupled:
        return [(age, age) for age in ages]
    return [(physio, morph) for physio in ages for morph in ages]


def evaluate_embodiment_grid(run_dirs, args, episodes, ages, coupled=False):
    """Evaluate the whole group at every embodiment in the sweep.

    One env for the entire sweep: the ages are the only thing that changes between cells, so
    '_EnvCache' re-grows MIMo in place rather than building sixteen environments of 3.6 GB each.

    The question is the cross-embodiment one of results/cee/: a policy trained at one embodiment,
    scored on others. The run's own cell is part of the sweep whenever the sweep contains it, and
    is what the group summary would report on its own -- the anchor the rest is read against.
    """
    cells = []
    cache = _EnvCache()
    pairs = embodiment_pairs(ages, coupled)
    total = len(run_dirs) * len(pairs)
    done = 0
    try:
        for age_physio, age_morph in pairs:
            rows, skipped = evaluate_group(run_dirs, args, episodes, cache=cache,
                                           ages=(age_physio, age_morph),
                                           progress=(done, total))
            done += len(rows) + len(skipped)
            cells.append({
                'age_physio': age_physio, 'age_morph': age_morph,
                'summary': _summarise(rows, args.success_threshold) if rows else None,
                'rows': rows,
                'skipped': [{'run': n, 'reason': r} for n, r in skipped],
            })
    finally:
        cache.close()
    return cells


def _cell_text(summary, mark):
    if summary is None:
        return "-".rjust(9)
    return f"{summary['successful']}/{summary['runs']} {summary['success_fraction'] * 100:>3.0f}%{mark}".rjust(9)


def _print_coupled(cells, args, source):
    """The CEE as one row: MIMo aged as a whole, one column per age."""
    print()
    print(f"embodiment sweep    : CEE, {len(cells)} coupled ages (act = body), "
          f"{args.success_threshold * 100:.0f} % success line")
    print(f"trained at          : act {source[0]} / body {source[1]}")
    print()
    print(f"{'age':<12}" + "  ".join(f"{c['age_physio']:g}".rjust(9) for c in cells))
    print(f"{'successful':<12}"
          + "  ".join(_cell_text(c['summary'],
                                 "*" if (c['age_physio'], c['age_morph']) == tuple(source) else " ")
                      for c in cells))
    print(f"{'roll rate':<12}"
          + "  ".join((f"{c['summary']['roll_rate_mean'] * 100:.0f}%" if c['summary'] else "-")
                      .rjust(9) for c in cells))
    print()
    print("  successful = seeds above the line / seeds evaluated; * is the embodiment they trained on")


def _print_grid(cells, ages, args, source):
    """The grid as a table, in the same shape the figure has: body age across, actuation down."""
    by_pair = {(c['age_physio'], c['age_morph']): c for c in cells}
    print()
    print(f"embodiment grid     : {len(ages)}x{len(ages)} = {len(cells)} cells, "
          f"{args.success_threshold * 100:.0f} % success line")
    print(f"trained at          : act {source[0]} / body {source[1]}")
    print()
    header = "  ".join(f"body {age:g}".rjust(9) for age in ages)
    print(f"{'act \\ body':<12}{header}")
    for age_physio in ages:
        cells_row = []
        for age_morph in ages:
            cell = by_pair.get((age_physio, age_morph))
            mark = "*" if (age_physio, age_morph) == tuple(source) else " "
            cells_row.append(_cell_text(cell and cell['summary'], mark))
        print(f"{'act ' + format(age_physio, 'g'):<12}" + "  ".join(cells_row))
    print()
    print("  cell = successful seeds / seeds evaluated; * is the embodiment the runs trained on")


def _committed_side(row):
    """'left', 'right', 'mixed' or None for one run: the side it rolled to, if it kept to one.

    None means the run carries no direction at all -- either it never rolled, or it was evaluated
    before 08.09.2026, when the direction was not recorded.
    """
    left, right = row.get('left'), row.get('right')
    if left is None or right is None or left + right == 0:
        return None
    if right == 0:
        return 'left'
    if left == 0:
        return 'right'
    return 'mixed'


def _summarise(rows, threshold):
    rolled = np.array([row['rolled'] for row in rows], dtype=float)
    # Laterality of the *successful* runs only. A run below the success line rolls a handful of
    # times, so "it always went left" says nothing about it -- and pooling it with the rest turns
    # a clean result into a muddy one. Counted per run, not per episode: the question is how many
    # seeds committed to a side, not how many rolls went that way.
    sides = [_committed_side(row) for row in rows
             if row.get('successful', row['rolled'] > threshold)]
    n_successful = len(sides)
    sides = [side for side in sides if side is not None]
    rho = np.array([row['rho_mean'] for row in rows], dtype=float)
    steps = np.array([row['steps_mean'] for row in rows if row['steps_mean'] is not None],
                     dtype=float)
    return {
        'runs': len(rows),
        'success_threshold': threshold,
        'successful': int((rolled > threshold).sum()),
        'success_fraction': float((rolled > threshold).mean()),
        'roll_rate_mean': float(rolled.mean()),
        'roll_rate_std': float(rolled.std()),
        'rho_mean': float(rho.mean()),
        'steps_mean': float(steps.mean()) if steps.size else None,
        # The banding of results/success_after_training_plot.py, kept so that the stacked bar
        # chart of the thesis can be read straight off this summary.
        'band_successful_90': int((rolled > 0.9).sum()),
        'band_not_successful_10': int((rolled < 0.1).sum()),
        'band_ambiguous': int(len(rows) - (rolled > 0.9).sum() - (rolled < 0.1).sum()),
        # Successful runs by the side they committed to. 'known' is how many of them carry a
        # direction at all; the difference to 'successful' is runs evaluated before 08.09.2026.
        'side_successful': n_successful,
        'side_known': len(sides),
        'side_left': sides.count('left'),
        'side_right': sides.count('right'),
        'side_ambiguous': sides.count('mixed'),
    }


def _print_group(rows, skipped, summary, args, episodes):
    prefix = os.path.commonprefix([row['run'] for row in rows]) if len(rows) > 1 else ''
    # Cut the common prefix back to a '_' boundary: for the pair {run_1, run_10} the raw common
    # prefix ends inside the index and the table would list them as '' and '0'.
    prefix = prefix[:prefix.rfind('_') + 1]
    width = max([len(row['run'][len(prefix):]) for row in rows] + [4])
    print()
    print(f"group               : {args.group}")
    if prefix:
        print(f"common prefix       : {prefix}")
    print(f"checkpoint          : {args.checkpoint} "
          f"({'highest-numbered model_<n>.zip' if args.checkpoint == 'last' else args.checkpoint})")
    print(f"episodes            : {episodes} per run (deterministic, ISR off)")
    if args.rigid_floor:
        print(f"floor               : rigid (scene default), forced -- overrides each data.yml")
    elif (args.floor_softness is not None or args.floor_friction is not None
          or args.floor_solimp_width is not None):
        print(f"floor               : {floor_label(vars(args))}, forced -- overrides each data.yml")
    elif args.slope is not None:
        print(f"slope               : {args.slope:+g} deg, forced -- overrides each data.yml")
    if args.init_noise is not None:
        print(f"start noise         : +-{args.init_noise:g} deg, forced -- overrides each data.yml")
    if args.arms_at_sides is not None:
        print(f"arms at sides       : {args.arms_at_sides}, forced -- overrides each data.yml")
    for flag in ('sensory_delay', 'motor_delay'):
        if getattr(args, flag) is not None:
            print(f"{flag:<20}: {getattr(args, flag)} steps, forced -- overrides each data.yml")
    if args.seatback_angle is not None or args.base_angle is not None:
        print(f"device              : seatback {args.seatback_angle or 0.0:g} deg / base "
              f"{args.base_angle or 0.0:g} deg, forced -- overrides each data.yml")
    if args.policy_goal is not None:
        print(f"policy was fed      : desired_goal={args.policy_goal:.2f} (constant)")
    print()
    print(f"{'run':<{width}}  {'roll':>6}  {'side':>6}  {'rho mean':>8}  {'rho min':>7}  "
          f"{'steps':>7}  {'L/R':>7}  status")
    for row in rows:
        steps = f"{row['steps_mean']:.1f}" if row['steps_mean'] is not None else "-"
        lateral = f"{row['left']}/{row['right']}" if row['laterality'] is not None else "-"
        print(f"{row['run'][len(prefix):]:<{width}}  {row['rolled'] * 100:>5.0f}%  "
              f"{row['side'] * 100:>5.0f}%  {row['rho_mean']:>8.3f}  {row['rho_min']:>7.3f}  "
              f"{steps:>7}  {lateral:>7}  {'successful' if row['successful'] else '-'}")
    for name, reason in skipped:
        print(f"{name[len(prefix):]:<{width}}  skipped: {reason}")
    print()
    print(f"runs evaluated      : {summary['runs']}")
    print(f"successful (>{args.success_threshold * 100:.0f}%)   : {summary['successful']} / "
          f"{summary['runs']} ({summary['success_fraction'] * 100:.1f} %)")
    print(f"roll rate           : {summary['roll_rate_mean'] * 100:.1f} % +- "
          f"{summary['roll_rate_std'] * 100:.1f} (mean over runs)")
    print(f"rho_max mean        : {summary['rho_mean']:.3f}")
    if summary['steps_mean'] is not None:
        print(f"steps to roll       : {summary['steps_mean']:.1f} (mean over runs that rolled)")
    if summary['side_known']:
        parts = [f"{summary['side_left']} always left", f"{summary['side_right']} always right"]
        if summary['side_ambiguous']:
            parts.append(f"{summary['side_ambiguous']} ambiguous")
        missing = summary['side_successful'] - summary['side_known']
        note = f" ({missing} without a recorded direction)" if missing else ""
        print(f"successful by side  : {' / '.join(parts)} "
              f"of {summary['side_successful']} successful{note}")
    elif summary['side_successful']:
        print(f"successful by side  : --- (no direction recorded for "
              f"{summary['side_successful']} successful runs)")
    print(f"thesis banding      : successful >90%: {summary['band_successful_90']} | "
          f"ambiguous: {summary['band_ambiguous']} | "
          f"not successful <10%: {summary['band_not_successful_10']}")


def write_csv(path, rows):
    """Write the per-run success rates in the layout results/success_after_training_plot.py reads.

    That script reads 'Run' and 'Success_Rate' out of
    '<date>_<haltung>_<suffix>_test_success_rate.csv', so the group mode can feed the existing
    stacked-bar figure without going through results/success_after_training.py.
    """
    if not path:
        return
    import csv
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['Run', 'Success_Rate'])
        for row in rows:
            match = RUN_DIR_RE.search(row['run'])
            writer.writerow([match.group(1) if match else row['run'], row['rolled']])


def run_floor_softness_sweep(args, config, start, goal, episode_steps, algorithm, episodes):
    """Score one policy across a range of floor softnesses, one row per value.

    Unlike '--policy_goal_sweep', which only changes a number in the observation, the floor is
    baked into the compiled MuJoCo model by 'MIMoRollOverEnv._apply_floor_properties', so every
    row needs its own environment. One MIMo env is ~3.6 GB RSS, so the previous one is closed
    before the next is built -- never hold two.

    The policy is reloaded per row for the same reason it is loaded with an env at all: SB3
    asserts on the env for anything saved with a HerReplayBuffer. Reloading is seconds against
    the env build, and it avoids leaving the model holding a closed env.

    Every row uses the same episode seeds, so the comparison across softnesses is paired.
    """
    values = parse_sweep(args.floor_softness_sweep)
    label = args.label or os.path.basename(os.path.dirname(args.model))
    payload = {'run': label, 'model': os.path.abspath(args.model), 'algorithm': algorithm,
               'her': bool(config.get('her', False)),
               'starting_position': start, 'goal': goal, 'episodes': episodes,
               'episode_steps': episode_steps, 'sweep': 'floor_softness', 'rows': []}

    print()
    print(f"run                 : {label}")
    print(f"episodes            : {episodes} per row (deterministic, ISR off, {start}, "
          f"{episode_steps} steps)")
    print(f"env goal            : {goal_label(config, goal)}")
    print(f"baseline floor      : {floor_label(config)}")
    print()
    print(f"{'softness':>9}  {'roll':>6}  {'side':>6}  {'rho_max mean':>13}  {'min':>6}  "
          f"{'max':>6}  {'steps':>7}")

    env = None
    try:
        for value in values:
            if env is not None:
                env.close()
                env = None
            row_config = dict(config)
            row_config['floor_softness'] = value
            env = build_env(row_config, start, goal)
            model = load_policy(args.model, algorithm, env)
            r = evaluate(model, env, episodes, policy_goal=args.policy_goal,
                         episode_steps=episode_steps)
            finished = r['steps'][~np.isnan(r['steps'])]
            steps = f"{finished.mean():7.1f}" if finished.size else f"{'-':>7}"
            print(f"{value:>9.3f}  {r['rolled'].mean() * 100:>5.0f}%  "
                  f"{r['side'].mean() * 100:>5.0f}%  {r['rho_max'].mean():>13.3f}  "
                  f"{r['rho_max'].min():>6.3f}  {r['rho_max'].max():>6.3f}  {steps}", flush=True)
            row = _row(r, policy_goal=args.policy_goal)
            row['floor_softness'] = value
            payload['rows'].append(row)
    finally:
        if env is not None:
            env.close()

    write_json(args.json, payload)


def _siegel_args(args, seatback, base):
    """A copy of the CLI namespace that forces one device configuration through resolve_run."""
    row_args = argparse.Namespace(**vars(args))
    row_args.seatback_angle, row_args.base_angle = seatback, base
    return row_args


def run_siegel_sweep(args, run_dirs, episodes):
    """Score policies zero-shot in the four device configurations of Siegel et al. (2024).

    06.10.2026 Seatback 0, 10, 18 and 28 deg, with the base at 15 deg except under the flat
    seatback, where it is 0 -- 'siegel_device.SIEGEL_CONFIGURATIONS', the paper's Fig. 5B-E. The
    policies are whatever --model or --group names; nothing is retrained, so for a floor-trained
    run every row is a transfer into a mechanical environment it never saw. Note that 0/0 is not
    the floor: it is the flat device, sidewalls included, 0.30 m up.

    Works on one --model ('run_dirs' is None) and on a --group. The device is compiled into the
    model, so every configuration needs its own env; '_EnvCache' closes the previous one before
    building the next, and within a configuration all seeds of a group share one. The episode
    seeds are the same in every row, so the comparison across configurations is paired.
    """
    from mimoEnv.siegel_device import SIEGEL_CONFIGURATIONS

    cells = []
    cache = _EnvCache()
    total = len(SIEGEL_CONFIGURATIONS) * (len(run_dirs) if run_dirs else 1)
    done = 0
    try:
        for seatback, base in SIEGEL_CONFIGURATIONS:
            row_args = _siegel_args(args, seatback, base)
            if run_dirs:
                rows, skipped = evaluate_group(run_dirs, row_args, episodes, cache=cache,
                                               progress=(done, total))
            else:
                config, start, goal, episode_steps = resolve_run(args.model, row_args)
                algorithm = config.get('algorithm', 'SAC')
                done_label = f"[{done + 1}/{total}] seatback {seatback:g} / base {base:g}"
                print(done_label, flush=True)
                env = cache.get(config, start, goal)
                model = load_policy(args.model, algorithm, env)
                results = evaluate(model, env, episodes, policy_goal=args.policy_goal,
                                   episode_steps=episode_steps)
                row = _row(results, policy_goal=args.policy_goal)
                row.update(run=args.label or os.path.basename(os.path.dirname(args.model)),
                           model=os.path.abspath(args.model), algorithm=algorithm,
                           starting_position=start, goal=goal, episode_steps=episode_steps,
                           episodes=episodes,
                           successful=bool(row['rolled'] > args.success_threshold))
                rows, skipped = [row], []
            done += len(rows) + len(skipped)
            cells.append({
                'seatback_angle': seatback, 'base_angle': base,
                'summary': _summarise(rows, args.success_threshold) if rows else None,
                'rows': rows,
                'skipped': [{'run': n, 'reason': r} for n, r in skipped],
            })
    finally:
        cache.close()

    if not any(cell['summary'] for cell in cells):
        raise SystemExit("No run had an evaluable checkpoint.")

    print()
    print(f"Siegel device sweep : zero-shot, {episodes} episodes per run and configuration "
          f"(deterministic, ISR off)")
    print(f"policies            : {args.group or args.model}")
    print()
    print(f"{'seatback':>8}  {'base':>5}  {'successful':>11}  {'roll':>12}  {'side':>6}  "
          f"{'rho mean':>8}  {'steps':>7}  {'L/R':>7}")
    for cell in cells:
        summary = cell['summary']
        if summary is None:
            print(f"{cell['seatback_angle']:>8g}  {cell['base_angle']:>5g}  no evaluable run")
            continue
        rows = cell['rows']
        side = float(np.mean([row['side'] for row in rows]))
        steps = f"{summary['steps_mean']:.1f}" if summary['steps_mean'] is not None else "-"
        left = sum(row['left'] or 0 for row in rows if row.get('laterality') is not None)
        right = sum(row['right'] or 0 for row in rows if row.get('laterality') is not None)
        print(f"{cell['seatback_angle']:>8g}  {cell['base_angle']:>5g}  "
              f"{summary['successful']:>4}/{summary['runs']:<3} runs  "
              f"{summary['roll_rate_mean'] * 100:>5.1f} +-{summary['roll_rate_std'] * 100:>4.1f}  "
              f"{side * 100:>5.0f}%  {summary['rho_mean']:>8.3f}  {steps:>7}  "
              f"{left}/{right}".rstrip())
    print()
    print(f"  successful = runs above {args.success_threshold * 100:.0f} % full rolls; roll = "
          "mean +- std of the roll rate over runs; side = episodes reaching side lying")

    write_json(args.json, {
        'group': args.group, 'model': os.path.abspath(args.model) if args.model else None,
        'checkpoint': args.checkpoint, 'episodes': episodes, 'sweep': 'siegel_device',
        'success_threshold': args.success_threshold, 'cells': cells,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=None, help="Path to a single model_*.zip.")
    parser.add_argument('--group', default=None,
                        help="Evaluate every run of a training batch instead of a single model. "
                             "Takes the run directories' shared path prefix (the save path "
                             "without the '_run_<i>' tail), a directory holding them, or a glob. "
                             "One checkpoint per run -- see --checkpoint.")
    parser.add_argument('--checkpoint', default='last',
                        help="Which checkpoint of each run to evaluate in --group mode: 'last' "
                             "(default, the highest-numbered model_<n>.zip, i.e. the end of "
                             "training), 'best' (model_best.zip), or an explicit file name such "
                             "as 'model_3.zip'. 'last' is the default on purpose: comparing runs "
                             "by their best checkpoint measures the checkpoint selection as much "
                             "as the run.")
    parser.add_argument('--success_threshold', default=SUCCESS_THRESHOLD, type=float,
                        help="A run counts as successful when it rolls in more than this "
                             "fraction of its episodes (default 0.75, the thesis standard).")
    parser.add_argument('--episodes', default=None, type=int,
                        help="Episodes per model. Defaults to 40 with --group (the thesis "
                             "standard) and 50 for a single --model.")
    parser.add_argument('--starting_position', default=None,
                        choices=['prone', 'supine'],
                        help="Defaults to the position recorded in data.yml, else supine.")
    parser.add_argument('--label', default=None, help="Name to print for this run.")
    # 02.09.2026 Floor overrides. Without one, the floor comes from the run's own data.yml,
    # which for every run trained before that date means the rigid scene default.
    parser.add_argument('--floor_softness', default=None, type=float,
                        help="Evaluate on a floor with this contact time constant (solref[0]) "
                             "regardless of what the run trained on. 0.1 sinks ~2.8 mm. This is "
                             "the zero-shot transfer: how much does a compliant surface cost a "
                             "policy trained on the rigid one.")
    parser.add_argument('--floor_friction', default=None, type=float,
                        help="Override the floor's sliding friction (baseline 1.0).")
    parser.add_argument('--floor_solimp_width', default=None, type=float,
                        help="Override the floor's solimp width (baseline 0.001); makes the "
                             "contact progressive rather than a linear spring.")
    parser.add_argument('--rigid_floor', action='store_true',
                        help="Force the rigid scene default, ignoring the floor settings in "
                             "data.yml. The inverse of --floor_softness: it scores a "
                             "compliant-floor run on the surface every older run used.")
    parser.add_argument('--init_noise', default=None, type=float,
                        help="Half-width in degrees of the uniform joint noise at reset, "
                             "overriding the one in the run's data.yml (0.01 rad = 0.573 deg "
                             "for every run saved before 11.10.2026). Scores a policy from "
                             "more scattered start postures; the episode seeds stay the same.")
    parser.add_argument('--arms_at_sides', default=None, action=argparse.BooleanOptionalAction,
                        help="Start pose of the arms, overriding the run's data.yml: "
                             "--arms_at_sides lays them straight along the trunk, "
                             "--no-arms_at_sides is the spread-arm reset every run saved before "
                             "27.10.2026 used. Unset keeps what the run trained from.")
    parser.add_argument('--sensory_delay', default=None, type=int,
                        help="Observation delay in env steps (10 ms), overriding the run's "
                             "data.yml (0 for every run saved before 17.10.2026). --sensory_delay=0 "
                             "scores a delay-trained run without its delay.")
    parser.add_argument('--motor_delay', default=None, type=int,
                        help="Action delay in env steps (10 ms), overriding the run's data.yml "
                             "(0 for every run saved before 17.10.2026).")
    parser.add_argument('--slope', default=None, type=float,
                        help="Incline of the floor in degrees, -90 to 90, overriding the one in "
                             "the run's data.yml (0 for every run saved before 04.10.2026). "
                             "Positive rises towards MIMo's left, so rolling left is uphill. "
                             "Unset evaluates on the incline the run trained on; --slope=0 "
                             "scores a slope-trained run on the level floor.")
    parser.add_argument('--seatback_angle', default=None, type=float,
                        help="Evaluate in the device of Siegel et al. (2024) with this seatback "
                             "angle in degrees, overriding the run's data.yml. Unset keeps what "
                             "the run trained in. Supine only.")
    parser.add_argument('--base_angle', default=None, type=float,
                        help="Like --seatback_angle, for the panel under the legs.")
    parser.add_argument('--siegel_sweep', action='store_true',
                        help="Zero-shot sweep over the four device configurations of Siegel et "
                             "al. (2024): seatback 0, 10, 18 and 28 deg, base 15 deg except 0 "
                             "under the flat seatback. One row per configuration, for one "
                             "--model or a whole --group. Supine runs only.")
    parser.add_argument('--floor_softness_sweep', default=None,
                        help="Evaluate one --model across a range of floor softnesses, one row "
                             "each ('0.02:0.12:0.02' or '0.05,0.1,0.2'). The env is rebuilt per "
                             "value, so this costs an env construction per row. Use it to size "
                             "the manipulation before spending a training run on it.")
    parser.add_argument('--episode_steps', default=None, type=int,
                        help="Episode horizon. Defaults to the one recorded in the run's "
                             "data.yml, else 500. Override only to compare runs trained at "
                             "different horizons on a common one -- otherwise a policy is scored "
                             "over a length it never saw.")
    parser.add_argument('--goal', default=None, type=float,
                        help="Target rotation fed to the policy as desired_goal. Defaults to "
                             "0.95, or to 0.5 for runs trained with --side_lying. The policy is "
                             "conditioned on this input, so a run trained at a fixed 0.5 scores "
                             "far worse if queried at 0.95 -- that is out of its training "
                             "distribution, not a failure to roll.")
    parser.add_argument('--policy_goal', default=None, type=float,
                        help="Feed the policy this constant desired_goal instead of the real one. "
                             "The environment keeps --goal, so the score stays honest; only the "
                             "policy's input is a lie. With a constant input the behaviour cannot "
                             "depend on the requested goal, which is how you build a goal-agnostic "
                             "policy out of a goal-conditioned one without retraining.")
    parser.add_argument('--policy_goal_sweep', default=None,
                        help="Sweep the fed desired_goal instead of a single value. Either a "
                             "comma-separated list ('0.05,0.5,2.0') or 'low:high:step' "
                             "('0.25:0.95:0.05'). Prints one row per value. Locates the point "
                             "where goal conditioning stops working.")
    parser.add_argument('--physio_age', default=None, type=float,
                        help="Override the actuation age stored in the run's data.yml. The "
                             "cross-embodiment transfer: a policy trained at one embodiment, "
                             "scored on another. The ages do not change the observation or "
                             "action space, so the policy loads unchanged.")
    parser.add_argument('--morph_age', default=None, type=float,
                        help="Override the body age stored in the run's data.yml. See "
                             "--physio_age.")
    parser.add_argument('--embodiment_grid', nargs='?', const=','.join(str(a) for a in AGES),
                        default=None, metavar='AGES',
                        help="--group only: evaluate the whole group at every (actuation age, "
                             "body age) pair and write the grid to --json. Defaults to the four "
                             "ages %s, i.e. 16 cells. One env for the whole grid -- MIMo is "
                             "re-grown in place between cells. Costs 16x a plain --group run, so "
                             "size the episode count accordingly."
                             % ('/'.join(str(a) for a in AGES),))
    parser.add_argument('--embodiment_ages', nargs='?', const=','.join(str(a) for a in AGES),
                        default=None, metavar='AGES',
                        help="--group only: the CEE. Evaluate the whole group at each age with "
                             "act = body, i.e. MIMo aged as a whole -- the sweep of "
                             "rbi_crossembodiment_statistics.sh. Defaults to %s, so four "
                             "embodiments rather than --embodiment_grid's sixteen. Same payload "
                             "shape, marked 'coupled'."
                             % ('/'.join(str(a) for a in AGES),))
    parser.add_argument('--missing_limb', default=None, type=str,
                        metavar='LIMB[+LIMB...]|none',
                        help="Override the missing limbs stored in the run's data.yml. One limb "
                             "(%s), a group (%s), or any combination joined with '+'. This is "
                             % (', '.join(sorted(LIMBS)), ', '.join(sorted(LIMB_GROUPS))) +
                             "the zero-shot transfer: evaluate an intact-trained policy on a "
                             "MIMo with a limb missing. Implies --missing_limb_mode=ghost "
                             "unless one is given, because a cut body has different spaces and "
                             "the policy would not load. 'none' conversely forces the intact "
                             "body.")
    parser.add_argument('--missing_limb_mode', default=None, type=str,
                        choices=list(MISSING_LIMB_MODES),
                        help="Override how the limb is removed. Only useful together with "
                             "--missing_limb.")
    parser.add_argument('--ghost_obs', default=None, type=str, choices=['rest', 'zero'],
                        help="Override what proprioception reports for the missing limb. "
                             "Together with --missing_limb this is the switch that isolates "
                             "the distribution shift: 'rest' against 'zero' on an otherwise "
                             "identical body.")
    parser.add_argument('--csv', default=None, type=str,
                        help="--group only. Write per-run success rates as Run,Success_Rate -- "
                             "the layout results/success_after_training_plot.py reads, so the "
                             "stacked-bar figure can be built straight from this run.")
    parser.add_argument('--json', default=None, type=str,
                        help="Also write the results to this path as JSON. The printed table is "
                             "for reading; this is for tooling (mimolab stores it in its index). "
                             "Both carry the same numbers.")
    args = parser.parse_args()

    if bool(args.model) == bool(args.group):
        parser.error("Pass exactly one of --model (a single checkpoint) or --group (every run "
                     "of a training batch).")

    if args.rigid_floor and (args.floor_softness is not None or args.floor_friction is not None
                             or args.floor_solimp_width is not None):
        parser.error("--rigid_floor forces the scene default; it does not combine with the "
                     "individual floor overrides.")

    if args.slope is not None and not -90.0 <= args.slope <= 90.0:
        parser.error(f"--slope must lie in [-90, 90] degrees, got {args.slope}.")
    if args.init_noise is not None and args.init_noise < 0.0:
        parser.error(f"--init_noise must not be negative, got {args.init_noise}.")
    for flag in ('sensory_delay', 'motor_delay'):
        if getattr(args, flag) is not None and getattr(args, flag) < 0:
            parser.error(f"--{flag} must not be negative, got {getattr(args, flag)}.")

    if args.siegel_sweep:
        clashes = [flag for flag, given in (
            ('--seatback_angle', args.seatback_angle is not None),
            ('--base_angle', args.base_angle is not None),
            ('--floor_softness_sweep', args.floor_softness_sweep is not None),
            ('--policy_goal_sweep', args.policy_goal_sweep is not None),
            ('--embodiment_grid', args.embodiment_grid is not None)) if given]
        if clashes:
            parser.error("--siegel_sweep sets the device per row and sweeps one axis; drop "
                         + ", ".join(clashes) + ".")
        if args.group:
            run_dirs = discover_runs(args.group)
            if not run_dirs:
                parser.error(f"No run directories matched --group={args.group!r}.")
            run_siegel_sweep(args, run_dirs, args.episodes or 40)
        else:
            run_siegel_sweep(args, None, args.episodes or 50)
        return

    if args.floor_softness_sweep is not None:
        if args.group:
            parser.error("--floor_softness_sweep evaluates one model across many floors; it does "
                         "not combine with --group. Sweep a single --model instead.")
        if args.floor_softness is not None:
            parser.error("--floor_softness_sweep already sets the softness per row; drop "
                         "--floor_softness.")
        if args.policy_goal_sweep is not None:
            parser.error("Sweep one axis at a time: --floor_softness_sweep and "
                         "--policy_goal_sweep cannot be combined.")

    if args.group:
        if args.policy_goal_sweep is not None:
            parser.error("--policy_goal_sweep evaluates one model across many fed goals; it does "
                         "not combine with --group. Sweep a single --model instead.")
        episodes = args.episodes or 40
        run_dirs = discover_runs(args.group)
        if not run_dirs:
            parser.error(f"No run directories matched --group={args.group!r}.")

        if args.embodiment_grid is not None or args.embodiment_ages is not None:
            if args.embodiment_grid is not None and args.embodiment_ages is not None:
                parser.error("--embodiment_grid (act x body) and --embodiment_ages (act = body) "
                             "are two different sweeps; pick one.")
            coupled = args.embodiment_ages is not None
            if args.physio_age is not None or args.morph_age is not None:
                parser.error("the embodiment sweep sets both ages per cell; drop --physio_age/"
                             "--morph_age.")
            try:
                ages = parse_ages(args.embodiment_ages if coupled else args.embodiment_grid)
            except ValueError as exc:
                parser.error(str(exc))
            source_config = load_run_config(pick_checkpoint(run_dirs[0], args.checkpoint) or '')
            source = (source_config.get('physio_age', 9), source_config.get('morph_age', 9))
            cells = evaluate_embodiment_grid(run_dirs, args, episodes, ages, coupled=coupled)
            populated = [c for c in cells if c['summary']]
            if not populated:
                parser.error("No run had an evaluable checkpoint.")
            # The run's own embodiment is reported the way a plain --group run would report it, so
            # the sweep and the experiment page cannot disagree about the same number. It is only
            # *in* the sweep when the sweep visits it -- a run trained at act 6 / body 9 has no
            # cell in a coupled one -- and 'source_in_grid' says so, because folding another
            # embodiment's rows into the index as if they were the run's own would be wrong.
            own = next((c for c in populated
                        if (c['age_physio'], c['age_morph']) == source), None)
            source_in_grid = own is not None
            if own is None:
                own = populated[0]
            if coupled:
                _print_coupled(cells, args, source)
            else:
                _print_grid(cells, ages, args, source)
            _print_group(own['rows'], [], own['summary'], args, episodes)
            write_csv(args.csv, own['rows'])
            write_json(args.json, {
                'group': args.group, 'checkpoint': args.checkpoint, 'episodes': episodes,
                'embodiment_grid': {'ages': ages, 'coupled': coupled,
                                    'source': {'physio': source[0], 'morph': source[1]},
                                    'source_in_grid': source_in_grid,
                                    'success_threshold': args.success_threshold},
                'cells': cells,
                'summary': own['summary'], 'rows': own['rows'],
                'skipped': [{'run': s['run'], 'reason': s['reason']} for s in own.get('skipped', [])],
            })
            return

        rows, skipped = evaluate_group(run_dirs, args, episodes)
        if not rows:
            parser.error("No run had an evaluable checkpoint.")
        summary = _summarise(rows, args.success_threshold)
        _print_group(rows, skipped, summary, args, episodes)
        write_csv(args.csv, rows)
        write_json(args.json, {'group': args.group, 'checkpoint': args.checkpoint,
                               'episodes': episodes, 'summary': summary, 'rows': rows,
                               'skipped': [{'run': n, 'reason': r} for n, r in skipped]})
        return

    episodes = args.episodes or 50
    config, start, goal, episode_steps = resolve_run(args.model, args)
    algorithm = config.get('algorithm', 'SAC')

    if args.floor_softness_sweep is not None:
        run_floor_softness_sweep(args, config, start, goal, episode_steps, algorithm, episodes)
        return

    env = build_env(config, start, goal)
    model = load_policy(args.model, algorithm, env)
    label = args.label or os.path.basename(os.path.dirname(args.model))

    payload = {'run': label, 'model': os.path.abspath(args.model), 'algorithm': algorithm,
               'her': bool(config.get('her', False)),
               'reward': 'sparse' if config.get('sparse_reward') else (
                   'pbrs' if config.get('pbrs') else 'distance'),
               'starting_position': start, 'goal': goal, 'episodes': episodes,
               'episode_steps': episode_steps, 'rows': [],
               # 18.10.2026 Off the built env, like the group rows.
               'sensory_delay': getattr(env, 'sensory_delay', 0),
               'motor_delay': getattr(env, 'motor_delay', 0)}

    if args.policy_goal_sweep is not None:
        values = parse_sweep(args.policy_goal_sweep)
        print()
        print(f"run                 : {label}")
        print(f"episodes            : {episodes} per row (deterministic, ISR off, {start}, "
              f"{episode_steps} steps)")
        print(f"env goal            : {goal_label(config, goal)} (fixed; rho_max is measured "
              f"from the simulation, so it does not depend on this)")
        print()
        print(f"{'fed goal':>9}  {'roll':>6}  {'side':>6}  {'rho_max mean':>13}  {'min':>6}  "
              f"{'max':>6}")
        for value in values:
            r = evaluate(model, env, episodes, policy_goal=value,
                         episode_steps=episode_steps)
            print(f"{value:>9.2f}  {r['rolled'].mean() * 100:>5.0f}%  {r['side'].mean() * 100:>5.0f}%"
                  f"  {r['rho_max'].mean():>13.3f}  {r['rho_max'].min():>6.3f}  "
                  f"{r['rho_max'].max():>6.3f}")
            payload['rows'].append(_row(r, policy_goal=value))
        env.close()
        write_json(args.json, payload)
        return

    results = evaluate(model, env, episodes, policy_goal=args.policy_goal,
                       episode_steps=episode_steps)
    env.close()

    finished = results['steps'][~np.isnan(results['steps'])]
    print()
    print(f"run                 : {label}")
    print(f"algorithm / her     : {algorithm} / {config.get('her', False)}")
    print(f"reward              : {'sparse' if config.get('sparse_reward') else ('pbrs' if config.get('pbrs') else 'distance')}")
    print(f"episodes            : {episodes} (deterministic, ISR off, goal={goal_label(config, goal)}, "
          f"{start}, {episode_steps} steps)")
    print(f"floor               : {floor_label(config)}")
    if config.get('sensory_delay') or config.get('motor_delay'):
        print(f"delays              : sensory {config.get('sensory_delay') or 0} / "
              f"motor {config.get('motor_delay') or 0} steps")
    if args.policy_goal is not None:
        print(f"policy was fed      : desired_goal={args.policy_goal:.2f} (constant -- the score "
              f"below is still measured against {goal:.2f})")
    print(f"full roll (rho>=.95): {results['rolled'].mean() * 100:.0f} %")
    print(f"side lying(rho>=.50): {results['side'].mean() * 100:.0f} %")
    print(f"rho_max mean/min    : {results['rho_max'].mean():.3f} / {results['rho_max'].min():.3f}")
    if finished.size:
        print(f"steps to roll       : {finished.mean():.1f} +- {finished.std():.1f} (n={finished.size})")
    else:
        print(f"steps to roll       : n/a (no episode reached the goal)")
    left = int((results['direction'] == 'left').sum())
    right = int((results['direction'] == 'right').sum())
    if left + right:
        print(f"laterality          : {left} left / {right} right "
              f"(index {(left - right) / (left + right):+.2f})")
    else:
        print(f"laterality          : n/a (no episode reached the goal)")

    payload['rows'].append(_row(results, policy_goal=args.policy_goal))
    write_json(args.json, payload)


if __name__ == '__main__':
    main()
